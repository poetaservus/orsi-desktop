"""Full key rotation uses only disposable encrypted profiles."""
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from app.vault import crypto, files
from app.vault.credentials import CredentialPolicy, CredentialProvider
from app.vault.engine import Vault
from app.vault.profiles import ProfileManager
from app.vault.types import (Domain, InvalidCredentials, RecordWrite, RecoveryRequired, StorageUnavailable,
                             VaultBusy, VaultError, VaultLocked)


PASSWORD = b"synthetic old rotation password"
NEW_PASSWORD = b"synthetic new rotation password"
SECRET = "synthetic rotation credential 72e8a"


@pytest.fixture
def manager(tmp_path):
    profile = ProfileManager(tmp_path)
    profile.create(tmp_path / "source", mode="portable", password=PASSWORD)
    yield profile
    profile.lock()


def rotate(manager, destination):
    return manager.rotate_keys(destination, current_password=PASSWORD, new_password=NEW_PASSWORD)


def test_rotation_preserves_data_and_authority_and_rejects_old_header(manager, tmp_path):
    source = manager.vault()
    old_root = source.root
    recovery = source.generate_recovery_key(current_password=PASSWORD)
    old_header = (old_root / "header.json").read_bytes()
    old_keys = {domain: source._key(domain) for domain in Domain}
    payload = b"synthetic multi-frame data" * 50_000
    expiry = int(time.time()) + 3600
    source.write_batch((
        RecordWrite("chat", b"conversation", ("attachment",)),
        RecordWrite("attachment", payload, retained=False, expires_at=expiry),
        RecordWrite("empty", b""),
    ))
    provider = CredentialProvider(manager.session)
    provider.save("cloud", SECRET, consent=True)
    provider.configure("cloud", CredentialPolicy.SAVED)
    backup = source.backup()
    identity = manager.locator.profile_id
    version = source.record_version("cloud/api_key", domain=Domain.CREDENTIAL)
    old_session = manager.session
    old_path = old_session.path("chat")
    stopped = []
    old_session.register(stop=lambda: stopped.append("stop"), drain=lambda: stopped.append("drain"),
                         clear=lambda: stopped.append("clear"))
    destination = tmp_path / "rotated"
    assert rotate(manager, destination) == destination
    assert manager.locator.root == destination and manager.locator.profile_id == identity
    assert not manager.active and stopped == ["stop", "drain", "clear"]
    with pytest.raises(VaultLocked):
        old_path.read_bytes()

    restarted = ProfileManager(tmp_path)
    assert restarted.locator.root == destination and restarted.locator.mode == "portable"
    with pytest.raises(InvalidCredentials):
        restarted.unlock(PASSWORD)
    with pytest.raises(InvalidCredentials):
        restarted.unlock(recovery_key=recovery)
    try:
        restarted.unlock(NEW_PASSWORD)
        rotated = restarted.vault()
        assert all(rotated._key(domain) != old_keys[domain] for domain in Domain)
        assert rotated.read("chat") == b"conversation"
        assert rotated.read("empty") == b""
        assert rotated.read("attachment") == payload
        assert rotated.record_references("chat") == ("attachment",)
        assert rotated.retention("attachment") == (False, expiry)
        assert not rotated.record_exists("cloud/api_key")
        assert rotated.record_version("cloud/api_key", domain=Domain.CREDENTIAL) == version
        assert rotated.read("cloud/api_key", domain=Domain.CREDENTIAL) == SECRET.encode()
        assert CredentialProvider(restarted.session).policy("cloud") == CredentialPolicy.SAVED
        assert old_root in restarted.session.protected_roots
        assert rotated._catalog["backups"] == []
    finally:
        restarted.lock()

    object_name = version + ".bin"
    old_blob = old_root / "objects" / object_name
    rotated_blob = destination / "objects" / object_name
    assert old_blob.read_bytes() != rotated_blob.read_bytes()
    assert SECRET.encode() not in rotated_blob.read_bytes()
    assert (old_root / "header.json").read_bytes() == old_header
    assert (backup / "header.json").read_bytes() == old_header
    header = destination / "header.json"
    new_header = header.read_bytes()
    try:
        header.write_bytes(old_header)
        with pytest.raises(RecoveryRequired):
            Vault(destination).unlock(PASSWORD)
    finally:
        header.write_bytes(new_header)
    restarted.unlock(NEW_PASSWORD)
    restarted.lock()


def test_rotation_denies_wrong_password_without_draining_session(manager, tmp_path):
    session = manager.session
    destination = tmp_path / "rotated"
    with pytest.raises(InvalidCredentials):
        manager.rotate_keys(destination, current_password=b"incorrect", new_password=NEW_PASSWORD)
    assert manager.active and manager.session is session
    assert not destination.exists()


@pytest.mark.parametrize("proof", [{}, {"current_password": b"incorrect"}, {"recovery_key": b"x" * 32}])
def test_unlocked_session_cannot_replace_authenticator_for_rotation(manager, tmp_path, proof):
    source = manager.vault()
    source.generate_recovery_key(current_password=PASSWORD)
    header = source.root / "header.json"
    original = header.read_bytes()
    with pytest.raises(InvalidCredentials):
        source.change_password(NEW_PASSWORD, **proof)
    with pytest.raises(InvalidCredentials):
        source.generate_recovery_key(current_password=proof.get("current_password", proof.get("recovery_key")))
    destination = tmp_path / "rotated"
    with pytest.raises(InvalidCredentials):
        manager.rotate_keys(destination, current_password=NEW_PASSWORD, new_password=b"synthetic third password")
    assert manager.active and not destination.exists()
    assert header.read_bytes() == original


def test_recovery_only_session_can_reset_password_before_rotating(manager, tmp_path):
    source = manager.vault()
    source.put("chat", b"conversation")
    recovery = source.generate_recovery_key(current_password=PASSWORD)
    old_root = source.root
    manager.lock()
    manager.unlock(recovery_key=recovery)
    locator, session = manager.locator, manager.session
    locator_before = manager.bootstrap.path.read_bytes()
    destination = tmp_path / "rotated"

    with pytest.raises(InvalidCredentials):
        manager.rotate_keys(destination, current_password=recovery, new_password=NEW_PASSWORD)
    assert manager.locator == locator and manager.session is session
    assert manager.bootstrap.path.read_bytes() == locator_before
    assert not destination.exists()

    manager.vault().change_password(NEW_PASSWORD, recovery_key=recovery)
    manager.lock()
    manager.unlock(recovery_key=recovery)
    rotated_password = b"synthetic password after recovery and rotation"
    manager.rotate_keys(destination, current_password=NEW_PASSWORD, new_password=rotated_password)

    with pytest.raises(InvalidCredentials):
        manager.unlock(recovery_key=recovery)
    manager.unlock(rotated_password)
    assert manager.vault().read("chat") == b"conversation"
    previous = Vault(old_root)
    previous.unlock_with_recovery(recovery)
    with previous:
        assert previous.read("chat") == b"conversation"


@pytest.mark.parametrize("failure", ["disk", "write", "verify"])
def test_failed_staging_preserves_active_source(manager, tmp_path, monkeypatch, failure):
    source = manager.locator
    manager.vault().put("chat", b"conversation")
    destination = tmp_path / "rotated"
    if failure == "disk":
        monkeypatch.setattr("app.vault.engine.shutil.disk_usage", lambda _: SimpleNamespace(free=0))
    elif failure == "write":
        write = crypto.rekey_object

        def interrupted(*args, **kwargs):
            write(*args, **kwargs)
            raise StorageUnavailable("Synthetic interrupted copy.")

        monkeypatch.setattr(crypto, "rekey_object", interrupted)
    else:
        def reject(*args, **kwargs):
            raise RecoveryRequired("Synthetic staged verification failure.")

        monkeypatch.setattr(Vault, "_verify_objects", reject)
    with pytest.raises((StorageUnavailable, RecoveryRequired)):
        rotate(manager, destination)
    assert manager.active and manager.locator == source
    assert manager.vault().read("chat") == b"conversation"
    assert not destination.exists()


@pytest.mark.parametrize("published", [False, True])
def test_locator_failure_checks_which_generation_committed(manager, tmp_path, monkeypatch, published):
    source = manager.locator.root
    manager.vault().put("chat", b"conversation")
    destination = tmp_path / "rotated"
    save = manager.bootstrap.save

    def fail(value):
        if published:
            save(value)
        raise OSError("Synthetic locator publication error.")

    monkeypatch.setattr(manager.bootstrap, "save", fail)
    if published:
        rotate(manager, destination)
        assert not manager.active and manager.locator.root == destination
    else:
        with pytest.raises(OSError):
            rotate(manager, destination)
        assert not manager.active and manager.locator.root == source
        staged = Vault(destination)
        staged.unlock(NEW_PASSWORD)
        with staged:
            assert staged.read("chat") == b"conversation"
    manager.lock()
    reopened = ProfileManager(tmp_path)
    assert reopened.locator.root == (destination if published else source)
    try:
        reopened.unlock(NEW_PASSWORD if published else PASSWORD)
        assert reopened.vault().read("chat") == b"conversation"
    finally:
        reopened.lock()


@pytest.mark.parametrize("locator_recovers", [False, True])
def test_ambiguous_activation_revokes_source_before_reloading_locator(manager, tmp_path, monkeypatch, locator_recovers):
    source = manager.vault()
    source.put("chat", b"conversation")
    destination = tmp_path / "rotated"
    save, load = manager.bootstrap.save, manager.bootstrap.load
    written = False
    read_failures = 0

    def lose_acknowledgment(value):
        nonlocal written
        save(value)
        written = True
        raise OSError("Synthetic lost locator acknowledgment.")

    def busy_readback(*args):
        nonlocal read_failures
        if written and (not locator_recovers or read_failures == 0):
            read_failures += 1
            raise OSError("Synthetic unreadable locator after replacement.")
        return load(*args)

    monkeypatch.setattr(manager.bootstrap, "save", lose_acknowledgment)
    monkeypatch.setattr(manager.bootstrap, "load", busy_readback)
    with pytest.raises(OSError):
        rotate(manager, destination)
    assert manager.session is None and not manager.active
    with pytest.raises(VaultLocked):
        source.put("chat", b"must not diverge")
    if locator_recovers:
        assert manager.locator.root == destination and not manager.bootstrap_error
    else:
        assert manager.locator is None and manager.bootstrap_error
        with pytest.raises(VaultError):
            manager.unlock(PASSWORD)

    reopened = ProfileManager(tmp_path)
    assert reopened.locator.root == destination
    try:
        reopened.unlock(NEW_PASSWORD)
        assert reopened.vault().read("chat") == b"conversation"
    finally:
        reopened.lock()


def test_staging_verifies_under_the_original_destination_lease(manager, tmp_path, monkeypatch):
    manager.vault().put("chat", b"conversation")
    destination = tmp_path / "rotated"
    acquire = files.Lease
    verify = Vault._verify_objects
    destination_leases = []

    def track_lease(root, **kwargs):
        lease = acquire(root, **kwargs)
        if root == destination:
            destination_leases.append(lease)
        return lease

    def verify_with_contender(vault, *args, **kwargs):
        if vault.root == destination:
            assert destination_leases == [vault._lease]
            with pytest.raises(VaultBusy):
                Vault(destination).unlock(NEW_PASSWORD)
        return verify(vault, *args, **kwargs)

    monkeypatch.setattr(files, "Lease", track_lease)
    monkeypatch.setattr(Vault, "_verify_objects", verify_with_contender)
    rotate(manager, destination)
    assert len(destination_leases) == 1
    assert manager.locator.root == destination


def test_staging_preserves_destination_without_exclusive_ownership(manager, tmp_path, monkeypatch):
    source = manager.locator
    destination = tmp_path / "rotated"
    blob = destination / "objects" / ("a" * 32 + ".bin")
    acquire = files.Lease

    def busy(root, **kwargs):
        if root == destination:
            blob.write_bytes(b"synthetic data owned by a competing process")
            raise VaultBusy("Synthetic competing lease.")
        return acquire(root, **kwargs)

    monkeypatch.setattr(files, "Lease", busy)
    with pytest.raises(VaultBusy):
        rotate(manager, destination)
    assert blob.read_bytes() == b"synthetic data owned by a competing process"
    assert manager.active and manager.locator == source


@pytest.mark.parametrize("after_switch", [False, True])
def test_process_death_leaves_a_reopenable_generation(manager, tmp_path, after_switch):
    source = manager.locator.root
    manager.vault().put("chat", b"conversation")
    manager.vault().put("cloud/api_key", SECRET.encode(), domain=Domain.CREDENTIAL)
    manager.lock()
    destination = tmp_path / "rotated"
    script = r"""
import os
from pathlib import Path
import sys
from app.vault import crypto
from app.vault.profiles import ProfileManager

manager = ProfileManager(Path(sys.argv[1]))
current, replacement = sys.stdin.buffer.read().split(b"\n")
manager.unlock(current)
if sys.argv[3] == "True":
    save = manager.bootstrap.save
    def kill_after_switch(value):
        save(value)
        os._exit(73)
    manager.bootstrap.save = kill_after_switch
else:
    write = crypto.rekey_object
    def kill_after_object(*args, **kwargs):
        write(*args, **kwargs)
        os._exit(73)
    crypto.rekey_object = kill_after_object
manager.rotate_keys(Path(sys.argv[2]), current_password=current, new_password=replacement)
"""
    result = subprocess.run([sys.executable, "-B", "-c", script, str(tmp_path), str(destination), str(after_switch)],
                            input=PASSWORD + b"\n" + NEW_PASSWORD, capture_output=True, timeout=30)
    assert result.returncode == 73, result.stderr.decode(errors="replace")
    reopened = ProfileManager(tmp_path)
    assert reopened.locator.root == (destination if after_switch else source)
    try:
        reopened.unlock(NEW_PASSWORD if after_switch else PASSWORD)
        assert reopened.vault().read("chat") == b"conversation"
        assert reopened.vault().read("cloud/api_key", domain=Domain.CREDENTIAL) == SECRET.encode()
    finally:
        reopened.lock()
