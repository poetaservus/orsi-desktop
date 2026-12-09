"""Staged backup restoration using disposable vaults and synthetic credentials."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from app.vault.credentials import CredentialPolicy, CredentialProvider, CredentialsRequired
from app.vault.engine import Vault
from app.vault.profiles import ProfileManager
from app.vault.session import ProfileSession
from app.vault.types import Domain, InvalidCredentials, KdfCost, RecordWrite, RecoveryRequired, VaultBusy, VaultError


BACKUP_PASSWORD = b"synthetic legacy backup password"
RESTORED_PASSWORD = b"synthetic restored profile password"
CURRENT_PASSWORD = b"synthetic current profile password"
SECRET = "synthetic saved credential"


@pytest.fixture
def legacy_backup(tmp_path):
    source = Vault.create(tmp_path / "legacy", BACKUP_PASSWORD, cost=KdfCost(2, 64 * 1024**2))
    with source:
        expiry = int(time.time()) + 3600
        source.write_batch((RecordWrite("chat", b"conversation", ("attachment",)),
                            RecordWrite("attachment", b"synthetic attachment", retained=False, expires_at=expiry)))
        session = ProfileSession(source)
        provider = CredentialProvider(session)
        provider.save("saved", SECRET, consent=True)
        provider.configure("saved", CredentialPolicy.SAVED)
        provider.save("saved", "synthetic token", consent=True, kind="access_token")
        provider.save("ask", SECRET, consent=True)
        keys = {domain: source._key(domain) for domain in Domain}
        recovery = source.generate_recovery_key(current_password=BACKUP_PASSWORD)
        backup = source.backup(tmp_path / "backup")
        session.lock()
    # Opening this backup via normal unlock would add a lease and remove this file.
    (backup / "objects" / ("a" * 32 + ".pending")).write_bytes(b"synthetic abandoned ciphertext")
    return backup, keys, expiry, recovery


@pytest.fixture
def manager(tmp_path):
    profile = ProfileManager(tmp_path)
    profile.create(tmp_path / "current", mode="portable", password=CURRENT_PASSWORD)
    profile.vault().put("chat", b"current profile")
    yield profile
    profile.lock()


def inventory(root):
    return {path.relative_to(root): path.read_bytes() if path.is_file() else None for path in root.rglob("*")}


@pytest.mark.parametrize("use_recovery", [False, True])
def test_legacy_restore_rekeys_both_domains_and_preserves_backup(manager, legacy_backup, tmp_path, use_recovery):
    backup, keys, expiry, recovery = legacy_backup
    before = inventory(backup)
    old_header = (backup / "header.json").read_bytes()
    destination = tmp_path / "restored"
    credentials = {"recovery_key": recovery} if use_recovery else {"password": BACKUP_PASSWORD}
    old_id = json.loads(old_header)["profile_id"]
    old_root = manager.locator.root
    manager.restore(backup, destination, mode="portable", new_password=RESTORED_PASSWORD, **credentials)
    restored = manager.vault()
    assert restored.root == destination and restored.profile_id == old_id
    assert restored._password_kdf_cost() == KdfCost(3, 256 * 1024**2)
    assert all(restored._key(domain) != keys[domain] for domain in Domain)
    assert restored.read("chat") == b"conversation"
    assert restored.read("attachment") == b"synthetic attachment"
    assert restored.record_references("chat") == ("attachment",)
    assert restored.retention("attachment") == (False, expiry)
    assert not restored.record_exists("saved/api_key")
    secret_object = restored.record_version("saved/api_key", domain=Domain.CREDENTIAL) + ".bin"
    assert (destination / "objects" / secret_object).read_bytes() != (backup / "objects" / secret_object).read_bytes()
    assert restored.read("saved/api_key", domain=Domain.CREDENTIAL) == SECRET.encode()
    provider = CredentialProvider(manager.session)
    assert provider.has_saved_api_key("ask") and not provider.begin("ask")
    with pytest.raises(CredentialsRequired):
        provider.saved_token("saved", kind="access_token")
    assert provider.begin("saved")
    assert provider.saved_token("saved", kind="access_token") == "synthetic token"
    assert old_root.is_dir() and inventory(backup) == before
    manager.lock()

    restarted = ProfileManager(tmp_path)
    assert restarted.locator.root == destination
    with pytest.raises(InvalidCredentials):
        restarted.unlock(BACKUP_PASSWORD)
    with pytest.raises(InvalidCredentials):
        restarted.unlock(recovery_key=recovery)
    header = destination / "header.json"
    restored_header = header.read_bytes()
    try:
        header.write_bytes(old_header)
        with pytest.raises(RecoveryRequired):
            Vault(destination).unlock(BACKUP_PASSWORD)
    finally:
        header.write_bytes(restored_header)
    restarted.unlock(RESTORED_PASSWORD)
    try:
        assert restarted.vault().read("chat") == b"conversation"
        assert inventory(backup) == before
    finally:
        restarted.lock()


@pytest.mark.parametrize("method", ["wrong-password", "wrong-recovery", "password-reuse", "recovery-password-reuse"])
def test_rejected_restore_keeps_current_selection_and_backup(manager, legacy_backup, tmp_path, method):
    backup, _, _, recovery = legacy_backup
    before = inventory(backup)
    destination = tmp_path / "new-parent" / "restored"
    credentials, replacement, error = {
        "wrong-password": ({"password": b"incorrect"}, RESTORED_PASSWORD, InvalidCredentials),
        "wrong-recovery": ({"recovery_key": b"x" * 32}, RESTORED_PASSWORD, InvalidCredentials),
        "password-reuse": ({"password": BACKUP_PASSWORD}, BACKUP_PASSWORD, VaultError),
        "recovery-password-reuse": ({"recovery_key": recovery}, BACKUP_PASSWORD, VaultError),
    }[method]
    session, locator = manager.session, manager.locator
    with pytest.raises(error):
        manager.restore(backup, destination, mode="portable", new_password=replacement, **credentials)
    assert manager.active and manager.session is session and manager.locator == locator
    assert not destination.parent.exists() and inventory(backup) == before


@pytest.mark.skipif(os.name != "nt", reason="Windows extended-length path aliases")
def test_restore_rejects_destination_alias_inside_backup(manager, legacy_backup):
    backup, _, _, _ = legacy_backup
    before = inventory(backup)
    destination = Path("\\\\?\\" + str(backup / "nested" / "restored"))
    assert not destination.is_relative_to(backup)
    current = manager.session
    with pytest.raises(VaultError, match="outside the backup"):
        manager.restore(backup, destination, mode="portable", password=BACKUP_PASSWORD, new_password=RESTORED_PASSWORD)
    assert manager.active and manager.session is current and inventory(backup) == before


def test_restore_verification_failure_never_activates_destination(manager, legacy_backup, tmp_path, monkeypatch):
    backup, _, _, _ = legacy_backup
    before = inventory(backup)
    current = manager.session
    destination = tmp_path / "restored"

    def reject_stage(vault, *args, **kwargs):
        assert vault.root == destination
        raise RecoveryRequired("Synthetic staged verification failure.")

    monkeypatch.setattr(Vault, "_verify_objects", reject_stage)
    with pytest.raises(RecoveryRequired):
        manager.restore(backup, destination, mode="portable", password=BACKUP_PASSWORD, new_password=RESTORED_PASSWORD)
    assert manager.active and manager.session is current and manager.vault().read("chat") == b"current profile"
    assert not destination.exists() and inventory(backup) == before


def test_restore_can_replace_a_malformed_locator(manager, legacy_backup, tmp_path):
    backup, _, _, _ = legacy_backup
    before = inventory(backup)
    manager.lock()
    manager.bootstrap.path.write_bytes(b"{malformed locator")
    recovery_manager = ProfileManager(tmp_path)
    assert recovery_manager.bootstrap_error and recovery_manager.locator is None
    destination = tmp_path / "restored"
    try:
        recovery_manager.restore(backup, destination, mode="portable", password=BACKUP_PASSWORD,
                                 new_password=RESTORED_PASSWORD)
        assert recovery_manager.active and not recovery_manager.bootstrap_error
        assert ProfileManager(tmp_path).locator.root == destination
        assert inventory(backup) == before
    finally:
        recovery_manager.lock()


@pytest.mark.parametrize("published", [False, True])
def test_restore_locator_write_failure_resolves_publication(manager, legacy_backup, tmp_path, monkeypatch, published):
    backup, _, _, _ = legacy_backup
    before = inventory(backup)
    current, destination = manager.locator.root, tmp_path / "restored"
    save = manager.bootstrap.save

    def fail(value):
        assert not manager.active
        with pytest.raises(VaultBusy):
            Vault(destination).unlock(RESTORED_PASSWORD)
        if published:
            save(value)
        raise OSError("Synthetic locator publication error.")

    monkeypatch.setattr(manager.bootstrap, "save", fail)
    if published:
        manager.restore(backup, destination, mode="portable", password=BACKUP_PASSWORD, new_password=RESTORED_PASSWORD)
        assert manager.active and manager.locator.root == destination
    else:
        with pytest.raises(OSError):
            manager.restore(backup, destination, mode="portable", password=BACKUP_PASSWORD, new_password=RESTORED_PASSWORD)
        assert not manager.active and manager.locator.root == current
        restored = Vault(destination)
        restored.unlock(RESTORED_PASSWORD)
        with restored:
            assert restored.read("chat") == b"conversation"
    assert inventory(backup) == before


@pytest.mark.parametrize("after_switch", [False, True])
def test_interrupted_restore_leaves_a_reopenable_selection(manager, legacy_backup, tmp_path, after_switch):
    backup, _, _, _ = legacy_backup
    before = inventory(backup)
    current, destination = manager.locator.root, tmp_path / "restored"
    manager.lock()
    script = r"""
import os
from pathlib import Path
import sys
from app.vault import crypto
from app.vault.profiles import ProfileManager

manager = ProfileManager(Path(sys.argv[1]))
password, replacement = sys.stdin.buffer.read().split(b"\n")
if sys.argv[4] == "True":
    save = manager.bootstrap.save
    def exit_after_switch(value):
        save(value)
        os._exit(73)
    manager.bootstrap.save = exit_after_switch
else:
    write = crypto.rekey_object
    def exit_after_object(*args, **kwargs):
        write(*args, **kwargs)
        os._exit(73)
    crypto.rekey_object = exit_after_object
manager.restore(sys.argv[2], sys.argv[3], mode="portable", password=password, new_password=replacement)
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", script, str(tmp_path), str(backup), str(destination), str(after_switch)],
        input=BACKUP_PASSWORD + b"\n" + RESTORED_PASSWORD, capture_output=True, timeout=30)
    assert result.returncode == 73, result.stderr.decode(errors="replace")
    assert inventory(backup) == before
    restarted = ProfileManager(tmp_path)
    assert restarted.locator.root == (destination if after_switch else current)
    restarted.unlock(RESTORED_PASSWORD if after_switch else CURRENT_PASSWORD)
    try:
        assert restarted.vault().read("chat") == (b"conversation" if after_switch else b"current profile")
        if after_switch:
            assert restarted.vault().read("saved/api_key", domain=Domain.CREDENTIAL) == SECRET.encode()
        else:
            assert not (destination / "header.json").exists()
    finally:
        restarted.lock()
