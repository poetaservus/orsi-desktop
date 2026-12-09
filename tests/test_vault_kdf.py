"""Focused Argon2id defaults, upgrade, and header publication checks."""
import json
import subprocess
import sys

import pytest

from app.vault import crypto, files
from app.vault.engine import Vault
from app.vault.profiles import ProfileManager
from app.vault.types import Domain, InvalidCredentials, KdfCost, RecoveryRequired, VaultError


PASSWORD = b"synthetic password for Argon2id tests"
MIB = 1024**2
LEGACY = KdfCost(2, 64 * MIB)
MODERATE = KdfCost(3, 256 * MIB)


def stored_kdf(root):
    return json.loads((root / "header.json").read_bytes())["password"]["kdf"]


def assert_cost(root, cost):
    kdf = stored_kdf(root)
    assert (kdf["name"], kdf["operations"], kdf["memory_bytes"]) == ("argon2id13", cost.operations, cost.memory_bytes)


@pytest.fixture
def legacy_vault(tmp_path):
    vault = Vault.create(tmp_path / "legacy", PASSWORD, cost=LEGACY)
    yield vault
    vault.lock()


@pytest.mark.parametrize("mode", ["local", "portable"])
def test_new_profile_uses_moderate_kdf_and_reopens(tmp_path, mode):
    manager = ProfileManager(tmp_path)
    root = tmp_path / "profile"
    manager.create(root, mode=mode, password=PASSWORD)
    try:
        assert_cost(root, MODERATE)
        manager.lock()
        manager.unlock(PASSWORD)
        vault = manager.vault()
        assert not vault.password_kdf_upgrade_available
        header = (root / "header.json").read_bytes()
        assert vault.upgrade_password_kdf(current_password=PASSWORD) is False
        assert (root / "header.json").read_bytes() == header
    finally:
        manager.lock()


def test_legacy_unlock_and_opt_in_upgrade_preserve_keys_recovery_and_ciphertext(legacy_vault):
    vault = legacy_vault
    vault.put("personal/sample", b"synthetic personal data")
    vault.put("cloud/api_key", b"synthetic credential", domain=Domain.CREDENTIAL)
    recovery = vault.generate_recovery_key(current_password=PASSWORD)
    header_path = vault.root / "header.json"
    before = header_path.read_bytes()
    old_header = json.loads(before)
    old_slot = old_header["password"]
    stored = [vault.root / "state.bin", *(vault.root / "objects").glob("*.bin")]
    ciphertext = {path: path.read_bytes() for path in stored}
    vault.lock()
    vault.unlock(PASSWORD)
    assert_cost(vault.root, LEGACY)
    assert header_path.read_bytes() == before and vault.password_kdf_upgrade_available

    assert vault.upgrade_password_kdf(current_password=PASSWORD) is True
    assert_cost(vault.root, MODERATE)
    assert stored_kdf(vault.root)["salt"] != old_slot["kdf"]["salt"]
    assert json.loads(header_path.read_bytes())["recovery"] == old_header["recovery"]
    assert {path: path.read_bytes() for path in stored} == ciphertext
    # A previous authenticated wrapper still supplies the keys used by this vault.
    old_keys = crypto.unseal(crypto.unb64(old_slot["wrapped_keys"]), crypto.derive(PASSWORD, old_slot["kdf"]),
                             vault._wrapper_context("password", old_slot["kdf"]))
    assert old_keys == bytes(vault._keys)
    vault.lock()
    vault.unlock(PASSWORD)
    assert vault.read("personal/sample") == b"synthetic personal data"
    assert vault.read("cloud/api_key", domain=Domain.CREDENTIAL) == b"synthetic credential"
    vault.lock()
    vault.unlock_with_recovery(recovery)


def test_kdf_upgrade_requires_password_even_in_recovery_session(legacy_vault):
    vault = legacy_vault
    recovery = vault.generate_recovery_key(current_password=PASSWORD)
    header = (vault.root / "header.json").read_bytes()
    vault.lock()
    vault.unlock_with_recovery(recovery)
    for rejected in (None, b"wrong password", recovery):
        with pytest.raises(InvalidCredentials):
            vault.upgrade_password_kdf(current_password=rejected)
    assert (vault.root / "header.json").read_bytes() == header
    assert vault.password_kdf_upgrade_available
    assert vault.upgrade_password_kdf(current_password=PASSWORD) is True


@pytest.mark.parametrize(("start", "target"), [
    (KdfCost(4, 64 * MIB), KdfCost(4, 256 * MIB)),
    (KdfCost(2, 256 * MIB), MODERATE),
])
def test_kdf_upgrade_never_reduces_either_parameter(tmp_path, start, target):
    with Vault.create(tmp_path / "profile", PASSWORD, cost=start) as vault:
        assert vault.password_kdf_upgrade_available
        assert vault.upgrade_password_kdf(current_password=PASSWORD) is True
        assert_cost(vault.root, target)
        assert not vault.password_kdf_upgrade_available


@pytest.mark.parametrize("published", [False, True])
def test_kdf_upgrade_reopens_after_process_death_at_header_replacement(legacy_vault, published):
    root = legacy_vault.root
    legacy_vault.put("personal/sample", b"synthetic record")
    legacy_vault.lock()
    script = r"""
import os
from pathlib import Path
import sys
from app.vault import files
from app.vault.engine import Vault

vault = Vault(Path(sys.argv[1]))
password = sys.stdin.buffer.read()
vault.unlock(password)
replace = files.replace_state_file
def stop_before_acknowledgment(staged, destination):
    if destination == vault.root / "header.json":
        if sys.argv[2] == "True":
            replace(staged, destination)
        os._exit(73)
    replace(staged, destination)
files.replace_state_file = stop_before_acknowledgment
vault.upgrade_password_kdf(current_password=password)
"""
    result = subprocess.run([sys.executable, "-I", "-B", "-c", script, str(root), str(published)],
                            input=PASSWORD, capture_output=True, timeout=30)
    assert result.returncode == 73, result.stderr.decode(errors="replace")
    legacy_vault.unlock(PASSWORD)
    assert_cost(root, MODERATE if published else LEGACY)
    assert legacy_vault.read("personal/sample") == b"synthetic record"
    assert not list(root.glob(".pending-*"))


def test_kdf_upgrade_recovers_lost_publication_acknowledgment(legacy_vault, monkeypatch):
    write = files.atomic_write

    def lose_acknowledgment(path, data, **kwargs):
        write(path, data, **kwargs)
        if path.name == "header.json":
            raise OSError("Synthetic error after header replacement.")

    monkeypatch.setattr(files, "atomic_write", lose_acknowledgment)
    assert legacy_vault.upgrade_password_kdf(current_password=PASSWORD) is True
    assert_cost(legacy_vault.root, MODERATE)
    assert not legacy_vault.password_kdf_upgrade_available


@pytest.mark.parametrize(("operations", "memory"), [
    (1, 64 * MIB), (7, 64 * MIB), (True, 64 * MIB), (3.0, 64 * MIB),
    (2, 64 * MIB - 1), (3, 256 * MIB + 1), (3, 64.0 * MIB),
])
def test_kdf_bounds_remain_unchanged(operations, memory):
    with pytest.raises(VaultError):
        KdfCost(operations, memory)
    assert KdfCost(2, 64 * MIB) == LEGACY
    assert KdfCost(6, 256 * MIB).operations == 6


def test_unsupported_stored_kdf_is_rejected_before_derivation(legacy_vault, monkeypatch):
    vault = legacy_vault
    vault.lock()
    header = vault.root / "header.json"
    tampered = json.loads(header.read_bytes())
    tampered["password"]["kdf"]["memory_bytes"] = 256 * MIB + 1
    header.write_bytes(json.dumps(tampered).encode())
    monkeypatch.setattr(crypto, "derive", lambda *args: pytest.fail("Invalid stored parameters reached Argon2id"))
    with pytest.raises(RecoveryRequired, match="Unsupported password derivation cost"):
        vault.unlock(PASSWORD)
