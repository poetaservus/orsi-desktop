"""Explicit profile selection and controls; public bootstrap contains only a locator."""
from dataclasses import dataclass
from pathlib import Path
import json
import os
import shutil
import stat
from uuid import UUID, uuid4

from app.state.storage import JsonStore
from app.vault import files
from app.vault.session import ProfileSession
from app.vault.types import (BackupPolicy, Domain, ProfileNotFound, RecoveryRequired,
                             State, StorageUnavailable, VaultError, VaultLocked)


@dataclass(frozen=True)
class ProfileLocator:
    root: Path
    mode: str
    encrypted: bool
    profile_id: str


class PlainProfile:
    encrypted = False

    def __init__(self, root):
        self.root, self.state = Path(root).absolute(), State.UNLOCKED
        files.ordinary(self.root)
        self._lease = files.Lease(self.root, child_directories=())

    def lock(self):
        if self._lease is not None:
            self._lease.close()
            self._lease = None
        self.state = State.LOCKED


class ProfileManager:
    def __init__(self, application_root, *, bootstrap=None):
        self.application_root = Path(application_root).absolute()
        self.bootstrap = JsonStore(bootstrap or self.application_root / "state/profile_locator_v1.json")
        from app.vault.profile_cleanup import ProfileCopies
        self.copies = ProfileCopies(self.application_root)
        self.session = None
        self.known_roots = set()
        self.profile_deleted = False
        self._load_locator()

    def _load_locator(self, *, selection_required=False):
        self.locator = None
        self.bootstrap_error = selection_required
        try:
            data = self.bootstrap.load()
            if data is not None:
                if (not isinstance(data, dict) or set(data) != {"version", "location", "relative", "mode", "encrypted", "profile_id"}
                        or data["version"] != 1 or type(data["relative"]) is not bool
                        or type(data["encrypted"]) is not bool or data["mode"] not in {"local", "portable"}
                        or not isinstance(data["location"], str) or not data["location"]):
                    raise ValueError()
                UUID(data["profile_id"])
                root = Path(data["location"])
                if data["relative"]:
                    if root.is_absolute() or ".." in root.parts:
                        raise ValueError()
                    root = self.application_root / root
                elif not root.is_absolute():
                    raise ValueError()
                self.locator = ProfileLocator(root.absolute(), data["mode"], data["encrypted"], data["profile_id"])
                self.known_roots.add(self.locator.root)
                self.bootstrap_error = False
        except (OSError, ValueError, TypeError, KeyError):
            # An unreadable selection must never fall back to legacy personal data.
            self.bootstrap_error = True

    @property
    def active(self):
        return self.session is not None and self.session._active and self.session._vault.state == State.UNLOCKED

    @property
    def encrypted(self):
        return self.locator is not None and self.locator.encrypted

    @staticmethod
    def _check_location(root, encrypted):
        """Inspect public file metadata without opening or recreating a profile."""
        try:
            files.ordinary(root)
            try:
                info = root.lstat()
            except FileNotFoundError:
                raise ProfileNotFound("The selected profile location is missing.") from None
            if not stat.S_ISDIR(info.st_mode):
                raise RecoveryRequired("The selected profile location is not a directory.")
            for name in (("header.json", "state.bin") if encrypted else ("profile.json",)):
                path = root / name
                files.ordinary(path)
                try:
                    info = path.lstat()
                except FileNotFoundError:
                    raise RecoveryRequired("Required profile files are missing.") from None
                if not stat.S_ISREG(info.st_mode):
                    raise RecoveryRequired("Required profile files are not regular files.")
        except OSError:
            raise StorageUnavailable("Cannot inspect the selected profile location.") from None

    def selection_error(self):
        if self.locator is None or self.active or self.deletion_pending:
            return None
        try:
            self._check_location(self.locator.root, self.locator.encrypted)
        except VaultError as error:
            return error
        return None

    def default_location(self, mode="local"):
        if mode == "portable":
            return self.application_root / "profiles" / uuid4().hex
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local"))
        return base / "O.R.S.I/profiles" / uuid4().hex

    def _remember(self, locator, *, recoverable=False, replace_unreadable=False):
        self.copies.remember(locator.root, locator.profile_id, locator.encrypted, portable=locator.mode == "portable")
        relative = locator.mode == "portable" and locator.root.is_relative_to(self.application_root)
        location = locator.root.relative_to(self.application_root) if relative else locator.root
        value = {"version": 1, "location": str(location), "relative": relative,
                 "mode": locator.mode, "encrypted": locator.encrypted, "profile_id": locator.profile_id}
        if recoverable:
            try:
                previous = self.bootstrap.load()
            except (OSError, ValueError):
                if not replace_unreadable:
                    raise
                # Restore can replace a damaged locator. With no known previous
                # value, only the expected new locator can resolve a write error.
                previous = object()
            self.bootstrap.save_recoverable(value, expected=value, previous=previous, decode=json.loads)
        else:
            self.bootstrap.save(value)
        self.locator, self.bootstrap_error = locator, False
        self.profile_deleted = False
        self.known_roots.add(locator.root)

    def lock(self):
        if self.session is not None:
            self.session.lock()
            self.session = None

    def use_legacy(self):
        self._check_deletion()
        self.lock()
        self.bootstrap.path.unlink(missing_ok=True)
        self.locator, self.bootstrap_error = None, False
        self.profile_deleted = False

    def renew(self):
        self.require_active()
        self.session = self.session.renew()

    def require_active(self):
        if not self.active:
            raise VaultLocked("Unlock the selected profile to continue.")
        self.session.require_active()
        return self.session._vault

    def vault(self):
        backend = self.require_active()
        if not self.encrypted:
            raise VaultError("This control requires an encrypted profile.")
        return backend

    def _bind_workspace_budget(self, backend):
        from app.portable.workspace import usage
        backend.external_usage = lambda: usage(self.application_root / "workspace")

    def create(self, root, *, mode="local", encrypted=True, password=b"", quota_bytes=1024**3,
               credential_policy="ask_each_session"):
        self._check_deletion()
        if mode not in {"local", "portable"} or type(encrypted) is not bool:
            raise VaultError("Choose local or portable personal storage.")
        if credential_policy not in {"ask_each_session", "save_encrypted"} or (not encrypted and credential_policy != "ask_each_session"):
            raise VaultError("Saved credentials require an encrypted profile.")
        root = Path(root).absolute()
        self._new_location(root)
        self.lock()
        if encrypted:
            from app.vault.engine import Vault
            backend = Vault.create(root, password, quota_bytes=quota_bytes)
            identity = backend._header["profile_id"]
        else:
            files.ordinary(root)
            root.mkdir(parents=True, exist_ok=False)
            identity = str(uuid4())
            files.atomic_write(root / "profile.json", json.dumps({"version": 1, "profile_id": identity}).encode())
            backend = PlainProfile(root)
        session = ProfileSession(backend, protected_roots=self.known_roots)
        try:
            # Full setup preferences stay inside the selected profile.
            JsonStore(session.storage_path("setup/profile_v1.json")).save({"credential_policy": credential_policy,
                "idle_lock_minutes": 0, "storage_guidance_dismissed": False})
            self._remember(ProfileLocator(root, mode, encrypted, identity))
            self.session = session
        except BaseException:
            session.lock()
            raise
        if encrypted:
            self._bind_workspace_budget(backend)
        return session

    def select(self, root, *, mode="local", encrypted=True, password=None, recovery_key=None,
               _expected_id=None, _on_authenticated=None, check_cancelled=lambda: None):
        self._check_deletion()
        if mode not in {"local", "portable"} or type(encrypted) is not bool:
            raise VaultError("Choose local or portable personal storage.")
        self.lock()
        root = Path(root).absolute()
        self._check_location(root, encrypted)
        try:
            if encrypted:
                from app.vault.engine import Vault
                backend = Vault(root)
                if recovery_key is None:
                    backend.unlock(password, on_authenticated=_on_authenticated, check_cancelled=check_cancelled)
                else:
                    backend.unlock_with_recovery(recovery_key, on_authenticated=_on_authenticated,
                                                 check_cancelled=check_cancelled)
                identity = backend._header["profile_id"]
            else:
                data = json.loads(files.read_bytes(root / "profile.json", 4096))
                if set(data) != {"version", "profile_id"} or data["version"] != 1:
                    raise VaultError("Select an O.R.S.I personal profile directory.")
                identity = str(UUID(data["profile_id"]))
                backend = PlainProfile(root)
        except (OSError, StorageUnavailable):
            # The location may disappear between the metadata check and opening.
            self._check_location(root, encrypted)
            raise StorageUnavailable("Cannot open the selected profile storage.") from None
        try:
            if _expected_id is not None and identity != _expected_id:
                raise VaultError("This location contains a different profile. Select it explicitly.")
            check_cancelled()
            if encrypted:
                backend.maintain_on_open()
                self._bind_workspace_budget(backend)
            check_cancelled()
            self._remember(ProfileLocator(root, mode, encrypted, identity))
            if encrypted:
                self.known_roots.update(self.copies.path(item) for item in self.copies.entries()
                                        if item["profile_id"] == identity)
            self.session = ProfileSession(backend, protected_roots=self.known_roots)
        except BaseException:
            backend.lock()
            self.session = None
            raise
        return self.session

    def unlock(self, password=None, *, recovery_key=None, on_authenticated=None, check_cancelled=lambda: None):
        if self.locator is None:
            raise VaultError("Select a personal profile first.")
        expected = self.locator
        session = self.select(expected.root, mode=expected.mode, encrypted=expected.encrypted,
                              password=password, recovery_key=recovery_key, _expected_id=expected.profile_id,
                              _on_authenticated=on_authenticated, check_cancelled=check_cancelled)
        return session

    def settings(self):
        self.require_active()
        return JsonStore(self.session.storage_path("setup/profile_v1.json"))

    def configure(self, **changes):
        allowed = {"credential_policy", "idle_lock_minutes", "storage_guidance_dismissed"}
        if set(changes) - allowed:
            raise VaultError("Invalid profile setting.")
        if "idle_lock_minutes" in changes and (type(changes["idle_lock_minutes"]) is not int or not 0 <= changes["idle_lock_minutes"] <= 1440):
            raise VaultError("Choose an idle lock between 0 and 1440 minutes.")
        if "storage_guidance_dismissed" in changes and type(changes["storage_guidance_dismissed"]) is not bool:
            raise VaultError("Invalid storage guidance preference.")
        if "credential_policy" in changes and (changes["credential_policy"] not in {"ask_each_session", "save_encrypted"}
                or not self.encrypted and changes["credential_policy"] != "ask_each_session"):
            raise VaultError("Saved credentials require an encrypted profile.")
        store = self.settings()
        value = store.load({})
        store.save({**value, **changes})

    def guidance(self):
        return self.active and self.encrypted and not self.settings().load({}).get("storage_guidance_dismissed", False)

    def usage(self, *, check_cancelled=lambda: None):
        backend = self.require_active()

        def inventory(directory):
            if not directory.is_dir():
                return 0
            total = 0
            for _, size in files.iter_files(directory):
                check_cancelled()
                total += size
            return total

        application = inventory(self.application_root / "app")
        models = inventory(self.application_root / "models")
        runtime = inventory(self.application_root / "runtime")
        check_cancelled()
        personal = backend.usage_bytes() if self.encrypted else inventory(backend.root)
        from app.portable.workspace import usage
        personal += usage(self.application_root / "workspace", check_cancelled=check_cancelled)
        check_cancelled()
        return {"application": application + runtime, "models": models, "personal": personal,
            "quota": backend.quota_bytes if self.encrypted else None, "free": shutil.disk_usage(backend.root).free}

    @property
    def deletion_pending(self):
        return self.copies.pending.path.exists()

    def _check_deletion(self):
        if self.deletion_pending:
            from app.vault.profile_cleanup import ProfileDeletionError
            raise ProfileDeletionError("Finish the pending profile deletion first.")

    def deletion_targets(self, *, extra_roots=()):
        if self.deletion_pending:
            job = self.copies.job()
            return tuple(self.copies.path(entry) for entry in job["locations"])
        self.require_active()
        from app.vault.profile_cleanup import identity, ProfileDeletionError
        extra_roots = {Path(root).absolute() for root in extra_roots}
        for root in extra_roots:
            self.copies.safe_root(root)
            if identity(root, self.encrypted) != self.locator.profile_id:
                raise ProfileDeletionError("The chosen copy belongs to a different profile.")
        try:
            return self.copies.targets(self.locator, self.known_roots | extra_roots)
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise ProfileDeletionError("Could not verify the recorded profile copies.") from error

    def delete_current(self, *, consent=False, extra_roots=()):
        if consent is not True:
            raise VaultError("Profile deletion requires explicit confirmation.")
        if not self.deletion_pending:
            roots = self.deletion_targets(extra_roots=extra_roots)
            for root in extra_roots:
                self.copies.remember(root, self.locator.profile_id, self.encrypted, portable=self.locator.mode == "portable")
            self.copies.begin(self.locator, roots)
        # Revoke paths/streams, join workers and clear credentials before removing files.
        try:
            self.lock()
            removed = self.copies.remove()
            self.bootstrap.path.unlink(missing_ok=True)
            self.copies.pending.path.unlink()
        except Exception as error:
            from app.vault.profile_cleanup import ProfileDeletionError
            raise ProfileDeletionError("Profile deletion needs a retry.") from error
        self.known_roots = {root for root in self.known_roots if not any(root.is_relative_to(parent) for parent in removed)}
        self.locator, self.bootstrap_error = None, False
        self.profile_deleted = True

    def backup(self, destination=None):
        self._check_deletion()
        vault = self.vault()
        if destination is not None:
            destination = Path(destination).absolute()
            self._new_location(destination)
            self.copies.remember(destination, self.locator.profile_id, True, portable=self.locator.mode == "portable")
            self.known_roots.add(destination)
        return vault.backup(destination)

    def relocate(self, destination, *, mode):
        self._check_deletion()
        self.vault()
        if mode not in {"local", "portable"}:
            raise VaultError("Choose local or portable storage for the copy.")
        self._new_location(Path(destination).absolute())
        # Stop every writer before taking the relocation snapshot.
        self.renew()
        destination = self.backup(destination)
        # _snapshot authenticates every copied object before selection changes.
        from app.vault.engine import Vault
        copied = Vault(destination)
        # Renew only after a verified copy; source and its independent backups remain.
        self.lock()
        self._remember(ProfileLocator(destination, mode, True, self.locator.profile_id))
        return copied.root

    def rotate_keys(self, destination, *, current_password, new_password):
        self._check_deletion()
        source = self.vault()
        from app.vault.crypto import password
        password(new_password)
        if current_password == new_password:
            raise VaultError("Choose a different password for the rotated profile.")
        destination = Path(os.path.abspath(destination))
        self._new_location(destination)
        if destination.exists():
            raise FileExistsError(destination)
        source._reauthenticate_password(current_password)
        self.renew()
        with self.session.operation(), source._stage_key_rotation(destination, new_password) as staged:
            # Keep both leases until the single locator switch is acknowledged.
            self.known_roots.add(staged.root)
            try:
                self._remember(ProfileLocator(staged.root, self.locator.mode, True, staged.profile_id), recoverable=True)
            except BaseException:
                # The locator may already point at the destination. Never let
                # the renewed source session admit writers on a failed switch.
                try:
                    self.lock()
                finally:
                    self._load_locator(selection_required=True)
                raise
            self.lock()
        return destination

    def restore(self, source, destination, *, mode, new_password, password=None, recovery_key=None):
        self._check_deletion()
        if mode not in {"local", "portable"}:
            raise VaultError("Choose local or portable storage for the restored profile.")
        source, destination = Path(os.path.abspath(source)), Path(os.path.abspath(destination))
        self._new_location(destination)
        from app.vault.engine import Vault
        backend = Vault.restore(source, destination, new_password=new_password, password=password,
                                recovery_key=recovery_key)
        try:
            # Keep the verified destination leased while revoking the old session and switching the locator.
            self.lock()
            self.copies.remember(source, backend.profile_id, True, portable=mode == "portable")
            self.known_roots.add(source)
            self._bind_workspace_budget(backend)
            session = ProfileSession(backend, protected_roots=self.known_roots)
            try:
                self._remember(ProfileLocator(backend.root, mode, True, backend.profile_id),
                               recoverable=True, replace_unreadable=True)
            except BaseException:
                self._load_locator(selection_required=True)
                raise
            self.session = session
        except BaseException:
            backend.lock()
            raise

    def _new_location(self, root):
        files.ordinary(root)
        if any(root.is_relative_to(known) or known.is_relative_to(root) for known in self.known_roots):
            raise VaultError("Choose a new independent directory outside existing profiles.")

    def maintenance(self):
        vault = self.vault()
        vault.expire()
        vault.prune_backups()
        return vault.cleanup()

    def delete_abandoned_drafts(self, *, owned_ids=()):
        vault = self.vault()
        owned_ids = set(owned_ids)
        paths = []
        for path in vault.list_paths():
            if path.startswith("state/conversation_v1/attachments/") and path.endswith("/metadata.json"):
                retained, expiry = vault.retention(path)
                if retained and expiry is not None and path.split("/")[-2] not in owned_ids:
                    paths.append(path)
        if paths:
            vault.delete(tuple(paths))
        return len(paths)

    def delete_records(self, paths, *, discard_managed_backups=False):
        vault = self.vault()
        paths = tuple(paths)
        # Active history/preferences have live consumers; use their normal controls.
        if not paths or any(not p.startswith(("state/conversation_v1/archives/", "imports/", "documents/",
                "templates/", "instructions/", "personality/", "memory/", "drafts/", "indexes/", "context/")) for p in paths):
            raise VaultError("Select saved history, imported material or personal records to delete.")
        from hashlib import sha256
        import re
        from app.conversation.store import _MAX_CONVERSATION_BYTES
        from app.orchestration.store import command_identity

        prefix = "state/conversation_v1/archives/"
        associated = set()
        # Hold the same vault operation across reading archive ownership and
        # committing both sets of deletions, including records created by old versions.
        with self.session.operation(), vault._operation():
            current = "state/conversation_v1/conversation.json"
            current_identity = None
            if any(path.startswith(prefix) for path in paths) and vault.record_exists(current):
                try:
                    if vault.size_bytes(current) > _MAX_CONVERSATION_BYTES:
                        raise ValueError
                    current_identity = json.loads(vault.read(current))["conversation_id"]
                    if not isinstance(current_identity, str):
                        raise ValueError
                except (ValueError, KeyError, TypeError, RecursionError):
                    raise VaultError("Current conversation identity could not be verified.") from None
            for path in paths:
                if not path.startswith(prefix) or not vault.record_exists(path):
                    continue
                try:
                    if vault.size_bytes(path) > _MAX_CONVERSATION_BYTES:
                        raise ValueError
                    record = json.loads(vault.read(path))
                    identity = record["conversation_id"]
                    turns = record.get("turns", [])
                    if (not isinstance(identity, str)
                            or path != prefix + sha256(identity.encode()).hexdigest() + ".json"
                            or not isinstance(turns, list)):
                        raise ValueError
                    if identity == current_identity:
                        raise VaultError("Open another conversation before deleting this one.")
                    for turn in turns:
                        turn_id = turn["turn_id"]
                        if not isinstance(turn_id, str) or not re.fullmatch(r"turn-[1-9][0-9]*", turn_id):
                            raise ValueError
                        associated.add(f"state/runs_v2/{command_identity(identity, turn_id)}.json")
                except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
                    raise VaultError("Conversation ownership could not be verified. Its records were preserved.") from None
            return vault.delete((*paths, *sorted(associated)), discard_managed_backups=discard_managed_backups)


def public_error(error):
    """Fixed UI errors never interpolate source, provider or exception contents."""
    from app.vault.types import InvalidCredentials, RecoveryRequired, StorageUnavailable, QuotaExceeded, VaultBusy
    from app.vault.types import MigrationConflict, OriginalChanged, UnverifiedMigration
    from app.vault.profile_cleanup import ProfileDeletionError
    if isinstance(error, ProfileDeletionError):
        return "Profile deletion needs attention. Reconnect its recorded locations, close other instances, then retry deletion."
    if isinstance(error, MigrationConflict):
        return "Matching records already contain different data. Choose explicit replacement or import fewer categories."
    if isinstance(error, OriginalChanged):
        return "An original or protected copy changed. Prepare the import again; originals were preserved."
    if isinstance(error, UnverifiedMigration):
        return "Migration verification is incomplete. Originals remain; retry the import before choosing cleanup."
    if isinstance(error, FileExistsError):
        return "The destination already exists. Choose a new directory; existing files were preserved."
    if isinstance(error, ProfileNotFound):
        return ("Your saved profile could not be found. It may have been deleted or moved, or its drive disconnected. "
                "Create a profile, select an existing one or restore a backup.")
    if isinstance(error, FileNotFoundError):
        return "The selected profile or source file is missing. Reconnect its location or select it again."
    if isinstance(error, InvalidCredentials):
        return "Could not unlock. Check the password or recovery key and try again."
    if isinstance(error, QuotaExceeded):
        return "The profile is full. Increase its quota or manage saved data, then retry."
    if isinstance(error, StorageUnavailable):
        return "Storage is unavailable, read-only or low on free space. Reconnect or choose a writable location, then retry."
    if isinstance(error, RecoveryRequired):
        return "This profile needs recovery. Preserve it and restore a verified encrypted backup."
    if isinstance(error, VaultBusy):
        return "This profile is open elsewhere. Close the other instance and retry."
    if isinstance(error, VaultLocked):
        return "Unlock the selected profile to continue."
    if isinstance(error, (ImportError, ModuleNotFoundError)):
        return "Encrypted storage needs the optional vault dependency. Install the application's vault extra and retry."
    return "The operation could not finish safely. Review the selected location and choices, then retry."
