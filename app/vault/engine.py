"""Local/portable vault engine. No startup, feature or UI wiring in phase 2.

Immutable encrypted blobs precede one atomic encrypted catalog replacement.
Only the committed catalog grants access; abandoned ciphertext is reclaimable.
"""
from collections import ChainMap
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from hashlib import sha256
from itertools import islice
import hmac
import os
from pathlib import Path, PurePosixPath
import re
import shutil
from threading import Event, Lock, RLock
import time
from uuid import uuid4

from nacl.utils import random

from app.state.atomic import retryable_state_write
from app.vault import crypto as c
from app.vault import files as f
from app.vault.catalog_pages import CatalogPages
from app.vault.types import (
    BackupPolicy, CatalogRecordLimit, Domain, InvalidCredentials, KdfCost, OriginalChanged, QuotaExceeded, RecordWrite,
    RecoveryRequired, State, StorageUnavailable, VaultError, VaultLocked,
)


_ID = re.compile(r"[0-9a-f]{32}")
_PENDING = re.compile(r"\.pending-[0-9a-f]{32}")
_RESERVE = 1024 * 1024
_MAX_HEADER = 16 * 1024
_UNLOCK_VERIFY_WORKERS = 8
_UNLOCK_PARALLEL_THRESHOLD = 64
_UNLOCK_WIDE_WORKERS = 16
_UNLOCK_WIDE_THRESHOLD = 1024
_MAX_CATALOG_RECORDS = 10_000


def _path(value):
    try:
        valid = (isinstance(value, str) and 0 < len(value.encode("utf-8")) <= 2048
                 and not PurePosixPath(value).is_absolute()
                 and not any(ch in value for ch in ("\\", ":", "\0"))
                 and all(part not in {"", ".", ".."} for part in value.split("/")))
    except UnicodeError:
        valid = False
    if not valid:
        raise VaultError("Use a valid relative vault record path.")
    return value


def _integer(value, minimum=0):
    return type(value) is int and value >= minimum


class Vault:
    def __init__(self, root: Path):
        self.root = Path(os.path.abspath(root))
        self.state = State.LOCKED
        self._mutex = RLock()
        self._lease = None
        self._keys = None
        self._header = None
        self._catalog = None
        self._catalog_fingerprint = None
        self._pages = CatalogPages(self)
        self._maintenance_pending = False
        self._usage_cache = None
        self._needs_cleanup = False
        self._obsolete = {}
        self.external_usage = lambda: 0

    @classmethod
    def create(cls, root, password: bytes, *, quota_bytes=1024**3, cost=KdfCost()):
        c.password(password)
        if not _integer(quota_bytes, 4096) or not isinstance(cost, KdfCost):
            raise VaultError("Invalid vault creation limits.")
        vault = cls(root)
        f.ordinary(vault.root)
        try:
            vault.root.mkdir(parents=True, exist_ok=False)
            (vault.root / "objects").mkdir()
            (vault.root / "backups").mkdir()
            vault._lease = f.Lease(vault.root)
            vault._initialize_header(str(uuid4()), password, cost)
            vault._catalog = {"schema_version": 1, "revision": 0, "quota_bytes": quota_bytes,
                "personal": {}, "credential": {}, "backups": [], "backup_policy": {"max_count": 3, "max_age_seconds": 30 * 86400}}
            vault.state = State.UNLOCKED
            header = c.canonical(vault._header)
            catalog = vault._encode_catalog(vault._catalog)
            vault._space(len(header) + len(catalog), quota=quota_bytes)
            # Header last: an incomplete creation cannot unlock as a valid vault.
            f.atomic_write(vault.root / "state.bin", catalog)
            f.atomic_write(vault.root / "header.json", header)
            vault._catalog_fingerprint = sha256(catalog).digest()
            vault._usage_cache = len(header) + len(catalog)
            return vault
        except OSError:
            vault._close(State.UNAVAILABLE)
            raise StorageUnavailable("Vault creation failed; existing data was not replaced.") from None
        except BaseException:
            vault.lock()
            raise

    @property
    def cleanup_pending(self):
        return self._maintenance_pending or bool(self._obsolete)

    @property
    def profile_id(self):
        self._require()
        return self._header["profile_id"]

    def _context(self, role, **values):
        return {"format": c.FORMAT, "version": c.VERSION, "profile_id": self._header["profile_id"],
                "role": role, **values}

    def _wrapper_context(self, role, spec=None):
        return self._context(role, **({"kdf": spec} if spec is not None else {}))

    def _key(self, domain=Domain.PERSONAL):
        offset = 32 if domain == Domain.CREDENTIAL else 0
        return bytes(self._keys[offset:offset + 32])

    def _initialize_header(self, profile_id, password, cost):
        self._keys = bytearray(random(64))
        self._header = {"format": c.FORMAT, "version": c.VERSION, "profile_id": profile_id,
                        "cipher": "xchacha20poly1305-secretstream", "password": {}, "recovery": None}
        self._header["password"] = self._password_wrapper(password, cost)
        self._authenticate_header(self._header)

    def _password_wrapper(self, password, cost):
        spec = c.kdf_spec(cost)
        return {"kdf": spec, "wrapped_keys": c.b64(c.seal(
            bytes(self._keys), c.derive(password, spec), self._wrapper_context("password", spec)))}

    def _authenticate_header(self, header):
        header.pop("auth", None)
        header["auth"] = c.b64(c.seal(b"", self._key(), {"role": "header", "header": header}))

    def _validate_header(self, header):
        if (not isinstance(header, dict) or set(header) != {
                "format", "version", "profile_id", "cipher", "password", "recovery", "auth"}
                or header["format"] != c.FORMAT or type(header["version"]) is not int
                or header["version"] != c.VERSION or header["cipher"] != "xchacha20poly1305-secretstream"):
            raise RecoveryRequired("Unsupported vault format; original storage was preserved.")
        c.identifier(header["profile_id"])
        slot = header["password"]
        if not isinstance(slot, dict) or set(slot) != {"kdf", "wrapped_keys"}:
            raise RecoveryRequired("Invalid password wrapper.")
        spec = slot["kdf"]
        if (not isinstance(spec, dict) or set(spec) != {"name", "operations", "memory_bytes", "salt"}
                or spec["name"] != "argon2id13"):
            raise RecoveryRequired("Unsupported password derivation format.")
        try:
            KdfCost(spec["operations"], spec["memory_bytes"])
        except VaultError:
            raise RecoveryRequired("Unsupported password derivation cost.") from None
        c.unb64(spec["salt"], 16)
        c.unb64(slot["wrapped_keys"], 104)
        recovery = header["recovery"]
        if recovery is not None:
            if not isinstance(recovery, dict) or set(recovery) != {"wrapped_keys"}:
                raise RecoveryRequired("Invalid recovery wrapper.")
            c.unb64(recovery["wrapped_keys"], 104)
        c.unb64(header["auth"], 40)

    def unlock(self, password: bytes, *, on_authenticated=None, check_cancelled=lambda: None):
        c.password(password)
        self._unlock(password=password, on_authenticated=on_authenticated, check_cancelled=check_cancelled)

    def unlock_with_recovery(self, recovery_key: bytes, *, on_authenticated=None, check_cancelled=lambda: None):
        if not isinstance(recovery_key, bytes) or len(recovery_key) != 32:
            raise InvalidCredentials("Invalid recovery key.")
        self._unlock(recovery_key=recovery_key, on_authenticated=on_authenticated, check_cancelled=check_cancelled)

    def _unlock(self, *, password=None, recovery_key=None, on_authenticated=None, check_cancelled=lambda: None):
        with self._mutex:
            self.lock()
            try:
                check_cancelled()
                # Selection of an unrelated/unsupported directory must not create
                # a lease file there. Re-read under the lease before trusting it.
                self._validate_header(c.parse(f.read_bytes(self.root / "header.json", _MAX_HEADER)))
                self._lease = f.Lease(self.root)
                self._open_leased(password=password, recovery_key=recovery_key,
                                  on_authenticated=on_authenticated, check_cancelled=check_cancelled)
            except (OSError, StorageUnavailable):
                self._close(State.UNAVAILABLE)
                raise StorageUnavailable("Vault storage is unavailable or unreadable.") from None
            except RecoveryRequired:
                self._close(State.RECOVERY_REQUIRED)
                raise
            except BaseException:
                self.lock()
                raise

    def _unwrap_keys(self, *, password, recovery_key):
        if (password is None) == (recovery_key is None):
            raise InvalidCredentials("Enter your current profile password or recovery key.")
        if recovery_key is not None and (not isinstance(recovery_key, bytes) or len(recovery_key) != 32):
            raise InvalidCredentials("Invalid recovery key.")
        role = "password" if password is not None else "recovery"
        slot = self._header[role]
        if slot is None:
            raise InvalidCredentials("Recovery is not enabled for this vault.")
        spec = slot["kdf"] if password is not None else None
        key = c.derive(password, spec) if password is not None else recovery_key
        try:
            return c.unseal(c.unb64(slot["wrapped_keys"], 104), key, self._wrapper_context(role, spec))
        except RecoveryRequired:
            raise InvalidCredentials("Password, recovery key or wrapper authentication failed.") from None

    def _read_authenticated_header(self, *, password, recovery_key):
        header = c.parse(f.read_bytes(self.root / "header.json", _MAX_HEADER))
        self._validate_header(header)
        self._header = header
        keys = self._unwrap_keys(password=password, recovery_key=recovery_key)
        if self._keys is not None:
            self._keys[:] = b"\0" * len(self._keys)
        self._keys = bytearray(keys)
        metadata = {k: v for k, v in header.items() if k != "auth"}
        if c.unseal(c.unb64(header["auth"], 40), self._key(), {"role": "header", "header": metadata}) != b"":
            raise RecoveryRequired("Invalid authenticated vault header.")

    def _open_leased(self, *, password=None, recovery_key=None, on_authenticated=None, check_cancelled=lambda: None):
        """Authenticate and verify on-disk state without changing the existing lease."""
        if self._lease is None:
            raise VaultLocked("An exclusive vault lease is required.")
        self._read_authenticated_header(password=password, recovery_key=recovery_key)
        check_cancelled()
        # Presentation can begin while the vault still rejects record access.
        if on_authenticated is not None:
            on_authenticated()
        raw = f.read_bytes(self.root / "state.bin", c.MAX_CATALOG + 40)
        self._catalog = self._decode_catalog(raw, indexed=True)
        self._catalog_fingerprint = sha256(raw).digest()
        self._verify_objects(self.root, self._catalog, check_cancelled=check_cancelled, parallel=os.name == "nt")
        self._cleanup(check_cancelled=check_cancelled)
        check_cancelled()
        self.state = State.UNLOCKED

    def _close(self, state):
        if self._keys is not None:
            self._keys[:] = b"\0" * len(self._keys)
        self._keys = self._header = self._catalog = None
        self._catalog_fingerprint = None
        self._pages = CatalogPages(self)
        self._usage_cache = None
        self._needs_cleanup = False
        self._obsolete.clear()
        self._maintenance_pending = False
        if self._lease is not None:
            self._lease.close()
            self._lease = None
        self.state = state

    def lock(self):
        with self._mutex:
            self.state = State.LOCKING
            self._close(State.LOCKED)

    def __enter__(self):
        self._require()
        return self

    def __exit__(self, *args):
        self.lock()

    def _require(self):
        if self.state != State.UNLOCKED or self._keys is None:
            raise VaultLocked("Unlock the vault before accessing protected data.")

    @contextmanager
    def _operation(self):
        with self._mutex:
            self._require()
            try:
                yield
            except (OSError, StorageUnavailable):
                self._close(State.UNAVAILABLE)
                raise StorageUnavailable("Vault storage failed; no plaintext fallback was created.") from None
            except RecoveryRequired:
                self._close(State.RECOVERY_REQUIRED)
                raise

    def _encode_catalog(self, catalog):
        encoded = catalog.copy()
        # Personal catalog decryption does not expose credential names/relations.
        encoded["credential"] = c.b64(c.seal(c.canonical(catalog["credential"]), self._key(Domain.CREDENTIAL),
                                            self._context("credential-catalog")))
        data = c.canonical(encoded)
        if len(data) > c.MAX_CATALOG:
            raise VaultError("Vault catalog exceeds its safe size limit.")
        return c.seal(data, self._key(), self._context("catalog"))

    def _decode_catalog(self, raw, *, indexed=False):
        catalog = c.parse(c.unseal(raw, self._key(), self._context("catalog")))
        if indexed and isinstance(catalog, dict) and "indexed" in catalog:
            return self._pages.read(catalog)
        if not isinstance(catalog, dict) or set(catalog) != {
                "schema_version", "revision", "quota_bytes", "personal", "credential", "backups", "backup_policy"}:
            raise RecoveryRequired("Invalid vault catalog schema.")
        catalog["credential"] = c.parse(c.unseal(c.unb64(catalog["credential"]), self._key(Domain.CREDENTIAL),
                                                 self._context("credential-catalog")))
        self._validate_catalog(catalog)
        return catalog

    def _validate_catalog(self, catalog):
        if (type(catalog["schema_version"]) is not int or catalog["schema_version"] != 1
                or not _integer(catalog["revision"]) or not _integer(catalog["quota_bytes"], 4096)):
            raise RecoveryRequired("Invalid vault catalog limits.")
        try:
            policy = catalog["backup_policy"]
            if not isinstance(policy, dict) or set(policy) != {"max_count", "max_age_seconds"}:
                raise ValueError()
            BackupPolicy(**policy)
            for domain in Domain:
                records = catalog[domain.value]
                if not isinstance(records, dict) or len(records) > _MAX_CATALOG_RECORDS:
                    raise ValueError()
                ids = set()
                for path, entry in records.items():
                    _path(path)
                    if (not isinstance(entry, dict) or set(entry) != {"object_id", "size", "references", "retained", "expires_at"}
                            or not isinstance(entry["object_id"], str) or not _ID.fullmatch(entry["object_id"])
                            or entry["object_id"] in ids or not _integer(entry["size"]) or entry["size"] > c.MAX_OBJECT
                            or type(entry["retained"]) is not bool or not isinstance(entry["references"], list)
                            or len(entry["references"]) > 1024
                            or entry["expires_at"] is not None and not _integer(entry["expires_at"])):
                        raise ValueError()
                    ids.add(entry["object_id"])
                    for link in entry["references"]:
                        _path(link)
                        if link not in records:
                            raise ValueError()
            backups = catalog["backups"]
            if not isinstance(backups, list) or len(backups) > 101:
                raise ValueError()
            ids = set()
            for backup in backups:
                if (not isinstance(backup, dict) or set(backup) != {"id", "created_at"}
                        or not isinstance(backup["id"], str) or not _ID.fullmatch(backup["id"])
                        or backup["id"] in ids or not _integer(backup["created_at"])):
                    raise ValueError()
                ids.add(backup["id"])
        except (ValueError, TypeError, KeyError, VaultError):
            raise RecoveryRequired("Invalid authenticated vault catalog.") from None

    def _blob_context(self, object_id, domain):
        return self._context("object", object_id=object_id, domain=domain.value)

    def _verify_objects(self, root, catalog, *, check_cancelled=lambda: None, parallel=False):
        directory = root / "objects"
        with f.pinned_objects(directory) as open_snapshot:
            def verify(record):
                check_cancelled()
                domain, entry = record
                object_id = entry["object_id"]
                c.read_object(directory / (object_id + ".bin"), self._key(domain),
                              self._blob_context(object_id, domain), entry["size"], collect=False,
                              check_cancelled=check_cancelled, open_snapshot=open_snapshot)

            records = ((domain, entry) for domain in Domain for entry in catalog[domain.value].values())
            record_count = sum(len(catalog[domain.value]) for domain in Domain)
            if not parallel or record_count < _UNLOCK_PARALLEL_THRESHOLD:
                for record in records:
                    verify(record)
                return

            # First reads on Windows can spend most of their time opening files.
            # Keep more opens in flight only for vaults large enough to benefit.
            workers = _UNLOCK_WIDE_WORKERS if record_count >= _UNLOCK_WIDE_THRESHOLD else _UNLOCK_VERIFY_WORKERS
            # Keep a reader busy even when another takes longer on a large file.
            # Stop assigning work on failure and drain before releasing the pin or keys.
            pending = Lock()
            failed = Event()

            def verify_remaining():
                try:
                    while not failed.is_set():
                        with pending:
                            record = next(records, None)
                        if record is None:
                            return
                        verify(record)
                except BaseException:
                    failed.set()
                    raise

            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="orsi-vault-verify") as pool:
                readers = [pool.submit(verify_remaining) for _ in range(workers)]
                for reader in readers:
                    reader.result()

    def _usage(self):
        if self._usage_cache is None:
            lease = self.root / ".lease"
            self._usage_cache = sum(size for path, size in f.iter_files(self.root) if path != lease)
        return self._usage_cache

    def usage_bytes(self):
        with self._operation():
            return self._usage()

    @property
    def quota_bytes(self):
        self._require()
        return self._catalog["quota_bytes"]

    def _space(self, additional, *, quota=None, base_usage=None, disk_additional=None):
        quota = self._catalog["quota_bytes"] if quota is None else quota
        usage = self._usage() if base_usage is None else base_usage
        if usage + self.external_usage() + additional > quota:
            raise QuotaExceeded("Vault quota cannot accommodate this write and its encrypted staging.")
        if shutil.disk_usage(self.root).free < (additional if disk_additional is None else disk_additional) + _RESERVE:
            raise StorageUnavailable("Insufficient disk space for a safe encrypted write.")

    def _commit(self, catalog, *, changes=None, update=None, removed=frozenset(), verify_publication=False):
        catalog = catalog.copy()
        catalog["revision"] += 1
        if update is None:
            self._validate_catalog(catalog)
        data, refs, buckets, sizes, writes, obsolete = self._pages.prepare(catalog, self._catalog, changes, removed=removed)
        self._space(len(data) + sum(map(len, writes.values())), quota=catalog["quota_bytes"])
        directory = self._pages.directory
        f.ordinary(directory)
        directory.mkdir(exist_ok=True)
        for page_id, payload in writes.items():
            f.atomic_write(directory / (page_id + ".bin"), payload)
            self._usage_cache += len(payload)
        if not self._pages.indexed:
            # Keep the old catalog authoritative until every staged page is readable.
            root = c.parse(c.unseal(data, self._key(), self._context("catalog")))
            if CatalogPages(self).read(root) != catalog:
                raise RecoveryRequired("Encrypted catalog migration could not be verified.")
        self._replace_metadata("state.bin", data, verify_publication=verify_publication)
        self._pages.refs, self._pages.buckets, self._pages.sizes = refs, buckets, sizes
        self._pages.indexed = True
        if update is not None:
            domain, records = update
            current = self._catalog[domain]
            self._pages.update_parents(domain, current, records, removed)
            current.update(records)
            for key in removed:
                current.pop(key, None)
            catalog[domain] = current
        else:
            self._pages.rebuild_parents(catalog)
        self._catalog = catalog
        self._catalog_fingerprint = sha256(data).digest()
        for page_id in obsolete:
            path = directory / (page_id + ".bin")
            f.ordinary(path)
            try:
                size = path.stat().st_size
                path.unlink()
            except FileNotFoundError:
                self._usage_cache = None
            except OSError:
                self._maintenance_pending = True
            else:
                if self._usage_cache is not None:
                    self._usage_cache -= size

    def _replace_metadata(self, name, data, *, verify_publication=False):
        path = self.root / name
        f.ordinary(path)
        previous_size = path.stat().st_size
        try:
            f.atomic_write(path, data)
        except OSError:
            limit = _MAX_HEADER if name == "header.json" else c.MAX_CATALOG + 40
            if not verify_publication or f.read_bytes(path, limit) != data:
                raise
            # The staging file was flushed before publication. Finish any
            # outstanding directory sync before acknowledging the replacement.
            f.sync_directory(path.parent)
        self._usage_cache += len(data) - previous_size

    @staticmethod
    def _prune(records, *, remove=(), now=None):
        removed = set(remove)
        if now is not None:
            removed.update(path for path, entry in records.items()
                           if entry["expires_at"] is not None and entry["expires_at"] <= now)
        if removed:
            records = {
                path: {**entry, "references": [link for link in entry["references"] if link not in removed]}
                for path, entry in records.items() if path not in removed
            }
        alive, todo = set(), [path for path, entry in records.items() if entry["retained"]]
        while todo:
            path = todo.pop()
            if path in alive:
                continue
            if path not in records:
                raise VaultError("Record references must resolve within their selected store.")
            alive.add(path)
            todo.extend(records[path]["references"])
        return {path: entry for path, entry in records.items() if path in alive}

    def _update_ownership(self, domain, current, updates, delete):
        """Find records affected by changed ownership, including unreachable cycles."""
        requested = set(delete)
        explicit = requested & current.keys()
        incoming = self._pages.parents[domain]
        # Remove direct links to explicitly deleted records from surviving owners.
        for target in explicit:
            for owner in incoming.get(target, ()):
                if owner not in explicit and owner not in updates:
                    updates[owner] = current[owner].copy()
        if requested:
            for key, entry in updates.items():
                updates[key] = {**entry, "references": [link for link in entry["references"] if link not in requested]}

        added_parents, dropped_parents, affected = {}, {}, set()
        for key in updates.keys() | explicit:
            old = current.get(key, {})
            new = updates.get(key, {})
            before, after = set(old.get("references", ())), set(new.get("references", ()))
            for target in before - after:
                dropped_parents.setdefault(target, set()).add(key)
                affected.add(target)
            for target in after - before:
                added_parents.setdefault(target, set()).add(key)
            if new and not new["retained"] and (not old or old["retained"]):
                affected.add(key)

        records = ChainMap(updates, current)
        candidates, pending = set(), list(affected - explicit)
        while pending:
            key = pending.pop()
            if key not in candidates and key not in explicit:
                candidates.add(key)
                pending.extend(records[key]["references"])

        reachable, pending = set(), []
        for key in candidates:
            entry = records[key]
            if entry["retained"]:
                pending.append(key)
                continue
            parents = (incoming.get(key, set()) - dropped_parents.get(key, set())) | added_parents.get(key, set())
            if parents - candidates - explicit:
                pending.append(key)
        while pending:
            key = pending.pop()
            if key in candidates and key not in reachable:
                reachable.add(key)
                pending.extend(records[key]["references"])
        return explicit | (candidates - reachable)

    def write_batch(self, writes, *, delete=(), domain=Domain.PERSONAL, discard_managed_backups=False,
                    recover_receipt=False):
        with self._operation():
            if recover_receipt:
                writes = tuple(writes)
                if (domain is not Domain.PERSONAL or discard_managed_backups
                        or any(not isinstance(write, RecordWrite) or type(write.source) is not bytes for write in writes)):
                    raise VaultError("Receipt recovery requires an immutable personal-storage batch.")
                return self._write_recoverable_receipt(writes, tuple(delete))
            return self._write_batch(writes, delete=delete, domain=domain,
                                     discard_managed_backups=discard_managed_backups)

    def _write_recoverable_receipt(self, writes, delete):
        previous = self._catalog_fingerprint
        for attempt in range(2):
            try:
                return self._write_batch(writes, delete=delete, domain=Domain.PERSONAL,
                                         discard_managed_backups=False, verify_publication=True)
            except OSError as error:
                # Keep the profile lease and encryption keys until publication
                # is resolved. Any escaped error still closes the vault.
                raw = f.read_bytes(self.root / "state.bin", c.MAX_CATALOG + 40)
                observed = sha256(raw).digest()
                if observed != previous:
                    if observed == self._catalog_fingerprint:
                        # Publication completed. Only later maintenance failed.
                        return
                    raise RecoveryRequired("The receipt catalog publication could not be confirmed.") from None
                if attempt or not retryable_state_write(error):
                    raise

    def _write_batch(self, writes, *, delete, domain, discard_managed_backups, verify_publication=False):
        if self._needs_cleanup:
            self._cleanup()
        if not isinstance(domain, Domain):
            raise VaultError("Select an explicit vault data domain.")
        writes, delete = tuple(writes), tuple(_path(path) for path in delete)
        names = set()
        for write in writes:
            if not isinstance(write, RecordWrite) or write.path in names or write.path in delete:
                raise VaultError("Invalid or duplicate batch record.")
            _path(write.path)
            names.add(write.path)
            if (type(write.retained) is not bool or not isinstance(write.references, tuple)
                    or len(write.references) > 1024
                    or write.expires_at is not None and not _integer(write.expires_at)):
                raise VaultError("Invalid record ownership or expiration.")
            for link in write.references:
                _path(link)
        catalog = self._catalog.copy()
        if discard_managed_backups:
            catalog["backups"] = []
        old_records = catalog[domain.value]
        updates = {write.path: {"object_id": uuid4().hex, "size": 0,
                    "references": list(write.references), "retained": write.retained,
                    "expires_at": write.expires_at} for write in writes}
        for entry in updates.values():
            if any(link not in updates and link not in old_records and link not in delete
                   for link in entry["references"]):
                raise VaultError("Batch contains an unresolved record reference.")
        fast = self._pages.indexed
        if fast:
            removed = self._update_ownership(domain.value, old_records, updates, delete)
            if names & removed:
                raise VaultError("Every new asset must have a retained owner in this batch.")
            if len(old_records) - len(removed) + sum(key not in old_records for key in updates) > _MAX_CATALOG_RECORDS:
                raise CatalogRecordLimit("The encrypted profile catalog has reached its record limit.")
            for key in removed:
                updates.pop(key, None)
            catalog[domain.value] = ChainMap(updates, old_records)
        else:
            records = {**old_records, **updates}
            catalog[domain.value] = self._prune(records, remove=delete)
            if any(write.path not in catalog[domain.value] for write in writes):
                raise VaultError("Every new asset must have a retained owner in this batch.")
            removed = old_records.keys() - catalog[domain.value].keys()
        obsolete = tuple(old_records[path]["object_id"] for path in (removed | names) & old_records.keys())
        objects = self.root / "objects"
        f.ordinary(objects)
        # Reserve a conservative catalog bound while streaming source bytes.
        changed = names | removed
        if fast:
            changed.update(updates)
        elif delete:
            changed.update(key for key, entry in catalog[domain.value].items()
                           if entry != old_records.get(key))
        changes = {domain.value: changed}
        root_data, _, _, _, page_writes, _ = self._pages.prepare(catalog, self._catalog, changes, removed=removed)
        metadata_reserve = len(root_data) + sum(map(len, page_writes.values())) + 32 * len(writes)
        # Serialized state is already immutable bytes. Reserve the complete
        # staged batch before writing instead of rescanning the workspace
        # for every secretstream header/chunk/footer. Unknown streams keep
        # incremental checks; _commit performs a fresh publication check.
        byte_reservations = (tuple(c.object_storage_size(len(write.source)) for write in writes)
                             if writes and all(type(write.source) is bytes for write in writes) else None)
        if byte_reservations is not None:
            self._space(sum(byte_reservations) + metadata_reserve)
        created, committed = [], False
        try:
            for position, write in enumerate(writes):
                entry = updates[write.path]
                pending = objects / (entry["object_id"] + ".pending")
                final = pending.with_suffix(".bin")
                created.extend((pending, final))
                base, reserved = self._usage(), 0
                def reserve(size):
                    nonlocal reserved
                    reserved += size
                    if byte_reservations is None:
                        self._space(reserved + metadata_reserve, base_usage=base,
                                    disk_additional=size + metadata_reserve)
                    elif reserved > byte_reservations[position]:
                        raise VaultError("Encrypted record exceeded its reserved storage size.")
                entry["size"] = c.write_object(pending, write.source, self._key(domain),
                                              self._blob_context(entry["object_id"], domain), reserve)
                if byte_reservations is not None and reserved != byte_reservations[position]:
                    raise VaultError("Encrypted record did not match its reserved storage size.")
                # Pruning may have copied entries when removing references.
                catalog[domain.value][write.path]["size"] = entry["size"]
                f.replace_state_file(pending, final)
                f.sync_directory(final.parent)
                self._usage_cache += reserved
            update = (domain.value, updates) if fast else None
            self._commit(catalog, changes=changes, update=update, removed=removed,
                         verify_publication=verify_publication)
            committed = True
        finally:
            if not committed:
                self._usage_cache = None
                self._needs_cleanup = True
                for path in created:
                    # A replacement can succeed before its durability check
                    # raises. Keep final blobs until reopened catalog decides
                    # ownership; deleting them here could corrupt a commit.
                    if path.suffix != ".pending":
                        continue
                    try:
                        path.unlink(missing_ok=True)
                    except OSError:
                        pass
        retry = tuple(islice(self._obsolete, 8))
        for object_id in (*retry, *obsolete):
            self._reclaim_object(objects, object_id)

    def _reclaim_object(self, objects, object_id):
        self._obsolete.pop(object_id, None)
        path = objects / (object_id + ".bin")
        f.ordinary(path)
        try:
            size = path.stat().st_size
            path.unlink()
        except FileNotFoundError:
            self._usage_cache = None
        except OSError:
            self._obsolete[object_id] = None
        else:
            if self._usage_cache is not None:
                self._usage_cache -= size

    def put(self, path, source, *, references=(), retained=True, expires_at=None, domain=Domain.PERSONAL):
        self.write_batch((RecordWrite(path, source, references, retained, expires_at),), domain=domain)

    def copy_record(self, source, destination, *, expected_version, rewrite):
        """Snapshot one committed personal record with its authenticated ownership.

        The source remains retained until its caller commits a replacement. A
        failed copy cannot transfer or drop any of its attachment references.
        """
        with self._operation():
            source, destination = _path(source), _path(destination)
            if source == destination:
                raise VaultError("A record copy requires a separate destination.")
            entry = self._visible_record(source, Domain.PERSONAL)
            if entry is None or entry["object_id"] != expected_version:
                raise OriginalChanged("Committed snapshot source changed.")
            data = rewrite(self.read(source))  # read authenticates the complete object first.
            self.write_batch((RecordWrite(destination, data, tuple(entry["references"])),))

    def put_temporary(self, path, source, *, references=(), lifetime_seconds=86400, domain=Domain.PERSONAL):
        """Default lifetime for deliberately persisted caches/drafts/recovery copies.

        Unknown tool outcomes must instead use retained records until acknowledged.
        """
        if not _integer(lifetime_seconds, 1) or lifetime_seconds > 30 * 86400:
            raise VaultError("Temporary record lifetime must be between one second and thirty days.")
        self.put(path, source, references=references, expires_at=int(time.time()) + lifetime_seconds, domain=domain)

    def _visible_record(self, path, domain):
        if not isinstance(domain, Domain):
            raise VaultError("Select an explicit vault data domain.")
        key = _path(path)
        records = self._catalog[domain.value]
        entry = records.get(key)
        if entry is None:
            return None
        now = int(time.time())
        expires = entry["expires_at"]
        if expires is not None and expires <= now:
            return None
        if entry["retained"]:
            return entry
        # Follow only this record's owners. An expired record cannot pass
        # reachability along to its children.
        if not self._pages.indexed:
            return self._prune(records, now=now).get(key)
        owners = self._pages.parents[domain.value]
        visited, pending = {key}, list(owners.get(key, ()))
        while pending:
            owner = pending.pop()
            if owner in visited:
                continue
            visited.add(owner)
            parent = records[owner]
            expires = parent["expires_at"]
            if expires is None or expires > now:
                if parent["retained"]:
                    return entry
                pending.extend(owners.get(owner, ()))
        return None

    def record_exists(self, path, *, domain=Domain.PERSONAL):
        with self._operation():
            return self._visible_record(path, domain) is not None

    def read(self, path, *, domain=Domain.PERSONAL):
        with self._operation():
            entry = self._visible_record(path, domain)
            if entry is None:
                raise VaultError("Vault record is unavailable or expired.")
            return c.read_object(self.root / "objects" / (entry["object_id"] + ".bin"), self._key(domain),
                                 self._blob_context(entry["object_id"], domain), entry["size"])

    def list_paths(self, *, domain=Domain.PERSONAL):
        with self._operation():
            if not isinstance(domain, Domain):
                raise VaultError("Select an explicit vault data domain.")
            return tuple(sorted(self._prune(self._catalog[domain.value], now=int(time.time()))))

    def available_personal_record_slots(self):
        with self._operation():
            return _MAX_CATALOG_RECORDS - len(self._catalog[Domain.PERSONAL.value])

    def personal_roots_with_references(self, directory):
        prefix = _path(directory) + "/"
        with self._operation():
            return tuple((path, tuple(entry["references"])) for path, entry in self._catalog[Domain.PERSONAL.value].items()
                         if path.startswith(prefix) and entry["retained"] and entry["references"])

    def record_references(self, path, *, domain=Domain.PERSONAL):
        with self._operation():
            entry = self._visible_record(path, domain)
            if entry is None:
                raise FileNotFoundError("Vault record is unavailable.")
            return tuple(entry["references"])

    def retention(self, path, *, domain=Domain.PERSONAL):
        """Return ownership/expiry policy without exposing internal catalog data."""
        with self._operation():
            entry = self._visible_record(path, domain)
            if entry is None:
                raise VaultError("Vault record is unavailable or expired.")
            return entry["retained"], entry["expires_at"]

    def size_bytes(self, path, *, domain=Domain.PERSONAL):
        """Inspect authenticated size before admitting a consumer's memory read."""
        with self._operation():
            entry = self._visible_record(path, domain)
            if entry is None:
                raise VaultError("Vault record is unavailable or expired.")
            return entry["size"]

    def record_version(self, path, *, domain=Domain.PERSONAL):
        """Opaque authenticated revision for cache freshness, without reading a blob."""
        with self._operation():
            entry = self._visible_record(path, domain)
            if entry is None:
                raise VaultError("Vault record is unavailable or expired.")
            return entry["object_id"]

    def delete(self, paths, *, domain=Domain.PERSONAL, discard_managed_backups=False):
        self.write_batch((), delete=paths, domain=domain, discard_managed_backups=discard_managed_backups)
        if discard_managed_backups:
            return self.cleanup()
        return not self.cleanup_pending

    def expire(self, *, now=None):
        with self._operation():
            now = int(time.time()) if now is None else now
            if not _integer(now):
                raise VaultError("Invalid retention clock.")
            catalog = deepcopy(self._catalog)
            for domain in Domain:
                catalog[domain.value] = self._prune(catalog[domain.value], now=now)
            if catalog != self._catalog:
                self._commit(catalog)
            self._cleanup()

    def set_quota(self, quota_bytes):
        with self._operation():
            if not _integer(quota_bytes, 4096) or quota_bytes < self._usage() + self.external_usage():
                raise QuotaExceeded("Quota must cover current encrypted usage.")
            catalog = deepcopy(self._catalog)
            catalog["quota_bytes"] = quota_bytes
            self._commit(catalog)

    def _write_header(self, header, *, verify_publication=False):
        self._authenticate_header(header)
        data = c.canonical(header)
        self._space(len(data))
        self._replace_metadata("header.json", data, verify_publication=verify_publication)
        self._header = header

    def _password_kdf_cost(self):
        spec = self._header["password"]["kdf"]
        return KdfCost(spec["operations"], spec["memory_bytes"])

    def _password_kdf_upgrade_cost(self):
        current, default = self._password_kdf_cost(), KdfCost()
        target = KdfCost(max(current.operations, default.operations), max(current.memory_bytes, default.memory_bytes))
        return target if target != current else None

    @property
    def password_kdf_upgrade_available(self):
        with self._operation():
            return self._password_kdf_upgrade_cost() is not None

    def upgrade_password_kdf(self, *, current_password):
        """Rewrap the same data keys with the current password and stronger stored costs."""
        with self._operation():
            self._reauthenticate_password(current_password)
            cost = self._password_kdf_upgrade_cost()
            if cost is None:
                return False
            header = deepcopy(self._header)
            header["password"] = self._password_wrapper(current_password, cost)
            self._write_header(header, verify_publication=True)
            return True

    def change_password(self, new_password, *, current_password=None, recovery_key=None, cost=None):
        """Install a user-supplied password while retaining any recovery credential."""
        c.password(new_password)
        with self._operation():
            self._reauthenticate(current_password, recovery_key=recovery_key)
            cost = self._password_kdf_cost() if cost is None else cost
            if not isinstance(cost, KdfCost):
                raise VaultError("Invalid password derivation policy.")
            header = deepcopy(self._header)
            header["password"] = self._password_wrapper(new_password, cost)
            self._write_header(header)

    def generate_recovery_key(self, *, current_password=None):
        """Replace recovery only after verifying the password that will remain usable."""
        with self._operation():
            self._reauthenticate_password(current_password)
            key, header = random(32), deepcopy(self._header)
            header["recovery"] = {"wrapped_keys": c.b64(c.seal(bytes(self._keys), key, self._wrapper_context("recovery")))}
            self._write_header(header)
            return key

    def disable_recovery(self, *, current_password=None):
        with self._operation():
            self._reauthenticate_password(current_password)
            header = deepcopy(self._header)
            header["recovery"] = None
            self._write_header(header)

    def _reauthenticate_password(self, password):
        if not password:
            raise InvalidCredentials("Enter your current profile password.")
        self._reauthenticate(password)

    def _reauthenticate(self, password, *, recovery_key=None):
        with self._operation():
            keys = self._unwrap_keys(password=password, recovery_key=recovery_key)
            if not hmac.compare_digest(keys, self._keys):
                raise InvalidCredentials("Could not verify the current profile credentials.")

    def _owns_staged_directory(self, identity):
        info = self.root.lstat()
        return info.st_ino != 0 and (info.st_dev, info.st_ino) == identity and self.root.resolve() == self.root

    def _discard_failed_stage(self, identity):
        discard = False
        try:
            if self._lease is not None and self._owns_staged_directory(identity):
                header = self.root / "header.json"
                f.ordinary(header)
                # Withdraw the header while exclusive so competing opens cannot
                # admit the vault once Windows releases the directory handles.
                header.unlink(missing_ok=True)
                discard = True
        except (OSError, VaultError):
            pass
        finally:
            self.lock()
        if discard:
            try:
                if self._owns_staged_directory(identity):
                    f.remove_owned_snapshot(self.root, self.root.parent)
            except (OSError, VaultError):
                # Preserve files when ownership or safe removal cannot be verified.
                pass

    @contextmanager
    def _stage_key_rotation(self, destination, password):
        """Create and reopen a new generation while holding the source lease."""
        with self._mutex:
            self._require()
            staged = self._build_rekeyed_copy(destination, self._catalog, password, self._password_kdf_cost())
            try:
                yield staged
            finally:
                staged.lock()

    def _build_rekeyed_copy(self, destination, catalog, password, cost):
        """Stream authenticated records into a fresh vault and return it verified and leased."""
        staged = Vault(destination)
        if staged.root.is_relative_to(self.root) or self.root.is_relative_to(staged.root):
            raise VaultError("Choose a new independent vault directory.")
        f.ordinary(staged.root)
        source_objects = self.root / "objects"
        target_objects = staged.root / "objects"
        catalog = deepcopy(catalog)
        # Existing backup snapshots remain under their original directories.
        catalog["backups"] = []
        owned_directory = None
        try:
            staged._initialize_header(self._header["profile_id"], password, cost)
            header = c.canonical(staged._header)
            state = staged._encode_catalog(catalog)
            records = [(domain, entry) for domain in Domain for entry in catalog[domain.value].values()]
            with f.pinned_objects(source_objects) as open_snapshot:
                required = len(header) + len(state)
                for _, entry in records:
                    source = source_objects / (entry["object_id"] + ".bin")
                    f.ordinary(source)
                    required += source.stat().st_size
                if shutil.disk_usage(staged.root.parent).free < required + _RESERVE:
                    raise StorageUnavailable("Insufficient disk space for a complete vault copy.")
                staged.root.mkdir()
                info = staged.root.lstat()
                owned_directory = info.st_dev, info.st_ino
                target_objects.mkdir()
                (staged.root / "backups").mkdir()
                staged._lease = f.Lease(staged.root)
                for domain, entry in records:
                    object_id = entry["object_id"]
                    name = object_id + ".bin"
                    c.rekey_object(source_objects / name, target_objects / name, self._key(domain),
                                   staged._key(domain), self._blob_context(object_id, domain),
                                   entry["size"], open_snapshot=open_snapshot)
            f.sync_directory(target_objects)
            f.atomic_write(staged.root / "state.bin", state)
            f.atomic_write(staged.root / "header.json", header)
            f.sync_directory(staged.root.parent)
            staged._open_leased(password=password)
            if staged._catalog != catalog:
                raise RecoveryRequired("The new vault's record inventory could not be verified.")
            return staged
        except BaseException:
            staged._discard_failed_stage(owned_directory)
            raise

    def _cleanup(self, *, check_cancelled=lambda: None):
        self._usage_cache = None
        self._obsolete.clear()
        self._maintenance_pending = False
        live = {entry["object_id"] for domain in Domain for entry in self._catalog[domain.value].values()}
        objects = self.root / "objects"
        with f.pinned_objects(objects) as open_snapshot:
            for path in f.object_entries(objects, pinned=open_snapshot is not None):
                check_cancelled()
                if path.suffix not in {".bin", ".pending"} or not _ID.fullmatch(path.stem):
                    raise RecoveryRequired("Unexpected object storage entry was preserved.")
                if path.suffix == ".pending" or path.stem not in live:
                    try:
                        f.ordinary(path)
                        if not path.is_file():
                            raise RecoveryRequired("Unexpected object storage entry was preserved.")
                        path.unlink()
                    except OSError:
                        self._maintenance_pending = True
        directory = self._pages.directory
        f.ordinary(directory)
        if directory.exists():
            live_pages = self._pages.live_pages()
            for path in directory.iterdir():
                check_cancelled()
                f.ordinary(path)
                if not path.is_file() or not (_PENDING.fullmatch(path.name)
                        or path.suffix == ".bin" and _ID.fullmatch(path.stem)):
                    raise RecoveryRequired("Unexpected catalog storage entry was preserved.")
                if path.stem not in live_pages:
                    try:
                        path.unlink()
                    except OSError:
                        self._maintenance_pending = True
        for path in self.root.iterdir():
            check_cancelled()
            if _PENDING.fullmatch(path.name) and path.is_file():
                f.ordinary(path)
                try:
                    path.unlink()
                except OSError:
                    self._maintenance_pending = True
            elif path.name not in {"header.json", "state.bin", ".lease", "objects", "backups", "catalog"}:
                raise RecoveryRequired("Unexpected vault root entry was preserved.")
        keep = {entry["id"] for entry in self._catalog["backups"]}
        for path in (self.root / "backups").iterdir():
            check_cancelled()
            f.ordinary(path)
            if not (_ID.fullmatch(path.name) or _PENDING.fullmatch(path.name)) or not path.is_dir():
                raise RecoveryRequired("Unexpected backup storage entry was preserved.")
            if path.name not in keep:
                try:
                    f.remove_owned_snapshot(path, self.root / "backups")
                except OSError:
                    self._maintenance_pending = True

        self._needs_cleanup = False

    def cleanup(self):
        with self._operation():
            self._cleanup()
            return not self.cleanup_pending

    def _snapshot(self, destination):
        """Create/verify an exclusive ciphertext copy without copying backups recursively."""
        destination = Path(os.path.abspath(destination))
        f.ordinary(destination)
        if destination.exists():
            raise VaultError("Backup destination must be a new directory.")
        catalog = deepcopy(self._catalog)
        catalog["backups"] = []
        encoded = self._encode_catalog(catalog)
        total = len(c.canonical(self._header)) + len(encoded)
        total += sum((self.root / "objects" / (entry["object_id"] + ".bin")).stat().st_size
                     for domain in Domain for entry in catalog[domain.value].values())
        parent = destination.parent
        if not parent.is_dir():
            raise VaultError("Backup parent location must already exist.")
        if shutil.disk_usage(parent).free < total + _RESERVE:
            raise StorageUnavailable("Backup storage has insufficient safe write space.")
        destination.mkdir()
        (destination / "objects").mkdir()
        (destination / "backups").mkdir()
        for domain in Domain:
            for entry in catalog[domain.value].values():
                name = entry["object_id"] + ".bin"
                with f.snapshot(self.root / "objects" / name, c.MAX_OBJECT + 2 * c.CHUNK) as source:
                    with (destination / "objects" / name).open("xb") as output:
                        shutil.copyfileobj(source, output, length=c.CHUNK)
                        output.flush()
                        f.os.fsync(output.fileno())
        f.atomic_write(destination / "state.bin", encoded)
        f.atomic_write(destination / "header.json", c.canonical(self._header))
        if not hmac.compare_digest(f.read_bytes(destination / "header.json", _MAX_HEADER), c.canonical(self._header)):
            raise RecoveryRequired("Copied backup header verification failed.")
        verified = self._decode_catalog(f.read_bytes(destination / "state.bin", c.MAX_CATALOG + 40))
        self._verify_objects(destination, verified)
        f.sync_directory(destination)

    def backup(self, destination=None, *, now=None):
        with self._operation():
            now = int(time.time()) if now is None else now
            if not _integer(now):
                raise VaultError("Invalid backup retention clock.")
            if destination is not None:
                destination = Path(os.path.abspath(destination))
                if destination.is_relative_to(self.root) or self.root.is_relative_to(destination):
                    raise VaultError("Independent backup must use a separate location.")
                self._snapshot(destination)
                return destination
            if self._catalog["backup_policy"]["max_count"] == 0:
                raise VaultError("Managed backups are disabled by their retention policy.")
            backup_id = uuid4().hex
            folder = self.root / "backups"
            pending, final = folder / (".pending-" + backup_id), folder / backup_id
            # Conservative snapshot/copy and catalog allowance; includes old backups.
            live_size = sum((self.root / "objects" / (entry["object_id"] + ".bin")).stat().st_size
                            for domain in Domain for entry in self._catalog[domain.value].values())
            self._space(live_size + 2 * len(self._encode_catalog(self._catalog)) + _MAX_HEADER)
            self._usage_cache = None
            self._needs_cleanup = True
            self._snapshot(pending)
            f.replace_state_file(pending, final)
            f.sync_directory(folder)
            catalog = deepcopy(self._catalog)
            catalog["backups"].append({"id": backup_id, "created_at": now})
            catalog["backups"] = self._retained_backups(catalog, now)
            self._commit(catalog)
            self._cleanup()
            return final

    def export_copy(self, destination, *, copy_file, check_cancelled=lambda: None):
        """Copy a complete encrypted profile, including its managed backups.

        The caller owns the new staging directory and cancellable verified I/O.
        Destination failures must not revoke or change the source profile.
        """
        destination = Path(destination).absolute()
        with self._mutex, ExitStack() as leases:
            self._require()
            if destination.is_relative_to(self.root) or self.root.is_relative_to(destination):
                raise VaultError("A profile export must use an independent location.")
            check_cancelled()
            f.ordinary(destination)
            destination.mkdir()
            (destination / "objects").mkdir()
            (destination / "backups").mkdir()
            paths = [self.root / "header.json"]
            if self._pages.indexed:
                # Route the compatibility snapshot through the export copier so it
                # is covered by deployment checksums and cancellation.
                staged = destination / (".pending-" + uuid4().hex)
                try:
                    f.atomic_write(staged, self._encode_catalog(self._catalog))
                    copy_file(staged, destination / "state.bin")
                finally:
                    staged.unlink(missing_ok=True)
            else:
                paths.append(self.root / "state.bin")
            paths.extend(self.root / "objects" / (entry["object_id"] + ".bin")
                         for domain in Domain for entry in self._catalog[domain.value].values())
            for backup in self._catalog["backups"]:
                root = self.root / "backups" / backup["id"]
                check_cancelled()
                lease = f.Lease(root)
                leases.callback(lease.close)
                header = c.parse(f.read_bytes(root / "header.json", _MAX_HEADER))
                if not isinstance(header, dict) or header.get("profile_id") != self._header["profile_id"]:
                    raise RecoveryRequired("A managed backup has a different profile identity.")
                for path, _ in f.iter_files(root):
                    relative = path.relative_to(root)
                    if relative.as_posix() == ".lease":
                        continue
                    if not (relative.as_posix() in {"header.json", "state.bin"}
                            or len(relative.parts) == 2 and relative.parts[0] == "objects"
                            and relative.suffix == ".bin" and _ID.fullmatch(relative.stem)):
                        raise RecoveryRequired("Unexpected managed backup files were preserved.")
                    paths.append(path)
                (destination / "backups" / backup["id"] / "objects").mkdir(parents=True)
                (destination / "backups" / backup["id"] / "backups").mkdir()
                if not (root / "state.bin").is_file():
                    raise RecoveryRequired("A managed backup is incomplete.")
            for path in dict.fromkeys(paths):
                check_cancelled()
                target = destination / path.relative_to(self.root)
                target.parent.mkdir(parents=True, exist_ok=True)
                copy_file(path, target)
            check_cancelled()
            if f.read_bytes(destination / "header.json", _MAX_HEADER) != c.canonical(self._header):
                raise RecoveryRequired("Exported profile header verification failed.")
            catalog = self._decode_catalog(f.read_bytes(destination / "state.bin", c.MAX_CATALOG + 40))
            if catalog != self._catalog:
                raise RecoveryRequired("Exported profile catalog verification failed.")
            self._verify_objects(destination, catalog, check_cancelled=check_cancelled)

    @staticmethod
    def _retained_backups(catalog, now):
        policy = catalog["backup_policy"]
        backups = [entry for entry in catalog["backups"] if policy["max_age_seconds"] == 0
                   or entry["created_at"] > now - policy["max_age_seconds"]]
        # Append order breaks equal-second ties in favor of the newly verified copy.
        return sorted(reversed(backups), key=lambda entry: entry["created_at"], reverse=True)[:policy["max_count"]]

    def set_backup_policy(self, policy: BackupPolicy, *, now=None):
        if not isinstance(policy, BackupPolicy):
            raise VaultError("Use an explicit managed backup retention policy.")
        with self._operation():
            now = int(time.time()) if now is None else now
            if not _integer(now):
                raise VaultError("Invalid backup retention clock.")
            catalog = deepcopy(self._catalog)
            catalog["backup_policy"] = {"max_count": policy.max_count, "max_age_seconds": policy.max_age_seconds}
            catalog["backups"] = self._retained_backups(catalog, now)
            self._commit(catalog)
            self._cleanup()

    def prune_backups(self, *, now=None):
        self._require()
        self.set_backup_policy(BackupPolicy(**self._catalog["backup_policy"]), now=now)

    def maintain_on_open(self):
        """Apply retention after unlock has already checked and cleaned the vault."""
        with self._operation():
            now = int(time.time())
            catalog = self._catalog.copy()
            for domain in Domain:
                catalog[domain.value] = self._prune(catalog[domain.value], now=now)
            backups = self._retained_backups(catalog, now)
            if len(backups) < len(catalog["backups"]):
                catalog["backups"] = backups
            changed = catalog != self._catalog
            if changed:
                self._commit(catalog)
            if changed or self.cleanup_pending:
                self._cleanup()

    @classmethod
    def restore(cls, source, destination, *, new_password, password=None, recovery_key=None):
        """Read an encrypted backup without modifying it and verify an independent restoration."""
        if (password is None) == (recovery_key is None):
            raise VaultError("Select exactly one restore unlock method.")
        c.password(new_password)
        original = cls(source)
        destination = Path(os.path.abspath(destination))
        if destination.is_relative_to(original.root) or original.root.is_relative_to(destination):
            raise VaultError("Restore to a new independent directory outside the backup.")
        f.ordinary(destination)
        if destination.exists():
            raise FileExistsError(destination)
        f.ordinary(original.root)
        source_identity = original.root.stat()
        # Windows path aliases can bypass a lexical ancestry check.
        for parent in destination.parents:
            try:
                parent_identity = parent.stat()
            except FileNotFoundError:
                continue
            if os.path.samestat(parent_identity, source_identity):
                raise VaultError("Restore to a new independent directory outside the backup.")
        try:
            # Normal unlock takes a writable lease and cleans up the opened vault.
            # Here the authenticated catalog selects the immutable objects to read.
            original._read_authenticated_header(password=password, recovery_key=recovery_key)
            if new_password == password:
                raise VaultError("Choose a different password for the restored profile.")
            if recovery_key is not None:
                # The candidate must also differ from the password on a recovery-only backup.
                try:
                    original._unwrap_keys(password=new_password, recovery_key=None)
                except InvalidCredentials:
                    pass
                else:
                    raise VaultError("Choose a different password for the restored profile.")
            state = f.read_bytes(original.root / "state.bin", c.MAX_CATALOG + 40)
            catalog = original._decode_catalog(state, indexed=True)
            destination.parent.mkdir(parents=True, exist_ok=True)
            return original._build_rekeyed_copy(destination, catalog, new_password, KdfCost())
        finally:
            original.lock()
