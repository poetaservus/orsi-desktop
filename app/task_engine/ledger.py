"""Bounded SQLite transactions in memory, atomically snapshotted into the vault.

There is deliberately no plaintext filesystem-database constructor. The profile
adapter stores authenticated encrypted bytes using the existing vault, without
exporting a profile key or creating SQLite journal/WAL/temp files on disk.
"""
from __future__ import annotations

from contextlib import nullcontext
from threading import RLock
from weakref import WeakKeyDictionary
import sqlite3

from app.task_engine.contracts import SCHEMA, Snapshot
from app.task_engine.completion import evaluate

MAX_DATABASE_BYTES = 16 * 1024 * 1024
MAX_TASK_BYTES = 2 * 1024 * 1024
MAX_TASKS = 32
MAX_EVENTS = 1024
_WRITERS = WeakKeyDictionary()
_WRITER_LOCK = RLock()


class LedgerConflict(RuntimeError):
    """A competing handle, stale version or existing identity prevents a change."""


class LedgerUnavailable(RuntimeError):
    """Storage cannot safely acknowledge a durable state change."""


class SQLiteLedger:
    def __init__(self, *, _data=None, _save=None, _access=nullcontext):
        self._lock = RLock()
        self._access, self._persist = _access, _save
        self._release = self._unregister = lambda: None
        self._owners = set()
        self._connection = sqlite3.connect(":memory:", isolation_level=None, check_same_thread=False)
        try:
            if _data is not None:
                if len(_data) > MAX_DATABASE_BYTES:
                    raise LedgerUnavailable("Task ledger exceeds its snapshot bound.")
                self._connection.deserialize(_data)
            self._connection.execute("PRAGMA temp_store=MEMORY")
            self._connection.execute("PRAGMA trusted_schema=OFF")
            page_size = self._connection.execute("PRAGMA page_size").fetchone()[0]
            self._connection.execute(f"PRAGMA max_page_count={MAX_DATABASE_BYTES // page_size}")
            if _data is None:
                self._connection.executescript("""
                    CREATE TABLE metadata (engine_schema TEXT NOT NULL);
                    CREATE TABLE tasks (task_id TEXT PRIMARY KEY, version INTEGER NOT NULL, payload BLOB NOT NULL);
                    CREATE TABLE events (task_id TEXT NOT NULL, version INTEGER NOT NULL,
                        kind TEXT NOT NULL, state TEXT NOT NULL, reason TEXT NOT NULL,
                        PRIMARY KEY (task_id, version));
                """)
                self._connection.execute("INSERT INTO metadata VALUES (?)", (SCHEMA,))
            if (self._connection.execute("SELECT * FROM metadata").fetchall() != [(SCHEMA,)]
                    or self._connection.execute("PRAGMA quick_check").fetchone() != ("ok",)
                    or self._connection.execute("SELECT count(*) FROM tasks").fetchone()[0] > MAX_TASKS):
                raise LedgerUnavailable("Task ledger schema or integrity is invalid.")
        except Exception:
            self.close()
            raise LedgerUnavailable("Task ledger could not be opened safely.") from None

    @classmethod
    def memory(cls):
        """Ephemeral deterministic tests; never silently selected for live work."""
        return cls()

    @classmethod
    def selected_store(cls, store):
        """Snapshot through the same user-selected storage policy as chat history.

        A vault PersonalPath stays encrypted. An explicitly unencrypted/portable
        profile retains its existing policy. No on-disk SQLite/WAL is created.
        """
        from base64 import b64decode, b64encode
        from app.state.storage import JsonStore
        if not isinstance(store, JsonStore):
            raise TypeError("Task persistence requires the selected profile store.")
        from app.vault.session import PersonalPath
        if isinstance(store.path, PersonalPath) and store.path.session.encrypted:
            return cls.profile(store.path.session, key=store.path.key)
        value = store.load(None)
        try:
            if value is not None and (set(value) != {"engine_schema", "snapshot"} or value["engine_schema"] != SCHEMA
                    or len(value["snapshot"]) > 4 * ((MAX_DATABASE_BYTES + 2) // 3)):
                raise ValueError
            data = None if value is None else b64decode(value["snapshot"], validate=True)
        except Exception:
            raise LedgerUnavailable("Task checkpoint is invalid.") from None
        return cls(_data=data, _save=lambda raw: store.save({"engine_schema": SCHEMA, "snapshot": b64encode(raw).decode("ascii")}))

    @classmethod
    def profile(cls, session, key="state/task_engine_v1.sqlite"):
        from app.vault.session import ProfileSession
        if not isinstance(session, ProfileSession):
            raise TypeError("A real unlocked profile session is required.")
        with session.operation() as vault:
            if not session.encrypted:
                raise LedgerUnavailable("Encrypted task persistence requires an encrypted profile.")
            path = session.path(key)
            key = path.key
            with _WRITER_LOCK:
                keys = _WRITERS.setdefault(vault, set())
                if key in keys:
                    raise LedgerConflict("This profile task ledger already has an owner.")
                keys.add(key)

            def release():
                with _WRITER_LOCK:
                    _WRITERS.get(vault, set()).discard(key)

            try:
                try:
                    data = path.read_bytes(limit=MAX_DATABASE_BYTES)
                except FileNotFoundError:
                    data = None
                ledger = cls(_data=data, _save=path.write_bytes, _access=session.operation)
                ledger._release = release
                ledger._unregister = session.register(clear=ledger.close)
                return ledger
            except Exception:
                release()
                raise

    def close(self):
        with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None
            self._owners.clear()
            self._release()
            self._unregister()

    def _check(self):
        if self._connection is None:
            raise LedgerUnavailable("The task ledger is closed or requires reopening.")

    def claim(self, task_id):
        with self._access(), self._lock:
            self._check()
            if task_id in self._owners:
                raise LedgerConflict("This task already has a controller.")
            self._owners.add(task_id)

    def release(self, task_id):
        with self._lock:
            self._owners.discard(task_id)

    def get(self, task_id):
        with self._access(), self._lock:
            self._check()
            row = self._connection.execute("SELECT version, payload FROM tasks WHERE task_id=?", (task_id,)).fetchone()
            if row is None:
                raise KeyError("Task is unavailable.")
            try:
                snapshot = Snapshot.model_validate_json(row[1])
                versions = self._connection.execute(
                    "SELECT count(*), min(version), max(version) FROM events WHERE task_id=?", (task_id,)).fetchone()
                if (snapshot.spec.task_id != task_id or snapshot.version != row[0]
                        or versions != (snapshot.version + 1, 0, snapshot.version)
                        or snapshot.state == "complete" and not evaluate(snapshot).ready):
                    raise ValueError()
                return snapshot
            except Exception:
                raise LedgerUnavailable("Task ledger projection is invalid.") from None

    def events(self, task_id):
        with self._access(), self._lock:
            self._check()
            return tuple(self._connection.execute(
                "SELECT version, kind, state, reason FROM events WHERE task_id=? ORDER BY version", (task_id,)))

    def write(self, snapshot, *, expected_version, kind):
        # Validation is repeated after model_copy updates; that API skips validation.
        payload = snapshot.model_dump_json().encode("utf-8")
        validated = Snapshot.model_validate_json(payload)
        if validated.state == "complete" and not evaluate(validated).ready:
            raise LedgerConflict("A completed task must have current complete evidence.")
        if len(payload) > MAX_TASK_BYTES or snapshot.version >= MAX_EVENTS:
            raise LedgerUnavailable("Task ledger retention bound was reached.")
        if kind not in {"created", "scoped", "planned", "authorized", "dispatched", "settled", "source_segment", "source_committed",
                        "checkpoint", "model_request", "semantic_review", "complete", "stopped", "recovered"}:
            raise ValueError("Unknown ledger event kind.")
        with self._access(), self._lock:
            self._check()
            connection = self._connection
            committed = False
            try:
                connection.execute("BEGIN IMMEDIATE")
                row = connection.execute("SELECT version FROM tasks WHERE task_id=?", (snapshot.spec.task_id,)).fetchone()
                if expected_version is None:
                    if row is not None or snapshot.version != 0:
                        raise LedgerConflict("Task identity already exists.")
                    if connection.execute("SELECT count(*) FROM tasks").fetchone()[0] >= MAX_TASKS:
                        raise LedgerUnavailable("Task ledger task bound was reached.")
                    connection.execute("INSERT INTO tasks VALUES (?, ?, ?)", (snapshot.spec.task_id, 0, payload))
                else:
                    if row != (expected_version,) or snapshot.version != expected_version + 1:
                        raise LedgerConflict("Task ledger version changed.")
                    old = self.get(snapshot.spec.task_id)
                    if old.spec != snapshot.spec or old.budget != snapshot.budget:
                        raise LedgerConflict("Task scope and budget are immutable.")
                    connection.execute("UPDATE tasks SET version=?, payload=? WHERE task_id=?",
                                       (snapshot.version, payload, snapshot.spec.task_id))
                connection.execute("INSERT INTO events VALUES (?, ?, ?, ?, ?)",
                                   (snapshot.spec.task_id, snapshot.version, kind, snapshot.state, snapshot.reason))
                connection.execute("COMMIT")
                committed = True
                if self._persist is not None:
                    data = connection.serialize()
                    if len(data) > MAX_DATABASE_BYTES:
                        raise LedgerUnavailable("Task ledger snapshot bound was reached.")
                    self._persist(data)
            except (LedgerConflict, LedgerUnavailable):
                if committed:
                    self.close()
                elif connection.in_transaction:
                    connection.execute("ROLLBACK")
                raise
            except Exception:
                if committed:
                    # Durable acknowledgement failed: never continue from RAM alone.
                    self.close()
                elif connection.in_transaction:
                    connection.execute("ROLLBACK")
                raise LedgerUnavailable("Task state could not be acknowledged durably.") from None
