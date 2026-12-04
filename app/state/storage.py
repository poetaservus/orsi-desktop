from __future__ import annotations

import json
import os
from pathlib import Path
from threading import RLock
from typing import Any

from app.state.atomic import replace_state_file, retryable_state_write


class JsonStore:
    def __init__(self, path: Path): self.path = path; self._lock = RLock()
    def load(self, default: Any = None):
        with self._lock:
            from app.vault.session import PersonalPath
            if isinstance(self.path, PersonalPath):
                with self.path.session.operation():
                    try:
                        return json.loads(self.path.read_text())
                    except FileNotFoundError:
                        return default
            try: return json.loads(self.path.read_text(encoding="utf-8"))
            except FileNotFoundError: return default
    def save(self, value: Any):
        with self._lock:
            from app.vault.session import PersonalPath
            if isinstance(self.path, PersonalPath):
                self.path.write_bytes((json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_suffix(self.path.suffix + ".tmp")
            with temporary.open("w", encoding="utf-8", newline="\n") as handle:
                json.dump(value, handle, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            replace_state_file(temporary, self.path)

    def save_recoverable(self, value, *, expected, previous, decode):
        """Recover an atomic plain-state write against its exact typed values."""
        from app.vault.types import RecoveryRequired

        missing = object()
        with self._lock:
            for attempt in range(2):
                try:
                    self.save(value)
                    return
                except OSError as error:
                    try:
                        raw = self.load(missing)
                        saved = None if raw is missing else decode(json.dumps(raw))
                    except (TypeError, ValueError):
                        raise RecoveryRequired("Saved state could not be verified.") from None
                    if saved == expected:
                        return
                    if saved != previous:
                        raise RecoveryRequired("Saved state changed during publication.") from None
                    if attempt or not retryable_state_write(error):
                        raise

    def snapshot(self, destination, *, signature, prefix: bytes, replacement: bytes):
        """Copy a committed record, replacing only its checked fixed-size header.

        Conversation writers put the status first. No transcript is decoded or
        re-serialized here; a changed source or unexpected layout fails closed.
        """
        if not prefix or len(prefix) != len(replacement) or len(prefix) > 1024:
            raise ValueError("Invalid snapshot header.")
        if destination == self.path:
            raise ValueError("A snapshot must have its own destination.")
        with self._lock:
            from app.vault.session import PersonalPath
            if isinstance(self.path, PersonalPath):
                if not isinstance(destination, PersonalPath) or destination.session is not self.path.session:
                    raise ValueError("Snapshots must stay within their selected profile.")
                def rewrite(data):
                    if not data.startswith(prefix) or len(data) != signature[0]:
                        raise ValueError("Committed snapshot header changed.")
                    return replacement + data[len(prefix):]
                with self.path.session.operation() as vault:
                    vault.copy_record(self.path.key, destination.key,
                                      expected_version=signature[1], rewrite=rewrite)
                return
            if isinstance(destination, PersonalPath):
                raise ValueError("Snapshots must stay within their selected store.")
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(destination.suffix + ".tmp")
            def unchanged(info):
                return [info.st_size, info.st_mtime_ns] == signature
            try:
                with self.path.open("rb") as source:
                    if not unchanged(os.fstat(source.fileno())) or source.read(len(prefix)) != prefix:
                        raise ValueError("Committed snapshot source changed.")
                    with temporary.open("wb") as output:
                        output.write(replacement)
                        remaining = signature[0] - len(prefix)
                        while remaining:
                            chunk = source.read(min(1024 * 1024, remaining))
                            if not chunk:
                                raise ValueError("Committed snapshot source changed.")
                            output.write(chunk)
                            remaining -= len(chunk)
                        if source.read(1):
                            raise ValueError("Committed snapshot source changed.")
                        output.flush()
                        os.fsync(output.fileno())
                    if not unchanged(os.fstat(source.fileno())) or not unchanged(self.path.stat()):
                        raise ValueError("Committed snapshot source changed.")
                replace_state_file(temporary, destination)
            finally:
                temporary.unlink(missing_ok=True)
