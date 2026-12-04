"""Bounded MCP stdio on ORSI's atomic Windows job ownership, with no wire logging."""
from __future__ import annotations

from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
from subprocess import TimeoutExpired
from threading import Lock, RLock
from tempfile import TemporaryDirectory

import anyio
from mcp.shared.message import SessionMessage
from mcp.types import jsonrpc_message_adapter

from app.runtime.owned_process import start_owned_process


MAX_FRAME_BYTES = 65_536


class TransportFailure(RuntimeError):
    """Content-free failure suitable for the SDK session boundary."""


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON field.")
        result[key] = value
    return result


def bridge_environment(root: Path) -> dict[str, str]:
    from app.runtime.process_environment import EXECUTION, PROFILE, process_environment
    result = process_environment(EXECUTION | PROFILE)
    temporary = root / "state/mcp/tmp"
    temporary.mkdir(parents=True, exist_ok=True)
    result.update(TEMP=str(temporary), TMP=str(temporary), PYTHONIOENCODING="utf-8",
                  PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    return result


class _PipeStream:
    def __init__(self, fd):
        self.fd = fd

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        await self.aclose()

    async def aclose(self):
        # SDK context exits may call aclose first. The transport coordinates
        # stream closure and the owned job's lifetime.
        pass


class _ReadPipe(_PipeStream):
    def __init__(self, fd, abort):
        super().__init__(fd)
        self.buffer = bytearray()
        self.abort = abort

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return await self.receive()
        except anyio.EndOfStream:
            raise StopAsyncIteration from None

    async def receive(self):
        try:
            while b"\n" not in self.buffer:
                chunk = await anyio.to_thread.run_sync(os.read, self.fd, 4096)
                if not chunk:
                    if self.buffer:
                        raise TransportFailure("Incomplete MCP frame.")
                    raise anyio.EndOfStream
                self.buffer.extend(chunk)
                if len(self.buffer.split(b"\n", 1)[0]) > MAX_FRAME_BYTES:
                    raise TransportFailure("MCP frame limit exceeded.")
            line, _, remaining = self.buffer.partition(b"\n")
            self.buffer = bytearray(remaining)
            if len(line) > MAX_FRAME_BYTES:
                raise TransportFailure("MCP frame limit exceeded.")
            decoded = json.loads(line, object_pairs_hook=_unique_object,
                                 parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
            return SessionMessage(jsonrpc_message_adapter.validate_python(decoded, by_name=False))
        except anyio.EndOfStream:
            raise
        except TransportFailure:
            self.abort()
            raise
        except (ValueError, UnicodeError, OSError, RecursionError):
            self.abort()
            raise TransportFailure("Invalid MCP frame; connection closed.") from None


class _WritePipe(_PipeStream):
    def __init__(self, fd):
        super().__init__(fd)
        self._write_lock = Lock()

    def close_input(self):
        # Never wait behind a blocked pipe write or close a descriptor that an
        # in-flight write could still use after Windows reuses it.
        if not self._write_lock.acquire(blocking=False):
            return None
        try:
            fd = self.fd
            if fd is not None:
                os.close(fd)
                self.fd = None
            return fd
        finally:
            self._write_lock.release()

    async def send(self, item):
        encoded = item.message.model_dump_json(by_alias=True, exclude_unset=True).encode("utf-8") + b"\n"
        if len(encoded) > MAX_FRAME_BYTES:
            raise TransportFailure("MCP request frame limit exceeded.")

        def write():
            with self._write_lock:
                if self.fd is None:
                    raise OSError("MCP input pipe closed.")
                remaining = memoryview(encoded)
                while remaining:
                    count = os.write(self.fd, remaining)
                    remaining = remaining[count:]

        try:
            await anyio.to_thread.run_sync(write)
        except OSError:
            raise TransportFailure("MCP input pipe closed.") from None


class OwnedStdioTransport:
    """Trusted app composition supplies argv; model/config data cannot choose it."""

    def __init__(self, command, *, root: Path):
        self.command, self.root = tuple(command), Path(root)
        self.process = None
        self._lock = RLock()
        self._fds = []
        self._write_pipe = None
        self._closed = False
        self._temporary = None
        self._temporary_identity = None
        self._temporary_parent = None
        self.temporary_released = True

    @property
    def pid(self):
        return self.process.pid if self.process is not None else None

    def abort(self):
        with self._lock:
            self._closed = True
            if self.process is not None:
                if self.process.poll() is None and self._write_pipe is not None:
                    fd = self._write_pipe.close_input()
                    if fd is not None:
                        self._fds.remove(fd)
                        try:
                            self.process.wait(timeout=0.25)
                        except TimeoutExpired:
                            pass  # The owned job records and verifies escalation.
                self.process.close()
            self._release_temporary()

    def _release_temporary(self):
        if self._temporary is None:
            return
        path = Path(self._temporary.name)
        try:
            if path.exists():
                current = path.stat()
                if (path.resolve() != path.absolute() or not path.is_relative_to(self._temporary_parent)
                        or (current.st_dev, current.st_ino) != self._temporary_identity):
                    self._temporary._finalizer.detach()
                    self._temporary = None
                    self.temporary_released = False
                    return
            self._temporary.cleanup()
            self._temporary = None
            self.temporary_released = True
        except OSError:
            self.temporary_released = False

    @asynccontextmanager
    async def open(self):
        with self._lock:
            if self._closed or self.process is not None:
                raise TransportFailure("MCP transports are single-use.")
            child_in, parent_in = os.pipe()
            parent_out, child_out = os.pipe()
            self._fds = [child_in, parent_in, parent_out, child_out]
            try:
                environment = bridge_environment(self.root)
                self._temporary_parent = Path(environment["TEMP"]).resolve(strict=True)
                self._temporary = TemporaryDirectory(prefix="mcp-", dir=self._temporary_parent)
                temporary = Path(self._temporary.name)
                identity = temporary.stat()
                self._temporary_identity = (identity.st_dev, identity.st_ino)
                self.temporary_released = False
                environment["TEMP"] = environment["TMP"] = str(temporary)
                self.process = start_owned_process(self.command, cwd=self.root,
                    env=environment, stdin=child_in, stdout=child_out)
                os.close(child_in)
                self._fds.remove(child_in)
                os.close(child_out)
                self._fds.remove(child_out)
                self._write_pipe = _WritePipe(parent_in)
            except BaseException:
                for fd in self._fds:
                    os.close(fd)
                self._fds.clear()
                self._closed = True
                self._release_temporary()
                raise
        try:
            yield _ReadPipe(parent_out, self.abort), self._write_pipe
        finally:
            # No PID lookup and no fallback to an unowned subprocess. Closing the
            # job releases descendants even if a server exits before its child.
            self.abort()
            with self._lock:
                for fd in self._fds:
                    os.close(fd)
                self._fds.clear()
                self._closed = True
