"""Owned vault files, exclusive process lease and atomic ciphertext publication."""
from contextlib import ExitStack, closing, contextmanager, nullcontext
import hashlib
import os
from pathlib import Path
import stat
from uuid import uuid4

from app.runtime.cancellation import CancellationToken
from app.state.atomic import replace_state_file
from app.vault.types import OriginalChanged, RecoveryRequired, StorageUnavailable, VaultBusy


def remove_verified_original(path, digest, limit):
    """Delete the exact verified regular file, keeping Windows write/delete locks held."""
    path = Path(path).absolute()
    ordinary(path)
    if os.name != "nt":
        identity = path.stat()
        if identity.st_nlink != 1 or hashlib.sha256(read_bytes(path, limit)).hexdigest() != digest:
            raise OriginalChanged("Original changed before cleanup.")
        if path.stat() != identity:
            raise OriginalChanged("Original changed before cleanup.")
        path.unlink()
        return
    import ctypes
    from ctypes import wintypes
    import msvcrt
    from app.execution.windows_filesystem import _kernel, _FileInformation, pinned_parent
    kernel = _kernel()
    kernel.SetFileInformationByHandle.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel.SetFileInformationByHandle.restype = wintypes.BOOL
    with pinned_parent(path, CancellationToken()):
        handle = kernel.CreateFileW(str(path), 0x80000000 | 0x10000, 0x1, None, 3, 0x80 | 0x00200000, None)
        if handle == ctypes.c_void_p(-1).value:
            raise StorageUnavailable("Cannot safely acquire original cleanup access.")
        transferred = False
        try:
            info = _FileInformation()
            if not kernel.GetFileInformationByHandle(handle, ctypes.byref(info)):
                raise StorageUnavailable("Cannot inspect original cleanup access.")
            if info.attributes & (0x10 | 0x400 | 0x4) or info.links != 1 or (info.size_high << 32 | info.size_low) > limit:
                raise OriginalChanged("Original is not an unshared bounded regular file.")
            descriptor = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
            transferred = True
            with os.fdopen(descriptor, "rb") as stream:
                measured = hashlib.sha256()
                while chunk := stream.read(1024 * 1024):
                    measured.update(chunk)
                if measured.hexdigest() != digest:
                    raise OriginalChanged("Original changed before cleanup.")
                disposition = ctypes.c_ubyte(1)
                # FileDispositionInfo marks this owned handle for deletion on close.
                if not kernel.SetFileInformationByHandle(handle, 4, ctypes.byref(disposition), ctypes.sizeof(disposition)):
                    raise StorageUnavailable("Cannot safely remove the verified original.")
        finally:
            if not transferred:
                kernel.CloseHandle(handle)


def ordinary(path):
    path = Path(path).absolute()
    for part in (*reversed(path.parents), path):
        try:
            info = part.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise StorageUnavailable("Vault storage cannot follow filesystem links.")


@contextmanager
def snapshot(path, limit):
    ordinary(path)
    if os.name == "nt":
        from app.execution.windows_filesystem import open_file_snapshot
        with open_file_snapshot(path, limit, CancellationToken()) as (stream, _):
            yield stream
    else:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(descriptor, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
                raise RecoveryRequired("Invalid vault file type or size.")
            yield stream


def read_bytes(path, limit, *, open_snapshot=None):
    try:
        with (open_snapshot or snapshot)(path, limit) as source:
            data = source.read(limit + 1)
    except ValueError:
        raise RecoveryRequired("Vault file exceeds its safe size limit.") from None
    if len(data) > limit:
        raise RecoveryRequired("Vault file exceeds its size limit.")
    return data


def original_snapshot(path, limit):
    """Capture original bytes and file identity from the same bounded handle."""
    with snapshot(path, limit) as source:
        return _read_original(source, limit)


def _read_original(source, limit):
    info = os.fstat(source.fileno())
    if info.st_nlink != 1 or info.st_ino == 0:
        raise OriginalChanged("The original is not an identifiable, unshared file.")
    data = source.read(limit + 1)
    if len(data) > limit:
        raise RecoveryRequired("Original file exceeds its safe size limit.")
    return data, (info.st_dev, info.st_ino)


def _original_permissions(source):
    if os.name != "nt":
        return stat.S_IMODE(os.fstat(source.fileno()).st_mode)

    import msvcrt
    import pywintypes
    import win32security

    try:
        info = win32security.DACL_SECURITY_INFORMATION
        descriptor = win32security.GetSecurityInfo(
            msvcrt.get_osfhandle(source.fileno()), win32security.SE_FILE_OBJECT, info)
        return win32security.ConvertSecurityDescriptorToStringSecurityDescriptor(descriptor, 1, info)
    except pywintypes.error:
        raise StorageUnavailable("Cannot read the original file's access permissions.") from None


def _write_original_replacement(path, data, permissions):
    """Create the stage without making retained configuration more accessible."""
    if os.name != "nt":
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "wb") as output:
            output.write(data)
            output.flush()
            os.fchmod(output.fileno(), permissions)
            os.fsync(output.fileno())
        return

    import pywintypes
    import win32con
    import win32file
    import win32security

    try:
        security = pywintypes.SECURITY_ATTRIBUTES()
        security.SECURITY_DESCRIPTOR = win32security.ConvertStringSecurityDescriptorToSecurityDescriptor(permissions, 1)
        with closing(win32file.CreateFile(str(path), win32con.GENERIC_WRITE, 0, security,
                                          win32con.CREATE_NEW, win32con.FILE_ATTRIBUTE_NORMAL, None)) as handle:
            if win32file.WriteFile(handle, data) != (0, len(data)):
                raise OSError("The credential replacement was not written completely.")
            win32file.FlushFileBuffers(handle)
    except pywintypes.error:
        raise StorageUnavailable("Cannot stage the credential replacement with its original permissions.") from None


def rewrite_verified_original(path, digest, identity, limit, rewrite):
    """Stage an edit and recheck the selected file just before atomic publication."""
    guard = nullcontext()
    if os.name == "nt":
        from app.execution.windows_filesystem import pinned_parent
        guard = pinned_parent(path, CancellationToken())

    def check(data, actual_identity, expected_identity):
        if ((expected_identity is not None and actual_identity != expected_identity)
                or hashlib.sha256(data).hexdigest() != digest):
            raise OriginalChanged("Original credential configuration changed before cleanup.")

    with guard:
        with snapshot(path, limit) as source:
            data, current_identity = _read_original(source, limit)
            check(data, current_identity, identity)
            permissions = _original_permissions(source)

        def before_replace():
            with snapshot(path, limit) as source:
                current, actual_identity = _read_original(source, limit)
                check(current, actual_identity, current_identity)
                if _original_permissions(source) != permissions:
                    raise OriginalChanged("Original credential permissions changed before cleanup.")

        replacement = rewrite(data)
        try:
            atomic_write(path, replacement, before_replace=before_replace,
                         write_staged=lambda staged, content: _write_original_replacement(staged, content, permissions))
        except OSError:
            # A write can report an error after the name was replaced. Verify
            # the exact replacement before reporting that cleanup failed.
            if read_bytes(path, limit) != replacement:
                raise


@contextmanager
def pinned_objects(directory):
    """Hold the vault directory stable while its direct files are opened."""
    if os.name != "nt":
        ordinary(directory)
        yield None
        return
    from app.execution.windows_filesystem import open_file_snapshot, pinned_parent

    @contextmanager
    def open_child(path, limit):
        if path.parent != directory or path.name in {"", ".", ".."}:
            raise RecoveryRequired("Encrypted object escaped its storage directory.")
        with open_file_snapshot(path, limit, CancellationToken()) as (stream, _):
            yield stream

    with pinned_parent(directory / "guard", CancellationToken(), list_directory=True):
        yield open_child


def object_entries(directory, *, pinned):
    with os.scandir(directory) as entries:
        for entry in entries:
            path = Path(entry.path)
            if not pinned:
                ordinary(path)
            info = entry.stat(follow_symlinks=False)
            if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
                raise StorageUnavailable("Vault storage cannot follow filesystem links.")
            if not stat.S_ISREG(info.st_mode):
                raise RecoveryRequired("Unexpected object storage entry was preserved.")
            yield path


def sync_directory(path):
    # Windows file fsync + atomic replacement is the process-crash boundary.
    # Physical power-loss/media durability still needs hardware qualification.
    if os.name != "nt":
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def atomic_write(path, data, *, before_replace=None, write_staged=None):
    ordinary(path.parent)
    pending = path.parent / (".pending-" + uuid4().hex)
    try:
        if write_staged is None:
            with pending.open("xb") as output:
                output.write(data)
                output.flush()
                os.fsync(output.fileno())
        else:
            write_staged(pending, data)
        if before_replace is None:
            replace_state_file(pending, path)
        else:
            before_replace()
            # A failed publication must be retried with a fresh source check.
            os.replace(pending, path)
        sync_directory(path.parent)
    finally:
        pending.unlink(missing_ok=True)


def iter_files(root):
    """Bounded non-following walk; inspect directories before descending."""
    todo, seen = [Path(root)], 0
    while todo:
        directory = todo.pop()
        ordinary(directory)
        with os.scandir(directory) as entries:
            for entry in entries:
                seen += 1
                if seen > 100_000:
                    raise RecoveryRequired("Vault storage inventory exceeds its safe limit.")
                path = Path(entry.path)
                info = entry.stat(follow_symlinks=False)
                if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
                    raise StorageUnavailable("Vault storage contains a filesystem link.")
                if stat.S_ISDIR(info.st_mode):
                    todo.append(path)
                elif stat.S_ISREG(info.st_mode):
                    yield path, info.st_size
                else:
                    raise RecoveryRequired("Vault storage contains an unsupported file type.")


def remove_owned_snapshot(path, anchor):
    """Remove only one direct child of the explicitly owned backup directory."""
    path, anchor = Path(path).absolute(), Path(anchor).absolute()
    if path.parent != anchor:
        raise RecoveryRequired("Backup cleanup escaped its owned directory.")
    ordinary(path)
    files = list(iter_files(path))
    for child, _ in files:
        relative = child.relative_to(path)
        if not (relative.as_posix() in {"header.json", "state.bin", ".lease"}
                or len(relative.parts) == 2 and relative.parts[0] == "objects"
                and relative.suffix == ".bin" and len(relative.stem) == 32):
            raise RecoveryRequired("Unexpected backup contents were preserved.")
    for child, _ in files:
        child.unlink()
    for directory in sorted((p for p in path.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
        directory.rmdir()
    path.rmdir()


class Lease:
    """OS-owned lock: released on close/process death; stale files are harmless."""
    def __init__(self, root, *, child_directories=("objects", "backups")):
        self._stack = ExitStack()
        self._fd = None
        try:
            ordinary(root)
            if not root.is_dir():
                raise StorageUnavailable("Vault location is unavailable.")
            if os.name == "nt":
                from app.execution.windows_filesystem import pinned_parent
                for directory in (root, *(root / name for name in child_directories)):
                    self._stack.enter_context(pinned_parent(directory / "guard", CancellationToken()))
            ordinary(root / ".lease")
            self._fd = os.open(root / ".lease", os.O_RDWR | os.O_CREAT, 0o600)
            info = os.fstat(self._fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise StorageUnavailable("Vault lease must be an unshared regular file.")
            if info.st_size == 0:
                os.write(self._fd, b"\0")
            os.lseek(self._fd, 0, os.SEEK_SET)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self._fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            self.close()
            if getattr(error, "winerror", None) in {32, 33} or error.errno in {11, 13}:
                raise VaultBusy("Vault is busy or cannot acquire exclusive access.") from None
            raise StorageUnavailable("Cannot acquire vault storage access.") from None
        except BaseException:
            self.close()
            raise

    def close(self):
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
        self._stack.close()
