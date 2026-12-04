"""Fresh Windows workspace accounting with ancestry pinned during traversal."""
import ctypes
import os
from pathlib import Path
import stat

from app.capabilities.contracts import CapabilityErrorCode as Code, CapabilityExecutionError as Error
from app.execution.windows_filesystem import _FileInformation, _kernel
from app.vault.types import StorageUnavailable


_MAX_ENTRIES = 100_000


def windows_usage(root, *, check_cancelled=lambda: None):
    # Revalidating every directory's entire ancestry makes inventory proportional
    # to both tree size and depth. Hold each active ancestor instead. No sizes,
    # identities or handles survive this call; external growth is checked afresh.
    root = Path(root).absolute()
    kernel = _kernel()
    ancestors, frames = [], []

    def pin(path):
        # Open the directory itself, not a reparse target. Withhold write/delete
        # sharing until its enumeration and all descendant enumerations finish.
        # FILE_LIST_DIRECTORY participates in Windows share-access checks;
        # FILE_READ_ATTRIBUTES alone does not prevent ancestor replacement.
        handle = kernel.CreateFileW(str(path), 0x81, 0x1, None, 3,
                                    0x02000000 | 0x00200000, None)
        if handle == ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            info = _FileInformation()
            if not kernel.GetFileInformationByHandle(handle, ctypes.byref(info)):
                raise ctypes.WinError(ctypes.get_last_error())
            if info.attributes & 0x400:
                raise StorageUnavailable("Vault storage cannot follow filesystem links.")
            if not info.attributes & 0x10:
                raise NotADirectoryError(str(path))
            return handle
        except BaseException:
            kernel.CloseHandle(handle)
            raise

    try:
        try:
            for ancestor in (*reversed(root.parents), root):
                ancestors.append(pin(ancestor))
        except FileNotFoundError:
            return 0
        frames.append((os.scandir(root), None))
        total = seen = 0
        while frames:
            check_cancelled()
            iterator, handle = frames[-1]
            try:
                entry = next(iterator)
            except StopIteration:
                iterator.close()
                if handle is not None:
                    kernel.CloseHandle(handle)
                frames.pop()
                continue
            seen += 1
            if seen > _MAX_ENTRIES:
                raise Error(Code.INACCESSIBLE, "The node workspace inventory exceeds its safe limit.")
            try:
                info = entry.stat(follow_symlinks=False)
            except FileNotFoundError:
                continue  # Build tools can remove temporary files during accounting.
            if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
                raise Error(Code.INACCESSIBLE, "Workspace storage cannot follow filesystem links.")
            if stat.S_ISDIR(info.st_mode):
                try:
                    child = pin(entry.path)
                except FileNotFoundError:
                    continue
                try:
                    children = os.scandir(entry.path)
                except BaseException:
                    kernel.CloseHandle(child)
                    raise
                frames.append((children, child))
            elif stat.S_ISREG(info.st_mode):
                total += info.st_size
        return total
    finally:
        for iterator, handle in reversed(frames):
            iterator.close()
            if handle is not None:
                kernel.CloseHandle(handle)
        for handle in reversed(ancestors):
            kernel.CloseHandle(handle)
