from __future__ import annotations

import ctypes
from ctypes import wintypes
from contextlib import closing, contextmanager
from functools import lru_cache
import os
from pathlib import Path


class _FileInformation(ctypes.Structure):
    _fields_ = [
        ("attributes", wintypes.DWORD),
        ("created", wintypes.FILETIME),
        ("accessed", wintypes.FILETIME),
        ("written", wintypes.FILETIME),
        ("volume", wintypes.DWORD),
        ("size_high", wintypes.DWORD),
        ("size_low", wintypes.DWORD),
        ("links", wintypes.DWORD),
        ("index_high", wintypes.DWORD),
        ("index_low", wintypes.DWORD),
    ]


class _UnicodeString(ctypes.Structure):
    _fields_ = [("length", wintypes.USHORT), ("maximum", wintypes.USHORT),
                ("buffer", wintypes.LPWSTR)]


class _ObjectAttributes(ctypes.Structure):
    _fields_ = [("length", wintypes.ULONG), ("root", wintypes.HANDLE),
                ("name", ctypes.POINTER(_UnicodeString)), ("attributes", wintypes.ULONG),
                ("security", ctypes.c_void_p), ("quality", ctypes.c_void_p)]


class _IoStatus(ctypes.Structure):
    _fields_ = [("status", ctypes.c_void_p), ("information", ctypes.c_size_t)]


def _kernel():
    if os.name != "nt":
        raise OSError("Folder creation requires Windows.")
    return _kernel_bindings()


@lru_cache(maxsize=1)
def _kernel_bindings():
    # Reuse immutable DLL bindings across snapshots; repeated LoadLibrary calls
    # yield to Qt's main thread. Identities, handles and file checks stay fresh.
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                  ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD,
                                  wintypes.HANDLE]
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    kernel.GetFileInformationByHandle.argtypes = [wintypes.HANDLE,
                                                ctypes.POINTER(_FileInformation)]
    kernel.GetFileInformationByHandle.restype = wintypes.BOOL
    return kernel


def directory_identity(handle, *, drive_root: bool = False) -> str:
    info = _FileInformation()
    if not _kernel().GetFileInformationByHandle(handle, ctypes.byref(info)):
        raise ctypes.WinError(ctypes.get_last_error())
    if (not info.attributes & 0x10 or info.attributes & 0x400
            or (info.attributes & 0x4 and not drive_root)):
        raise PermissionError("Reparse points and system directories are protected.")
    return f"{info.volume:x}:{info.index_high:x}:{info.index_low:x}"


def file_identity(path: Path) -> str:
    """Inspect one existing regular file without following reparse-point targets."""
    kernel = _kernel()
    handle = kernel.CreateFileW(str(path), 0x80, 0x1, None, 3, 0x80 | 0x00200000, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        info = _FileInformation()
        if not kernel.GetFileInformationByHandle(handle, ctypes.byref(info)):
            raise ctypes.WinError(ctypes.get_last_error())
        if info.attributes & 0x10:
            raise IsADirectoryError("The target is a directory, not a text file.")
        if info.attributes & 0x400 or info.attributes & 0x4:
            raise PermissionError("Reparse and system files are protected.")
        return f"{info.volume:x}:{info.index_high:x}:{info.index_low:x}"
    finally:
        kernel.CloseHandle(handle)


def directory_identity_for_path(path: Path) -> str:
    """Inspect one existing directory without following reparse-point targets."""
    kernel = _kernel()
    handle = kernel.CreateFileW(str(path), 0x80, 0x1, None, 3, 0x02000000 | 0x00200000, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return directory_identity(handle)
    finally:
        kernel.CloseHandle(handle)


@contextmanager
def open_file_snapshot(path: Path, max_bytes: int, cancellation, *, share_writes=False, writable=False):
    """Open a bounded regular file without following links. Readers that share writes must recheck freshness."""
    import msvcrt

    cancellation.raise_if_cancelled()
    kernel = _kernel()
    share_mode = 0 if writable else (0x7 if share_writes else 0x1)
    access = 0xC0000000 if writable else 0x80000000
    handle = kernel.CreateFileW(str(path), access, share_mode, None, 3,
                                0x80 | 0x00200000, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    transferred = False
    try:
        info = _FileInformation()
        if not kernel.GetFileInformationByHandle(handle, ctypes.byref(info)):
            raise ctypes.WinError(ctypes.get_last_error())
        if info.attributes & (0x10 | 0x400 | 0x4):
            raise PermissionError("Only regular non-reparse, non-system files can be edited.")
        if ((info.size_high << 32) | info.size_low) > max_bytes:
            raise ValueError("The file exceeds the snapshot byte limit.")
        identity = f"{info.volume:x}:{info.index_high:x}:{info.index_low:x}"
        descriptor = msvcrt.open_osfhandle(handle, (os.O_RDWR if writable else os.O_RDONLY) | os.O_BINARY)
        transferred = True
        with os.fdopen(descriptor, "r+b" if writable else "rb") as stream:
            yield stream, identity
    finally:
        if not transferred:
            kernel.CloseHandle(handle)


def write_private_recovery_file(path: Path, data: bytes) -> str:
    """Create a new, durable recovery file with read access restricted to this user."""
    import pywintypes
    import win32api
    import win32con
    import win32file
    import win32security

    with closing(win32security.OpenProcessToken(win32api.GetCurrentProcess(), win32con.TOKEN_QUERY)) as token:
        sid, _ = win32security.GetTokenInformation(token, win32security.TokenUser)
    security = pywintypes.SECURITY_ATTRIBUTES()
    security.SECURITY_DESCRIPTOR = win32security.ConvertStringSecurityDescriptorToSecurityDescriptor(
        f"D:P(A;;FA;;;{win32security.ConvertSidToStringSid(sid)})", 1)
    with closing(win32file.CreateFile(str(path), win32con.GENERIC_WRITE, 0, security,
                                      win32con.CREATE_NEW, win32con.FILE_ATTRIBUTE_NORMAL, None)) as handle:
        info = _FileInformation()
        if not _kernel().GetFileInformationByHandle(int(handle), ctypes.byref(info)):
            raise ctypes.WinError(ctypes.get_last_error())
        if win32file.WriteFile(handle, data) != (0, len(data)):
            raise OSError("The recovery copy was not written completely.")
        win32file.FlushFileBuffers(handle)
    return f"{info.volume:x}:{info.index_high:x}:{info.index_low:x}"


def read_file_snapshot(path: Path, max_bytes: int, cancellation) -> tuple[bytes, str]:
    """Read bounded bytes and identity from one non-following, write/delete-locked handle."""
    with open_file_snapshot(path, max_bytes, cancellation) as (stream, identity):
        data = stream.read(max_bytes + 1)
    cancellation.raise_if_cancelled()
    if len(data) > max_bytes:
        raise ValueError("The file exceeds the snapshot byte limit.")
    return data, identity


@contextmanager
def pinned_parent(path: Path, cancellation, *, list_directory=False):
    """Hold every ancestor without write/delete sharing during the filesystem operation."""
    kernel = _kernel()
    handles = []
    try:
        for ancestor in reversed(path.parents):
            cancellation.raise_if_cancelled()
            # FILE_LIST_DIRECTORY participates in sharing checks. Attribute-only
            # access is insufficient when descendants will reuse this ancestry.
            handle = kernel.CreateFileW(
                str(ancestor), 0x81 if list_directory else 0x80, 0x1, None, 3, 0x02000000 | 0x00200000, None
            )
            if handle == ctypes.c_void_p(-1).value:
                raise ctypes.WinError(ctypes.get_last_error())
            handles.append(handle)
            identity = directory_identity(handle, drive_root=ancestor == Path(ancestor.anchor))
        yield handles[-1], identity
    finally:
        for handle in reversed(handles):
            kernel.CloseHandle(handle)


def create_child_directory(parent_handle, name: str) -> str:
    """Atomically create one new child and inspect its returned handle, without reopening a path."""
    native = ctypes.WinDLL("ntdll")
    native.NtCreateFile.argtypes = [ctypes.POINTER(wintypes.HANDLE), wintypes.ULONG,
        ctypes.POINTER(_ObjectAttributes), ctypes.POINTER(_IoStatus), ctypes.c_void_p,
        wintypes.ULONG, wintypes.ULONG, wintypes.ULONG, wintypes.ULONG, ctypes.c_void_p,
        wintypes.ULONG]
    native.NtCreateFile.restype = wintypes.LONG
    native.RtlNtStatusToDosError.argtypes = [wintypes.LONG]
    native.RtlNtStatusToDosError.restype = wintypes.ULONG
    buffer = ctypes.create_unicode_buffer(name)
    length = len(name.encode("utf-16-le"))
    unicode_name = _UnicodeString(length, length + 2, ctypes.cast(buffer, wintypes.LPWSTR))
    attributes = _ObjectAttributes(ctypes.sizeof(_ObjectAttributes), parent_handle,
                                   ctypes.pointer(unicode_name), 0x40, None, None)
    handle = wintypes.HANDLE()
    outcome = _IoStatus()
    # FILE_CREATE fails on collisions; DIRECTORY_FILE and SYNCHRONOUS_IO_NONALERT return a directory.
    status = native.NtCreateFile(ctypes.byref(handle), 0x100080, ctypes.byref(attributes),
        ctypes.byref(outcome), None, 0x80, 1, 2, 0x21, None, 0)
    if status < 0:
        raise ctypes.WinError(native.RtlNtStatusToDosError(status))
    try:
        if outcome.information != 2:
            raise RuntimeError("The folder creation outcome was not verified.")
        try:
            return directory_identity(handle)
        except OSError as exc:
            raise RuntimeError("The created folder could not be verified.") from exc
    finally:
        _kernel().CloseHandle(handle)
