"""Windows inventory must stay fresh, bounded, pinned and release every handle."""
import ctypes
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.capabilities.contracts import CapabilityExecutionError
from app.portable.workspace import usage
from app.portable import workspace_inventory as inventory
from app.vault.types import StorageUnavailable


pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows handle boundary")


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / "workspace"
    leaf = root / "project" / "nested"
    leaf.mkdir(parents=True)
    (root / "empty").mkdir()
    (root / "top.txt").write_bytes(b"123")
    (leaf / "bottom.txt").write_bytes(b"12345")
    return root


@pytest.fixture
def handles(monkeypatch):
    native = inventory._kernel()

    class TrackedKernel:
        def __init__(self):
            self.live, self.paths = set(), []

        def CreateFileW(self, path, access, sharing, *args):
            assert access == 0x81 and sharing == 0x1
            assert args[-2] == 0x02000000 | 0x00200000
            handle = native.CreateFileW(path, access, sharing, *args)
            if handle != ctypes.c_void_p(-1).value:
                self.live.add(handle)
                self.paths.append(Path(path))
            return handle

        def GetFileInformationByHandle(self, *args):
            return native.GetFileInformationByHandle(*args)

        def CloseHandle(self, handle):
            assert handle in self.live
            self.live.remove(handle)
            return native.CloseHandle(handle)

    tracked = TrackedKernel()
    monkeypatch.setattr(inventory, "_kernel", lambda: tracked)
    yield tracked
    assert not tracked.live


def test_each_ancestor_is_checked_once_per_fresh_inventory(tree, handles):
    assert usage(tree) == 8
    expected = {*tree.parents, tree, tree / "empty", tree / "project", tree / "project/nested"}
    assert set(handles.paths) == expected
    assert len(handles.paths) == len(expected)


def test_external_growth_deletion_and_new_directories_are_seen_immediately(tree, handles):
    assert usage(tree) == 8
    (tree / "top.txt").write_bytes(b"x" * 19)
    assert usage(tree) == 24
    (tree / "project/nested/bottom.txt").unlink()
    assert usage(tree) == 19
    (tree / "new").mkdir()
    (tree / "new/file.txt").write_bytes(b"12")
    assert usage(tree) == 21


def test_missing_workspace_is_empty_and_regular_file_is_rejected(tree, handles):
    assert usage(tree / "missing" / "also-missing") == 0
    with pytest.raises(NotADirectoryError):
        usage(tree / "top.txt")


def test_active_ancestry_cannot_be_replaced_and_is_released_after_scan(tree, handles, monkeypatch):
    scandir = inventory.os.scandir
    checked = []

    def inspect(path):
        if Path(path) == tree / "project/nested":
            for parent in (tree, tree / "project", tree / "project/nested"):
                with pytest.raises(PermissionError):
                    parent.rename(parent.with_name(parent.name + "-moved"))
                checked.append(parent)
        return scandir(path)

    monkeypatch.setattr(inventory.os, "scandir", inspect)
    assert usage(tree) == 8
    assert len(checked) == 3
    assert not handles.live
    moved = tree.with_name("workspace-moved")
    tree.rename(moved)
    assert usage(tree) == 0
    assert usage(moved) == 8
    moved.rename(tree)


def test_directory_pins_allow_normal_project_file_writes(tree, handles, monkeypatch):
    scandir = inventory.os.scandir
    def write_during_scan(path):
        if Path(path) == tree / "project/nested":
            (Path(path) / "bottom.txt").write_bytes(b"x" * 9)
            (Path(path) / "created.txt").write_bytes(b"12")
            temporary = Path(path) / "temporary.txt"
            temporary.write_bytes(b"temporary")
            temporary.unlink()
        return scandir(path)
    monkeypatch.setattr(inventory.os, "scandir", write_during_scan)
    assert usage(tree) == 14


@pytest.mark.parametrize("failure", ["enumeration", "start_enumeration", "stat", "pin", "entry_limit"])
def test_partial_traversal_failures_release_all_handles(tree, handles, monkeypatch, failure):
    scandir = inventory.os.scandir

    class BrokenEntries:
        def __init__(self):
            self.closed = False

        def __next__(self):
            if failure == "enumeration":
                raise PermissionError("synthetic inaccessible subtree")
            def fail(**kwargs):
                raise PermissionError("synthetic inaccessible entry")
            return SimpleNamespace(stat=fail)

        def close(self):
            self.closed = True

    broken = BrokenEntries()
    if failure in {"enumeration", "stat"}:
        monkeypatch.setattr(inventory.os, "scandir", lambda path:
            broken if Path(path) == tree / "project/nested" else scandir(path))
    elif failure == "start_enumeration":
        def fail_on_open(path):
            if Path(path) == tree / "project/nested":
                raise PermissionError("synthetic directory enumeration failure")
            return scandir(path)
        monkeypatch.setattr(inventory.os, "scandir", fail_on_open)
    elif failure == "pin":
        original = handles.GetFileInformationByHandle
        def fail_on_leaf(handle, info):
            if handles.paths[-1] == tree / "project/nested":
                raise PermissionError("synthetic inspection failure")
            return original(handle, info)
        monkeypatch.setattr(handles, "GetFileInformationByHandle", fail_on_leaf)
    else:
        monkeypatch.setattr(inventory, "_MAX_ENTRIES", 1)
    with pytest.raises((PermissionError, CapabilityExecutionError)):
        usage(tree)
    if failure in {"enumeration", "stat"}:
        assert broken.closed
    assert not handles.live
    tree.rename(tree.with_name("released"))


def test_directory_changed_to_reparse_point_is_rejected_after_open(tree, handles, monkeypatch):
    original = handles.GetFileInformationByHandle
    def reparse(handle, info):
        result = original(handle, info)
        if handles.paths[-1] == tree / "project":
            info._obj.attributes |= 0x400
        return result
    monkeypatch.setattr(handles, "GetFileInformationByHandle", reparse)
    with pytest.raises(StorageUnavailable, match="filesystem links"):
        usage(tree)


def test_reparse_entry_is_rejected_without_descending(tree, handles, monkeypatch):
    scandir = inventory.os.scandir
    real = (tree / "top.txt").stat()
    class ReparseEntries:
        def __next__(self):
            return SimpleNamespace(stat=lambda **kwargs:
                SimpleNamespace(st_mode=real.st_mode, st_file_attributes=0x400))
        def close(self):
            pass
    monkeypatch.setattr(inventory.os, "scandir", lambda path:
        ReparseEntries() if Path(path) == tree / "project/nested" else scandir(path))
    with pytest.raises(CapabilityExecutionError, match="filesystem links"):
        usage(tree)


def test_removal_of_temporary_entry_during_enumeration_is_tolerated(tree, handles, monkeypatch):
    scandir = inventory.os.scandir
    class RemovedEntry:
        def stat(self, **kwargs):
            raise FileNotFoundError
    class Entries:
        def __init__(self, path):
            self.iterator = scandir(path)
            self.removed = False
        def __next__(self):
            if not self.removed:
                self.removed = True
                return RemovedEntry()
            return next(self.iterator)
        def close(self):
            self.iterator.close()
    monkeypatch.setattr(inventory.os, "scandir", Entries)
    assert usage(tree) == 8


def test_real_directory_link_is_rejected_at_root_and_below_it(tmp_path, handles):
    target = tmp_path / "outside"
    target.mkdir()
    root = tmp_path / "workspace"
    root.mkdir()
    link = root / "link"
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError as error:
        pytest.skip(f"Windows symlink creation unavailable: {error.winerror}")
    with pytest.raises(CapabilityExecutionError, match="filesystem links"):
        usage(root)
    with pytest.raises(StorageUnavailable, match="filesystem links"):
        usage(link)
