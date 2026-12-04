from io import BytesIO

import pytest

from app.portable import developer_python, provision
from app.portable.developer_tools import DeveloperToolsError, developer_payload
from app.runtime.cancellation import CancellationSource, TaskCancelled
from app.runtime.git_runtime import MINGIT_FILES


def _write(root, names):
    for name in names:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"public fixture")


def _build(name, target):
    paths = {
        "python": developer_python.REQUIRED,
        "virtualenv": ("virtualenv/__main__.py", "distlib/__init__.py", "filelock/__init__.py",
                       "platformdirs/__init__.py", "virtualenv/seed/wheels/embed/pip-25.1.1-py3-none-any.whl"),
        "git": MINGIT_FILES,
    }
    _write(target, paths[name])


@pytest.mark.parametrize("bundled_git", [False, True])
def test_missing_portable_tools_are_prepared_once_and_exported(tmp_path, monkeypatch, bundled_git):
    _write(tmp_path, ["packaging/virtualenv.lock"])
    if bundled_git:
        _build("git", tmp_path / "runtime/python/git")
    built = []

    def build(root, candidate, name, token):
        assert root == tmp_path
        built.append(name)
        _build(name, candidate)

    monkeypatch.setattr(provision, "_build", build)
    monkeypatch.setattr("app.portable.developer_tools.shutil.which", lambda name: None)
    for _ in range(2):
        provision.prepare_developer_tools(tmp_path, CancellationSource().token, lambda *args: None)
    assert built == (["python", "virtualenv"] if bundled_git else ["python", "virtualenv", "git"])
    names = {path for _, path, _ in developer_payload(tmp_path, require_python=True)}
    assert {"runtime/development-tools/python/python.exe", "runtime/development-tools/virtualenv/virtualenv/__main__.py",
            "runtime/development-tools/git/ucrt64/bin/git-remote-https.exe"} <= names


def test_cancelled_preparation_releases_partial_tools(tmp_path, monkeypatch):
    _write(tmp_path, ["packaging/virtualenv.lock"])
    cancellation = CancellationSource()

    def cancel(root, candidate, name, token):
        _build(name, candidate)
        cancellation.cancel()

    monkeypatch.setattr(provision, "_build", cancel)
    with pytest.raises(TaskCancelled):
        provision.prepare_developer_tools(tmp_path, cancellation.token, lambda *args: None)
    assert not list((tmp_path / "runtime/development-tools").iterdir())


def test_existing_incomplete_tool_is_preserved(tmp_path):
    _write(tmp_path, ["packaging/virtualenv.lock", "runtime/development-tools/python/sentinel.txt"])
    with pytest.raises(DeveloperToolsError, match="Existing portable python is incomplete"):
        provision.prepare_developer_tools(tmp_path, CancellationSource().token, lambda *args: None)
    assert (tmp_path / "runtime/development-tools/python/sentinel.txt").read_bytes() == b"public fixture"


def test_git_download_with_wrong_checksum_is_not_extracted(tmp_path, monkeypatch):
    (tmp_path / "packaging").mkdir()
    (tmp_path / "packaging/public-git.lock.json").write_text(
        '{"url":"https://github.com/git-for-windows/git/releases/download/v2.56.1.windows.2/'
        'MinGit-2.56.1.2-64-bit.zip","sha256":"' + "0" * 64 + '"}', encoding="ascii")
    monkeypatch.setattr(provision, "urlopen", lambda url, timeout: BytesIO(b"invalid archive"))
    target = tmp_path / "git"
    with pytest.raises(ValueError, match="pinned checksum"):
        provision._install_git(tmp_path, target)
    assert not target.exists()
