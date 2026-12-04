from pathlib import Path
import os
import shutil

import pytest

import app.portable.developer_tools as tools
from app.capabilities import project_verification as verification
from app.runtime import git_runtime


@pytest.mark.parametrize("git_runtime", ["mingw64", "ucrt64"])
@pytest.mark.parametrize("git_entry", ["cmd", "bin"])
def test_developer_distributions_are_independent_after_relocation_without_private_configuration(
        tmp_path, monkeypatch, git_runtime, git_entry):
    host = tmp_path / "host installations"
    public = {"node/node.exe": b"node executable", "node/npm.cmd": b"npm wrapper",
        "node/node_modules/npm/bin/npm-cli.js": b"npm CLI", "node/node_modules/npm/package.json": b'{}',
        "node/node_modules/npm/LICENSE": b"npm license", "git/cmd/git.exe": b"git wrapper",
        f"git/{git_runtime}/bin/git.exe": b"git executable",
        f"git/{git_runtime}/bin/runtime.dll": b"runtime dependency",
        f"git/{git_runtime}/libexec/git-core/git-remote-https.exe": b"HTTPS helper",
        "git/usr/bin/helper.dll": b"git dependency",
        "git/etc/public-config": b"public configuration", "git/LICENSE.txt": b"git license"}
    private = {"node/.npmrc": b"private npm token", "git/etc/gitconfig": b"private host config",
        "git/etc/.git-credentials": b"private credentials",
        f"git/{git_runtime}/etc/gitconfig": b"private runtime config"}
    for name, data in {**public, **private, "git/etc/mtab": b"MSYS host mount-table link"}.items():
        p = host / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    if git_entry == "bin":
        launcher = host / "git/bin/git.exe"
        launcher.parent.mkdir()
        launcher.write_bytes(b"host Git launcher")
    monkeypatch.setattr(tools.shutil, "which", lambda name: str(host / {
        "node.exe": "node/node.exe", "npm.cmd": "node/npm.cmd", "git.exe": f"git/{git_entry}/git.exe"}[name]))
    root = tmp_path / "application"
    payload = tools.developer_payload(root)
    moved = tmp_path / "relocated application"
    for source_path, name, size in payload:
        target = moved / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_path, target)
        assert target.stat().st_size == size
    assert {path.relative_to(moved / "runtime/development-tools").as_posix(): path.read_bytes()
            for path in (moved / "runtime/development-tools").rglob("*") if path.is_file()} == public
    monkeypatch.setattr(tools.shutil, "which", lambda name: pytest.fail("A relocated bundle must not need host discovery"))
    assert len(tools.developer_payload(moved)) == len(public)


def test_missing_npm_dependencies_fail_before_an_incomplete_tool_can_be_exported(tmp_path, monkeypatch):
    node = tmp_path / "node"
    node.mkdir()
    (node / "node.exe").write_bytes(b"public node")
    (node / "npm.cmd").write_bytes(b"public npm")
    monkeypatch.setattr(tools.shutil, "which", lambda name: str(node / name) if name != "git.exe" else None)
    with pytest.raises(tools.DeveloperToolsError, match="npm is incomplete"):
        tools.developer_payload(tmp_path / "application")


def test_unsupported_git_layout_is_not_silently_omitted(tmp_path, monkeypatch):
    git = tmp_path / "git.exe"
    git.write_bytes(b"synthetic standalone git")
    monkeypatch.setattr(tools.shutil, "which", lambda name: str(git) if name == "git.exe" else None)
    with pytest.raises(tools.DeveloperToolsError, match="cannot be copied portably"):
        tools.developer_payload(tmp_path / "application")


@pytest.mark.parametrize("git_runtime", ["mingw64", "ucrt64"])
@pytest.mark.parametrize("bundled", [False, True])
@pytest.mark.parametrize("missing", ["runtime", "license"])
def test_incomplete_git_distributions_still_fail(tmp_path, monkeypatch, git_runtime, bundled, missing):
    root = tmp_path / "application"
    git = root / "runtime/development-tools/git" if bundled else tmp_path / "host git"
    for name in ("cmd/git.exe", f"{git_runtime}/bin/git.exe", "LICENSE.txt"):
        if name == {"runtime": f"{git_runtime}/bin/git.exe", "license": "LICENSE.txt"}[missing]:
            continue
        path = git / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"synthetic public Git file")
    monkeypatch.setattr(tools.shutil, "which", lambda name: str(git / "cmd/git.exe") if name == "git.exe" else None)
    with pytest.raises(tools.DeveloperToolsError, match="bundled Git distribution is incomplete" if bundled
                       else "cannot be copied portably"):
        tools.developer_payload(root)


def test_launcher_exposes_bundled_tools_to_gui_and_skill_commands():
    launcher = (Path(__file__).resolve().parents[1] / "ORSI.cmd").read_text()
    assert launcher.index('runtime\\development-tools\\node') < launcher.index('goto skill')
    assert 'runtime\\development-tools\\git\\cmd' in launcher
    assert launcher.index('runtime\\python\\git\\cmd') < launcher.index('runtime\\development-tools\\git\\cmd')
    assert 'runtime\\python;%ORSI_ROOT%' in launcher


def test_owned_workers_prefer_relocated_git_and_ignore_vendor_system_configuration(tmp_path, monkeypatch):
    original = tmp_path / "Original installation"
    managed = original / "runtime/python/git/cmd/git.exe"
    legacy = original / "runtime/development-tools/git/cmd/git.exe"
    desktop = original / "runtime/python/python.exe"
    for path in (managed, legacy, desktop):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"public fixture")
    root = original.rename(tmp_path / "Relocated élève")
    monkeypatch.setattr(git_runtime, "_APPLICATION_ROOT", root)
    monkeypatch.setattr(verification, "_APPLICATION_ROOT", root)
    host = str(tmp_path / "system-only path")
    monkeypatch.setenv("PATH", host)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", "must-not-be-inherited")
    environment = verification.worker_environment()
    desktop = root / "runtime/python/python.exe"
    assert environment["PATH"].split(os.pathsep) == [str(desktop.parent), str(root / "runtime/python/git/cmd"), host]
    assert environment["GIT_CONFIG_NOSYSTEM"] == "1" and "GIT_CONFIG_SYSTEM" not in environment
    assert os.environ["PATH"] == host
    assert verification.project_command("Python.exe", ["--version"]) == ([str(desktop), "--version"], (desktop,))
    developer = root / "runtime/development-tools/python/python.exe"
    developer.parent.mkdir()
    developer.write_bytes(b"developer Python fixture")
    assert verification.project_command("python", [])[1] == (developer,)
    assert verification._bundled_python(desktop=True) == desktop
    (root / "runtime/python/git/cmd/git.exe").unlink()
    assert verification.worker_environment()["PATH"].split(os.pathsep)[:2] == [
        str(developer.parent), str(root / "runtime/development-tools/git/cmd")]


def test_developer_export_reuses_the_managed_git_bundle(tmp_path, monkeypatch):
    root = tmp_path / "Installation"
    root_git = root / "runtime/python/git"
    for path in (*git_runtime.MINGIT_FILES, Path("etc/gitconfig")):
        target = root_git / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"public asset")
    def which(name):
        assert name != "git.exe"
        return None
    monkeypatch.setattr(tools.shutil, "which", which)
    copied = {name for _, name, _ in tools.developer_payload(root)}
    assert copied == {f"runtime/development-tools/git/{path.as_posix()}" for path in git_runtime.MINGIT_FILES}


@pytest.mark.parametrize("tool,files", [("npm", ["node/node.exe", "node/npm.cmd"]),
                                      ("Git", ["git/cmd/git.exe"])])
def test_incomplete_existing_bundles_cannot_hide_missing_dependencies(tmp_path, monkeypatch, tool, files):
    for name in files:
        path = tmp_path / "runtime/development-tools" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"synthetic public executable")
    monkeypatch.setattr(tools.shutil, "which", lambda name: None)
    with pytest.raises(tools.DeveloperToolsError, match=tool):
        tools.developer_payload(tmp_path)
