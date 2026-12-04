"""Pilot export must preserve private development data and detect tampering."""
import json
from pathlib import Path
import shutil
import subprocess
import zipfile

import pytest

from app.runtime.git_runtime import MINGIT_FILES
from tools.assemble_portable_pilot import PUBLIC_FILES, PYTHON_PATHS, STANDALONE_PATHS, assemble, verify_payload


@pytest.fixture
def inputs(tmp_path):
    source, runtime = tmp_path / "source", tmp_path / "fresh-runtime"
    source.mkdir()
    for name in (*PUBLIC_FILES, "app/main.py"):
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("public fixture\n")
    icon = source / "app/ui/assets/orsi.ico"
    icon.parent.mkdir(parents=True)
    icon.write_bytes((Path(__file__).resolve().parents[1] / "app/ui/assets/orsi.ico").read_bytes())
    shutil.copytree(Path(__file__).resolve().parents[1] / "app/ui/assets/themes",
                    source / "app/ui/assets/themes")
    translations = source / "app/ui/translations"
    translations.mkdir()
    for name in ("hu.ts", "hu.qm", "nn.ts", "nn.qm"):
        (translations / name).write_bytes((Path(__file__).resolve().parents[1] / "app/ui/translations" / name).read_bytes())
    directory = source / "app/conversation/personalities"
    directory.mkdir(parents=True)
    for personality in (Path(__file__).resolve().parents[1] / "app/conversation/personalities").glob("*.md"):
        (directory / personality.name).write_bytes(personality.read_bytes())
    (directory / "friendly.md").write_text("---\nname: Friendly\n---\nSpeak warmly.")
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    subprocess.run(["git", "-C", str(source), "config", "core.autocrlf", "false"], check=True)
    subprocess.run(["git", "-C", str(source), "add", "."], check=True)
    subprocess.run(["git", "-C", str(source), "-c", "user.name=Package fixture",
        "-c", "user.email=fixture@example.invalid", "commit", "-qm", "Public fixture"], check=True)
    python = runtime / "python"
    python.mkdir(parents=True)
    for name in ("python.exe", "pythonw.exe", "python312.dll", "python312.zip"):
        (python / name).write_bytes(b"synthetic runtime")
    (python / "python312._pth").write_text("\n".join(PYTHON_PATHS) + "\n")
    (runtime / "READY.txt").write_text("Inference backend: cloud\n")
    license = python / "Lib/site-packages/demo-1.0.dist-info/licenses/LICENSE"
    license.parent.mkdir(parents=True)
    license.write_text("Public vendor license\n")
    return source, runtime, source / "dist" / "Cloud pilot"


def test_export_uses_committed_public_files_and_never_copies_instance_data(inputs):
    source, runtime, destination = inputs
    private = b"synthetic private development data"
    for name in ("state/selection.json", "profiles/existing/private.bin", ".env", "app/untracked.py"):
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(private)
    (source / "config/cloud.json").write_bytes(private)
    for name in ("Scripts/pip.exe", "Lib/site-packages/__pycache__/cache.pyc"):
        path = runtime / "python" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(private)

    result = assemble(source, runtime, destination)

    assert result["passed"] and result["fresh_instance_state"]
    assert verify_payload(destination)["passed"]
    assert (destination / "config/cloud.json").read_text() == "public fixture\n"
    assert not list((destination / "state").iterdir()) and not list((destination / "models").iterdir())
    assert not (destination / "profiles").exists()
    assert not (destination / ".git").exists() and not (destination / "tests").exists()
    assert (destination / "runtime/python/Lib/site-packages/demo-1.0.dist-info/licenses/LICENSE").exists()
    assert (destination / "app/ui/assets/orsi.ico").read_bytes() == (source / "app/ui/assets/orsi.ico").read_bytes()
    for name in ("hu.ts", "hu.qm", "nn.ts", "nn.qm"):
        assert (destination / "app/ui/translations" / name).read_bytes() == (source / "app/ui/translations" / name).read_bytes()
    conformist = destination / "app/ui/assets/themes/conformist"
    assert json.loads((conformist / "theme.json").read_text())["name"] == "Conformist"
    assert (conformist / "fonts/DMSans.ttf").read_bytes() == (source / "app/ui/assets/themes/conformist/fonts/DMSans.ttf").read_bytes()
    assert "SIL OPEN FONT LICENSE" in (conformist / "fonts/OFL-DM-Sans.txt").read_text()
    assert "ISC License" in (conformist / "icons/LICENSE-Lucide.txt").read_text()
    cyber = destination / "app/ui/assets/themes/2077"
    assert json.loads((cyber / "theme.json").read_text())["name"] == "2077"
    for name in ("background.png", "fonts/Saira.ttf"):
        assert (cyber / name).read_bytes() == (source / "app/ui/assets/themes/2077" / name).read_bytes()
    assert "SIL OPEN FONT LICENSE" in (cyber / "fonts/OFL-Saira.txt").read_text()
    # Git archive can apply the host's text line endings; the entire guidance is preserved.
    assert (destination / "app/conversation/personalities/choom.md").read_text(encoding="utf-8") == (
        source / "app/conversation/personalities/choom.md").read_text(encoding="utf-8")
    from app.conversation.personality import discover_personalities
    assert {p.id for p in discover_personalities(destination / "app/conversation/personalities")} == {"orsi-default", "original", "choom", "friendly"}
    assert (destination / "Create shortcut.cmd").is_file() and (destination / "tools/create_shortcut.ps1").is_file()
    with zipfile.ZipFile(result["archive"]) as archive:
        assert destination.name + "/state/" in archive.namelist()
        assert destination.name + "/models/" in archive.namelist()
        assert all(private not in archive.read(name) for name in archive.namelist())
        manifest = json.loads(archive.read(destination.name + "/PACKAGE_MANIFEST.json"))
        assert manifest["source_commit"] == result["source_commit"]
    assert (source / "state/selection.json").read_bytes() == private
    assert (source / "profiles/existing/private.bin").read_bytes() == private
    assert (source / "config/cloud.json").read_bytes() == private
    checksum = Path(result["archive"] + ".sha256").read_text()
    assert checksum == result["archive_sha256"] + "  " + Path(result["archive"]).name + "\n"


def test_existing_output_is_preserved(inputs):
    source, runtime, destination = inputs
    destination.mkdir(parents=True)
    (destination / "keep.txt").write_text("Keep existing output")
    with pytest.raises(FileExistsError, match="preserved"):
        assemble(source, runtime, destination)
    assert (destination / "keep.txt").read_text() == "Keep existing output"
    assert not destination.with_suffix(".zip").exists()


@pytest.mark.parametrize("missing_helper", [None, "winldd", "git_remote_https"])
def test_prebuilt_zip_keeps_the_standalone_preview_browser(inputs, missing_helper):
    source, runtime, destination = inputs
    python = runtime / "python"
    (runtime / "READY.txt").unlink()
    (python / "python312.zip").unlink()
    (python / "python312._pth").write_text("\n".join(STANDALONE_PATHS) + "\n")
    registry = "Lib/site-packages/playwright/driver/package/browsers.json"
    browsers = {"chromium-headless-shell": "1243", "ffmpeg": "1011", "winldd": "1007"}
    artifacts = {
        "playwright-browsers/chromium_headless_shell-1243/chrome-headless-shell-win64/chrome-headless-shell.exe": b"shell",
        "playwright-browsers/chromium_headless_shell-1243/chrome-headless-shell-win64/LICENSE.headless_shell": b"license",
        "playwright-browsers/ffmpeg-1011/ffmpeg-win64.exe": b"ffmpeg",
        "playwright-browsers/winldd-1007/PrintDeps.exe": b"helper",
        **{f"git/{path.as_posix()}": b"MinGit public file" for path in MINGIT_FILES},
    }
    for path, data in {**artifacts, "Lib/os.py": b"stdlib", "DLLs/_ssl.pyd": b"ssl",
                       registry: json.dumps({"browsers": [{"name": name, "revision": revision}
                           for name, revision in browsers.items()]}).encode(),
                       ".orsi-ready.json": b'{"backend":"cloud"}',
                       "playwright-browsers/chromium_headless_shell-1243/DEPENDENCIES_VALIDATED": b"",
                       "playwright-browsers/chromium_headless_shell-1243/chrome-headless-shell-win64/debug.log": b"browser diagnostics",
                       "playwright-browsers/.links/private-installation": b"private fixture"}.items():
        target = python / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    (runtime / ".bootstrap").mkdir()
    (runtime / ".bootstrap/install.log").write_text("private fixture")
    if missing_helper is not None:
        missing, message = {
            "winldd": ("playwright-browsers/winldd-1007/PrintDeps.exe", "missing winldd"),
            "git_remote_https": ("git/ucrt64/bin/git-remote-https.exe", "portable Git runtime is missing"),
        }[missing_helper]
        (python / missing).unlink()
        with pytest.raises(ValueError, match=message):
            assemble(source, runtime, destination)
        assert not destination.exists()
        return

    result = assemble(source, runtime, destination)
    with zipfile.ZipFile(result["archive"]) as archive:
        prefix = destination.name + "/runtime/"
        for path, data in artifacts.items():
            assert archive.read(prefix + "python/" + path) == data
        assert archive.read(prefix + "READY.txt").strip() == b"Inference backend: cloud"
        assert not any(name.endswith(("DEPENDENCIES_VALIDATED", ".orsi-ready.json", "install.log", "debug.log", "private-installation"))
                       for name in archive.namelist())


@pytest.mark.parametrize("problem", ["import_path", "backend", "missing_python", "extra_state"])
def test_invalid_runtime_fails_before_creating_output(inputs, problem):
    source, runtime, destination = inputs
    if problem == "import_path":
        (runtime / "python/python312._pth").write_text("C:\\synthetic-development-path\nimport site\n")
    elif problem == "backend":
        (runtime / "READY.txt").write_text("Inference backend: cuda\n")
    elif problem == "missing_python":
        (runtime / "python/pythonw.exe").unlink()
    else:
        (runtime / "state").mkdir()
    with pytest.raises(ValueError):
        assemble(source, runtime, destination)
    assert not destination.exists() and not destination.with_suffix(".zip").exists()


@pytest.mark.parametrize("change", ["payload", "state", "profile"])
def test_payload_verification_rejects_tampering_or_personal_data(inputs, change):
    source, runtime, destination = inputs
    assemble(source, runtime, destination)
    if change == "payload":
        (destination / "ORSI.cmd").write_text("changed launcher")
    elif change == "state":
        (destination / "state/selection.json").write_text("unexpected instance state")
    else:
        (destination / "profiles").mkdir()
    with pytest.raises(ValueError):
        verify_payload(destination)
