"""Verify and seal the application-local Windows Python directory."""

import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import stat
import subprocess
import sys


INVENTORY = ".orsi-inventory.json"
MARKER = ".orsi-ready.json"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def runtime_files(runtime):
    """Inspect regular files without following junctions or symbolic links."""
    for folder, directories, filenames in os.walk(runtime, onerror=raise_walk_error):
        parent = Path(folder)
        for name in (*directories, *filenames):
            entry = parent / name
            info = entry.lstat()
            if info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                raise ValueError(f"Unexpected runtime link {entry.relative_to(runtime)}")
            relative = entry.relative_to(runtime)
            if not stat.S_ISREG(info.st_mode):
                continue
            if (len(relative.parts) == 3 and relative.parts[0] == "playwright-browsers"
                    and name == "DEPENDENCIES_VALIDATED" and not info.st_size):
                continue  # Playwright refreshes its per-host validation marker on launch.
            if (len(relative.parts) == 4 and
                    relative.match("playwright-browsers/chromium_headless_shell-*/chrome-headless-shell-win64/debug.log")):
                continue  # Windows Chromium can log beside the executable.
            if name not in {INVENTORY, MARKER} and entry.suffix != ".pyc":
                yield relative.as_posix(), entry, info


def raise_walk_error(error):
    raise error


def check(runtime):
    # The PowerShell launcher checks the manifest hash before starting Python.
    expected = json.loads((runtime / INVENTORY).read_text(encoding="utf-8"))
    for name, path, info in runtime_files(runtime):
        entry = expected.pop(name, None)
        if entry is None:
            raise ValueError(f"Unexpected runtime file {name}")
        size, modified, checksum = entry
        if size != info.st_size or (modified != info.st_mtime_ns and digest(path) != checksum):
            raise ValueError(f"Changed runtime file {name}")
    if expected:
        raise ValueError(f"Missing runtime file {next(iter(expected))}")


def verify_browser(runtime):
    from app.runtime.browser_runtime import (BROWSER_BUNDLE, BROWSER_REGISTRY, WINDOWS_EXECUTABLES,
                                             browser_executable, browser_revisions)
    from app.runtime.inspection_worker import load_bundled_browser_msvc

    _msvc = load_bundled_browser_msvc(runtime, required=True)
    from playwright.sync_api import sync_playwright

    directory = runtime / BROWSER_BUNDLE
    revisions = browser_revisions(runtime / BROWSER_REGISTRY)
    for name in WINDOWS_EXECUTABLES:
        if name not in revisions or not browser_executable(directory, name, revisions[name]).is_file():
            raise RuntimeError(f"The portable Playwright browser is missing {name}.")
    os.environ.pop("PLAYWRIGHT_NODEJS_PATH", None)
    os.environ.pop("PLAYWRIGHT_SKIP_VALIDATE_HOST_REQUIREMENTS", None)
    os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(directory)
    with sync_playwright() as driver:
        browser = driver.chromium.launch(headless=True, timeout=15_000)
        try:
            page = browser.new_page(viewport={"width": 320, "height": 240})
            page.set_content("<title>O.R.S.I. preview</title><p>Portable preview</p>", timeout=5_000)
            if page.title() != "O.R.S.I. preview" or not page.screenshot(timeout=5_000).startswith(b"\x89PNG\r\n\x1a\n"):
                raise RuntimeError("The portable browser did not render the verification page.")
        finally:
            browser.close()


def verify_git(runtime):
    from app.runtime.git_runtime import GIT_BUNDLE, GIT_LAUNCHER, MINGIT_FILES
    from app.runtime.process_environment import SYSTEM, process_environment

    git = runtime / GIT_BUNDLE
    for path in MINGIT_FILES:
        if not (git / path).is_file():
            raise RuntimeError(f"The portable Git runtime is missing {path.as_posix()}.")
    env = process_environment(SYSTEM | {"temp", "tmp"})
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_SYSTEM=os.devnull)
    result = subprocess.run([str(git / GIT_LAUNCHER), "--exec-path"], cwd=runtime, env=env,
                            capture_output=True, check=True, encoding="utf-8", timeout=15)
    helpers = Path(result.stdout.strip())
    if not helpers.is_absolute() or not helpers.resolve().is_relative_to(git) or not helpers.is_dir():
        raise RuntimeError("Portable Git did not resolve its application-local helper directory.")


def verify(root, runtime, wheel, backend):
    if sys.version_info[:3] != (3, 12, 16) or Path(sys.prefix).resolve() != runtime:
        raise RuntimeError("The installed Python identity differs from the public runtime pin.")
    sys.path.insert(0, str(root))
    from tools.install_voice_runtime import install
    from tools.verify_mcp_runtime import verify as verify_mcp
    from tools.verify_openai_runtime import verify as verify_sdk
    from tools.verify_voice_runtime import main as verify_voice
    from tools.verify_web_runtime import verify_web_runtime

    install(wheel, python_root=runtime)
    verify_voice(runtime)
    verify_mcp(root, python_root=runtime)
    verify_sdk(root)
    verify_web_runtime(root)
    verify_git(runtime)

    from PySide6.QtCore import QLibraryInfo
    from PySide6.QtWidgets import QApplication

    plugin_root = Path(QLibraryInfo.path(QLibraryInfo.LibraryPath.PluginsPath)).resolve()
    if not plugin_root.is_relative_to(runtime) or not (plugin_root / "platforms/qwindows.dll").is_file():
        raise RuntimeError("The application-local Qt Windows platform plugin is missing.")
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    application = QApplication([])
    from app.ui.profile_application import ProfileApplication
    from app.ui.main_window import MainWindow

    if not all((application, ProfileApplication, MainWindow)):
        raise RuntimeError("Desktop dependencies could not be loaded.")
    if backend != "cloud":
        from app.inference.llama_backend import _configure_portable_cuda_dlls

        _configure_portable_cuda_dlls()
        from llama_cpp import llama_cpp

        print(f"Local inference GPU offload: {llama_cpp.llama_supports_gpu_offload()}")
    print("Verified local Qt, Vosk, MCP, cloud SDK, encrypted storage, web dependencies and portable Git.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "browser", "seal", "check"))
    parser.add_argument("runtime", type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--voice-wheel", type=Path)
    parser.add_argument("--backend", choices=("cloud", "cpu", "cuda"), default="cloud")
    args = parser.parse_args()
    runtime = args.runtime.resolve(strict=True)
    if args.action == "check":
        check(runtime)
    elif args.action == "browser":
        sys.path.insert(0, str(args.root.resolve(strict=True)))
        verify_browser(runtime)
        print("Verified the portable preview browser.")
    elif args.action == "seal":
        inventory = {name: (info.st_size, info.st_mtime_ns, digest(path))
                     for name, path, info in runtime_files(runtime)}
        (runtime / INVENTORY).write_text(json.dumps(inventory, separators=(",", ":")), encoding="utf-8")
    else:
        verify(args.root.resolve(strict=True), runtime, args.voice_wheel, args.backend)


if __name__ == "__main__":
    main()
