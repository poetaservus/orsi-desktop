"""Portable browser selection, startup diagnostics and real viewport evidence."""

from contextlib import contextmanager
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
from threading import Thread
from types import ModuleType, SimpleNamespace

import pytest

from app.capabilities import project_verification as verification
from app.capabilities.project_verification import inspection_browser_directory
from app.capabilities.shell_run import ShellRunCapability
from app.runtime import inspection_worker
from app.runtime.browser_runtime import (BROWSER_BUNDLE, BROWSER_REGISTRY, HEADLESS_SHELL,
                                         browser_executable)
from app.vault.profiles import ProfileManager
from app.vault.session import PersonalPath
from tests.test_filesystem_read_text import context


_CHECK_WORKER_MSVC = """
from contextlib import redirect_stdout
from ctypes import WinDLL, create_unicode_buffer, wintypes
from io import StringIO
from pathlib import Path
import os
import runpy
import sys

worker, spec, expected = sys.argv[1:]
kernel = WinDLL('kernel32')
module_handle = kernel.GetModuleHandleW
module_handle.argtypes, module_handle.restype = (wintypes.LPCWSTR,), wintypes.HMODULE
module_filename = kernel.GetModuleFileNameW
module_filename.argtypes = (wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD)
module_filename.restype = wintypes.DWORD
assert not module_handle('msvcp140.dll'), 'MSVCP140.dll was loaded before the worker started'

sys.argv[:] = [worker, spec]
with redirect_stdout(StringIO()) as receipt:
    runpy.run_path(worker, run_name='__main__')
module = module_handle('msvcp140.dll')
filename = create_unicode_buffer(32768)
assert module and module_filename(module, filename, len(filename)), 'The worker did not load MSVCP140.dll'
assert Path(filename.value).samefile(expected), f'The worker loaded MSVCP140.dll from {filename.value}'
assert not module_handle(str(Path(os.environ['SystemRoot']) / 'System32/msvcp140.dll'))
print(receipt.getvalue(), end='')
"""


def browser_fixture(root):
    python = root / "runtime/python"
    registry = python / BROWSER_REGISTRY
    registry.parent.mkdir(parents=True)
    registry.write_text(json.dumps({"browsers": [{"name": HEADLESS_SHELL, "revision": "1243"}]}), encoding="utf-8")
    return python / BROWSER_BUNDLE


def put_browser(directory, revision):
    path = browser_executable(directory, HEADLESS_SHELL, revision)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"browser fixture")


def invoke_approved(tool, args, folder):
    parsed = tool.validate_arguments(args)
    ctx = context(folder)
    ctx = replace(ctx, authorized_resource=str(tool.permission_resource(parsed, ctx)),
                  authorized_resource_identity=tool.permission_resource_identity(parsed, ctx))
    result = tool.invoke(args, ctx)
    assert result.success, result.error
    return result


def test_relocated_bundle_wins_over_stale_caches(tmp_path):
    root = tmp_path / "Portable copy with spaces"
    state = tmp_path / "Profile state"
    bundle = browser_fixture(root)
    put_browser(bundle, "1243")
    put_browser(state / "playwright", "1234")
    (root / "runtime/playwright").mkdir()

    relocated = root.rename(tmp_path / "Relocated aperçu")
    assert inspection_browser_directory(state, relocated) == relocated / "runtime/python" / BROWSER_BUNDLE
    assert inspection_browser_directory(PersonalPath(None, "state"), relocated) == relocated / "runtime/python" / BROWSER_BUNDLE


def test_matching_legacy_browser_still_works_and_wrong_revisions_do_not(tmp_path):
    root, state = tmp_path / "app", tmp_path / "profile"
    bundle = browser_fixture(root)
    put_browser(bundle, "1234")
    put_browser(state / "playwright", "1234")
    assert inspection_browser_directory(state, root) is None
    put_browser(state / "playwright", "1243")
    assert inspection_browser_directory(state, root) is None
    legacy = root / "state/playwright"
    put_browser(legacy, "1243")
    assert inspection_browser_directory(state, root) == legacy
    assert inspection_browser_directory(PersonalPath(None, "state"), root) == legacy


def test_installations_without_a_registry_keep_legacy_native_caches(tmp_path):
    root, state = tmp_path / "app", tmp_path / "profile"
    application_cache = root / "runtime/playwright"
    profile_cache = state / "playwright"
    for cache in (application_cache, profile_cache):
        cache.mkdir(parents=True)
    assert inspection_browser_directory(state, root) == profile_cache
    assert inspection_browser_directory(PersonalPath(None, "state"), root) == application_cache


@pytest.mark.parametrize("problem", ["msvc_unavailable", "driver_missing", "executable_missing", "launch_failed"])
def test_browser_startup_failures_return_actionable_receipts_without_starting_preview(monkeypatch, problem):
    class BrowserError(Exception):
        pass

    @contextmanager
    def driver():
        def launch(**_):
            assert problem == "launch_failed"
            raise BrowserError("A private path from Chromium logs")
        yield SimpleNamespace(chromium=SimpleNamespace(launch=launch))

    fake = ModuleType("playwright.sync_api")
    fake.Error, fake.sync_playwright = BrowserError, driver
    def load_msvc(_runtime, *, required):
        assert required
        if problem == "msvc_unavailable":
            raise OSError("A private path from the native loader")

    monkeypatch.setattr(inspection_worker, "load_bundled_browser_msvc", load_msvc)
    monkeypatch.setitem(sys.modules, "playwright.sync_api", None if problem == "driver_missing" else fake)
    monkeypatch.delenv("PLAYWRIGHT_BROWSERS_PATH", raising=False)
    result = inspection_worker.browser_inspection({"require_bundled_msvc": True,
        "browser_directory": "fixture browser" if problem != "executable_missing" else None,
        "url": "http://127.0.0.1:8000/", "server_executable": "must-not-launch.exe"})
    expected = "driver_missing" if problem == "msvc_unavailable" else problem
    assert result["failure_kind"] == f"browser_{expected}"
    assert ("MSVCP140.dll" in result["error"]) == (problem == "msvc_unavailable")
    assert result["verification_status"] == "unavailable"
    assert not result["inspection_complete"] and not result["preview_server_started"]
    assert "ORSI.cmd" in result["error"] and "private path" not in result["error"]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows DLL loading")
def test_required_msvc_does_not_fall_back_to_the_host(tmp_path):
    assert inspection_worker.load_bundled_browser_msvc(tmp_path) is None
    with pytest.raises(OSError):
        inspection_worker.load_bundled_browser_msvc(tmp_path, required=True)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows public runtime")
@pytest.mark.parametrize("shell", ["powershell", "cmd"])
def test_shell_prefers_relocated_python_to_the_store_alias(tmp_path, monkeypatch, shell):
    python = Path(os.environ.get("ORSI_TEST_BROWSER_RUNTIME", sys.prefix)).resolve()
    if not (python / "python312._pth").is_file() or python.parent.name != "runtime":
        pytest.skip("Run the public bootstrap before testing its portable Python.")
    alias = tmp_path / "WindowsApps"
    alias.mkdir()
    (alias / "python.cmd").write_text("@echo off\nexit /b 9009\n", encoding="ascii")
    windows = Path(os.environ["SystemRoot"])
    monkeypatch.setenv("PATH", os.pathsep.join(map(str, (alias, windows / "System32", windows))))
    monkeypatch.setattr(verification, "_APPLICATION_ROOT", python.parents[1])
    args = {"workdir": str(tmp_path), "shell": shell, "command": 'python -I -c "import sys; print(sys.executable)"'}
    output = invoke_approved(ShellRunCapability(), args, tmp_path).output
    assert output["command_succeeded"], output
    assert Path(output["output"].strip()).samefile(python / "python.exe")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows public runtime")
@pytest.mark.parametrize("encrypted", [False, True], ids=["plain", "encrypted"])
def test_public_browser_worker_loads_loopback_page_and_returns_png(tmp_path, monkeypatch, encrypted):
    python = Path(os.environ.get("ORSI_TEST_BROWSER_RUNTIME", sys.prefix)).resolve()
    if not (python / BROWSER_REGISTRY).is_file():
        pytest.skip("Run the public bootstrap before testing its browser runtime.")
    root = python.parents[1]
    monkeypatch.setenv("PATH", "")
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(tmp_path / "missing-browser-cache"))
    monkeypatch.setenv("PLAYWRIGHT_NODEJS_PATH", str(tmp_path / "missing-node.exe"))
    monkeypatch.setenv("PYTHONHOME", str(tmp_path / "wrong-python"))
    monkeypatch.setattr(verification, "_APPLICATION_ROOT", root)
    monkeypatch.setattr(verification, "sys", SimpleNamespace(executable=str(tmp_path / "wrong-python.exe")))
    run_worker = verification.run_worker

    def check_worker_dll(command, **kwargs):
        result = run_worker([*command[:-2], "-c", _CHECK_WORKER_MSVC, *command[-2:],
                             str(python / inspection_worker.BUNDLED_BROWSER_MSVC)], **kwargs)
        assert result["exit_code"] == 0, result["output"]
        return result

    monkeypatch.setattr(verification, "run_worker", check_worker_dll)

    class Page(BaseHTTPRequestHandler):
        def do_GET(self):
            body = (b"<!doctype html><meta charset=utf-8><title>Portable preview</title>"
                    b"<button id='verify' onclick=\"document.querySelector('#status').textContent='Clicked'\">Verify</button>"
                    b"<p id='status'>Ready</p>")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    project = tmp_path / "preview project"
    project.mkdir()
    manager = ProfileManager(tmp_path)
    session = manager.create(tmp_path / "fresh profile", encrypted=encrypted, password=b"synthetic profile passphrase")
    try:
        state = session.storage_path("state")
        assert not (state / "playwright").exists()
        assert inspection_browser_directory(state, root) == python / BROWSER_BUNDLE
        tool = verification.ProjectInspectCapability(state)
        with ThreadingHTTPServer(("127.0.0.1", 0), Page) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}/"
                args = {"kind": "browser", "project_path": str(project), "url": url,
                        "width": 640, "height": 480, "timeout_seconds": 20,
                        "steps": [{"action": "click", "target": "#verify"},
                                  {"action": "text", "target": "#status", "value": "Clicked"}]}
                result = invoke_approved(tool, args, project)
            finally:
                server.shutdown()
                thread.join(5)
    finally:
        manager.lock()
    receipt = result.output
    assert receipt["inspection_complete"] and receipt["owned_processes_released"], receipt
    assert receipt["passed"] and receipt["url"] == url and receipt["title"] == "Portable preview", receipt
    assert [check["passed"] for check in receipt["checks"]] == [True, True]
    png = tool.take_images(result.call_id)[receipt["screenshot_path"]]
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
