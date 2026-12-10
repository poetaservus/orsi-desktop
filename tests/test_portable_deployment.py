"""Deployment preserves the live source and verifies a complete relocatable copy."""
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
from PIL import Image

import app.portable.deployment as deployment
from app.portable.deployment import (DeploymentError, MANIFEST, PROFILE_FOLDER, PUBLIC_FILES,
                                     PYTHON_PATHS, deploy_node, verify_node)
from app.runtime.cancellation import CancellationSource, TaskCancelled
from app.state.storage import JsonStore
from app.settings.personality import PersonalitySettings
from app.settings.response_language import ResponseLanguageSettings
from app.voice.models import ENGLISH_PACK, model_files
from app.vault.profiles import ProfileManager
from app.vault.types import Domain, RecordWrite
from tests.test_vault_controls import PASSWORD

PRIVATE = b"DEPLOYMENT-SYNTHETIC-PRIVATE-c74570"
SECRET = b"DEPLOYMENT-SYNTHETIC-CREDENTIAL-524301"


@pytest.fixture
def source(tmp_path, monkeypatch):
    # Synthetic deployments must not export developer tools from the test host.
    monkeypatch.setattr(deployment, "developer_payload", lambda root, **options: [])
    root = tmp_path / "application"
    root.mkdir()
    for name in (*PUBLIC_FILES, "app/main.py", "app/__init__.py"):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"public application fixture\n")
    (root / "pyproject.toml").write_bytes((Path(__file__).resolve().parents[1] / "pyproject.toml").read_bytes())
    python = root / "runtime/python"
    python.mkdir(parents=True)
    for name in ("python.exe", "pythonw.exe", "python312.dll", "python312.zip"):
        (python / name).write_bytes(b"synthetic runtime")
    (python / "python312._pth").write_text("\n".join(PYTHON_PATHS) + "\n")
    for name in ("Lib/site-packages/vendor/LICENSE", "Lib/site-packages/nvidia/lib.dll",
                 "Lib/site-packages/llama_cpp/__init__.py", "Scripts/pip.exe", "__pycache__/test.pyc"):
        path = python / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"synthetic vendor dependency")
    for name in (".env", "state/unrelated.json", ".git/private", "app/private.json"):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(PRIVATE)
    (root / "models").mkdir()
    icon = root / "app/ui/assets/orsi.ico"
    icon.parent.mkdir(parents=True)
    Image.new("RGBA", (16, 16), (40, 100, 160, 255)).save(icon)
    directory = root / "app/conversation/personalities"
    directory.mkdir(parents=True)
    for personality in (Path(__file__).resolve().parents[1] / "app/conversation/personalities").glob("*.md"):
        (directory / personality.name).write_bytes(personality.read_bytes())
    (directory / "friendly.md").write_text("---\nname: Friendly\n---\nSpeak warmly.")
    return root


@pytest.fixture
def manager(source):
    owner = ProfileManager(source)
    owner.create(source / "profiles/original", password=PASSWORD)
    yield owner
    owner.lock()


def destination(manager):
    return manager.application_root.parent / "portable node"


def preserved(manager):
    return manager.bootstrap.path.read_bytes(), manager.copies.store.path.read_bytes(), manager.locator, manager.session


def assert_preserved(manager, before):
    assert preserved(manager) == before and manager.active
    assert not list(manager.application_root.parent.glob(".orsi-node-*.partial"))


def test_portable_deployment_imports_before_settings():
    root = Path(__file__).resolve().parents[1]
    program = """
import sys
sys.path.insert(0, sys.argv[1])
import app.portable.deployment
from app.settings.paths import PATHS
from app.voice.models import ENGLISH_PACK, model_files

assert model_files(ENGLISH_PACK) == model_files(ENGLISH_PACK, PATHS.models / 'stt')
"""
    result = subprocess.run([sys.executable, "-I", "-B", "-c", program, str(root)],
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr


def test_standalone_python_exports_without_source_install_markers(source):
    python = source / "runtime/python"
    (python / "python312.zip").unlink()
    (python / "python312._pth").write_text("\n".join(deployment.STANDALONE_PYTHON_PATHS) + "\n")
    for name in ("Lib/os.py", "DLLs/_ssl.pyd", ".orsi-ready.json", ".orsi-inventory.json"):
        path = python / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic runtime file")
    names = {name for _, name, _ in deployment._payload(source, include_models=False)}
    assert {"runtime/python/Lib/os.py", "runtime/python/DLLs/_ssl.pyd"} <= names
    assert not any(name.startswith("runtime/python/.orsi-") for name in names)


def test_complete_encrypted_profile_opens_independently_after_relocation(manager):
    root = manager.locator.root
    vault = manager.vault()
    PersonalitySettings(JsonStore(manager.session.storage_path("state/personality_selection_v1.json")),
                        session=manager.session).select("choom")
    ResponseLanguageSettings(JsonStore(manager.session.storage_path("state/response_language_v1.json")),
                             session=manager.session).select("hu")
    writes = [RecordWrite(name, PRIVATE + name.encode()) for name in
              ("state/ui_preferences_v1.json", "skills/package.json", "documents/report.txt",
               "state/conversation_v1/history.json", "setup/custom.json", "images/saved.png")]
    vault.write_batch(writes)
    vault.write_batch([RecordWrite("provider/saved", SECRET)], domain=Domain.CREDENTIAL)
    backup = vault.backup()
    new_password = b"synthetic replacement deployment password"
    vault.change_password(new_password, current_password=PASSWORD)
    before = preserved(manager)
    source_catalog = json.loads(json.dumps(vault._catalog))
    result = deploy_node(manager, destination(manager))
    assert result.copy_registered and result.includes_profile and not result.includes_models
    assert manager.locator == before[2] and manager.session is before[3] and manager.active
    assert manager.bootstrap.path.read_bytes() == before[0]
    assert verify_node(result.destination) == result.files_verified
    assert result.destination / PROFILE_FOLDER in manager.known_roots
    assert all(str(root) not in path.read_text(errors="ignore") for path in
               (result.destination / "state").iterdir())
    for path in result.destination.rglob("*"):
        if path.is_file():
            assert PRIVATE not in path.read_bytes() and SECRET not in path.read_bytes()
    moved = result.destination.with_name("moved node")
    result.destination.rename(moved)
    copied = ProfileManager(moved)
    assert copied.locator.root == moved / PROFILE_FOLDER and copied.encrypted and not copied.active
    copied.unlock(new_password)
    try:
        assert PersonalitySettings(JsonStore(copied.session.storage_path("state/personality_selection_v1.json")),
                                   session=copied.session).current_id == "choom"
        assert ResponseLanguageSettings(JsonStore(copied.session.storage_path("state/response_language_v1.json")),
                                        session=copied.session).current_code == "hu"
        assert (moved / "app/conversation/personalities/choom.md").read_bytes() == (
            manager.application_root / "app/conversation/personalities/choom.md").read_bytes()
        from app.conversation.personality import discover_personalities
        assert {p.id for p in discover_personalities(moved / "app/conversation/personalities")} == {"orsi-default", "original", "choom", "friendly"}
        assert copied.vault()._catalog["backups"] == source_catalog["backups"]
        for domain in Domain:
            assert copied.vault().list_paths(domain=domain) == vault.list_paths(domain=domain)
            for name in vault.list_paths(domain=domain):
                assert copied.vault().read(name, domain=domain) == vault.read(name, domain=domain)
        from app.vault.engine import Vault
        archived = Vault(moved / PROFILE_FOLDER / "backups" / backup.name)
        archived.unlock(PASSWORD)
        try:
            assert archived.read("documents/report.txt") == PRIVATE + b"documents/report.txt"
        finally:
            archived.lock()
        assert manager.active
    finally:
        copied.lock()
    copied.unlock(new_password)
    copied.lock()


def test_plain_profile_keeps_files_skills_and_preferences(source):
    manager = ProfileManager(source)
    manager.create(source / "profiles/plain", encrypted=False)
    JsonStore(manager.session.storage_path("state/ui_preferences_v1.json")).save({"greeting_message": PRIVATE.decode()})
    PersonalitySettings(JsonStore(manager.session.storage_path("state/personality_selection_v1.json")),
                        session=manager.session).select("choom")
    for name in ("skills/example/SKILL.md", "documents/report.txt", "documents/.lease"):
        path = manager.session.storage_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(PRIVATE)
    try:
        result = deploy_node(manager, destination(manager))
        copied = ProfileManager(result.destination)
        copied.unlock()
        try:
            assert copied.session.storage_path("documents/report.txt").read_bytes() == PRIVATE
            assert copied.session.storage_path("documents/.lease").read_bytes() == PRIVATE
            assert copied.session.storage_path("skills/example/SKILL.md").read_bytes() == PRIVATE
            assert JsonStore(copied.session.storage_path("state/ui_preferences_v1.json")).load()["greeting_message"] == PRIVATE.decode()
            assert PersonalitySettings(JsonStore(copied.session.storage_path("state/personality_selection_v1.json")),
                                       session=copied.session).current_id == "choom"
            assert not copied.encrypted and manager.active
        finally:
            copied.lock()
    finally:
        manager.lock()


@pytest.mark.parametrize("location", ["host", "developer", "managed"])
def test_git_host_mount_table_is_excluded_from_protected_deployment(manager, monkeypatch, location):
    import ctypes
    import os
    import app.portable.developer_tools as tools

    from app.portable.developer_python import REQUIRED

    tools_root = manager.application_root / "runtime/development-tools"
    python_payload = [f"python/{name}" for name in REQUIRED] + [
        "virtualenv/virtualenv/__main__.py", "virtualenv/distlib/__init__.py",
        "virtualenv/filelock/__init__.py", "virtualenv/platformdirs/__init__.py",
        "virtualenv/virtualenv/seed/wheels/embed/pip-25.1.1-py3-none-any.whl",
    ]
    for name in python_payload:
        path = tools_root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"public Python fixture")

    git = {
        "host": manager.application_root.parent / "host Git",
        "developer": tools_root / "git",
        "managed": manager.application_root / "runtime/python/git",
    }[location]
    public = {"cmd/git.exe": b"public launcher", "ucrt64/bin/git.exe": b"public runtime",
              "ucrt64/bin/dependency.dll": b"public DLL", "usr/bin/sh.exe": b"public shell",
              "etc/public-config": b"public configuration", "LICENSE.txt": b"public license"}
    for name, data in {**public, "etc/mtab": b"!<symlink>host mount-table fixture"}.items():
        path = git / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    mtab = git / "etc/mtab"
    if os.name == "nt":
        assert ctypes.windll.kernel32.SetFileAttributesW(str(mtab), 0x4)
    try:
        monkeypatch.setattr(tools.shutil, "which",
                            lambda name: str(git / "cmd/git.exe") if location == "host" and name == "git.exe" else None)
        monkeypatch.setattr(deployment, "developer_payload", tools.developer_payload)
        before = preserved(manager)
        result = deploy_node(manager, destination(manager))
        assert all((result.destination / "runtime/development-tools" / name).is_file() for name in python_payload)
        copied_git = result.destination / "runtime/development-tools/git"
        assert not (result.destination / "runtime/python/git").exists()
        assert {path.relative_to(copied_git).as_posix(): path.read_bytes()
                for path in copied_git.rglob("*") if path.is_file()} == public
        assert verify_node(result.destination) == result.files_verified
        assert mtab.read_bytes() == b"!<symlink>host mount-table fixture"
        if os.name == "nt":
            assert mtab.stat().st_file_attributes & 0x4
        assert manager.bootstrap.path.read_bytes() == before[0]
        assert manager.locator == before[2] and manager.session is before[3] and manager.active
        assert result.destination / PROFILE_FOLDER in manager.known_roots
        assert not list(manager.application_root.parent.glob(".orsi-node-*.partial"))
    finally:
        if os.name == "nt":
            assert ctypes.windll.kernel32.SetFileAttributesW(str(mtab), 0x80)


@pytest.mark.parametrize("models", [False, True])
def test_fresh_node_has_no_profile_or_instance_state(manager, models):
    if models:
        for name in ("models/model.gguf", "models/mmproj-model.gguf", "runtime/llama-server/llama-server.exe", "runtime/llama-server/ggml.dll", "runtime/llama-server/LICENSE"):
            path = manager.application_root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"synthetic local inference resource")
    before = preserved(manager)
    result = deploy_node(manager, destination(manager), include_profile=False, include_models=models)
    assert not result.includes_profile and result.includes_models == models
    assert not (result.destination / "profiles").exists() and not list((result.destination / "state").iterdir())
    assert not (result.destination / ".git").exists() and not (result.destination / ".env").exists()
    assert not (result.destination / "app/private.json").exists()
    assert not (result.destination / "runtime/python/Scripts").exists()
    assert (result.destination / "runtime/python/Lib/site-packages/vendor/LICENSE").exists()
    assert (result.destination / "app/ui/assets/orsi.ico").read_bytes() == (manager.application_root / "app/ui/assets/orsi.ico").read_bytes()
    assert (result.destination / "app/conversation/personalities/choom.md").read_bytes() == (
        manager.application_root / "app/conversation/personalities/choom.md").read_bytes()
    assert (result.destination / "models/model.gguf").exists() == models
    assert (result.destination / "models/mmproj-model.gguf").exists() == models
    assert (result.destination / "runtime/llama-server/ggml.dll").exists() == models
    assert (result.destination / "runtime/llama-server/LICENSE").exists() == models
    assert (result.destination / "runtime/python/Lib/site-packages/nvidia").exists() == models
    assert (result.destination / "runtime/python/Lib/site-packages/llama_cpp").exists() == models
    assert all(PRIVATE not in path.read_bytes() for path in result.destination.rglob("*") if path.is_file())
    assert_preserved(manager, before)


@pytest.mark.parametrize("include_profile", [False, True])
def test_workspace_projects_travel_only_when_including_current_profile(manager, include_profile):
    workspace = manager.application_root / "workspace"
    for name in ("rich/README.md", "rich/.git/HEAD", "orsi_demo.py", ".venv/pyvenv.cfg"):
        path = workspace / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(PRIVATE)
    result = deploy_node(manager, destination(manager), include_profile=include_profile)
    copied = result.destination / "workspace"
    assert copied.is_dir()
    assert bool(list(copied.rglob("*"))) is include_profile
    if include_profile:
        assert (copied / "rich/.git/HEAD").read_bytes() == PRIVATE
        assert (copied / "orsi_demo.py").read_bytes() == PRIVATE
    assert (workspace / "orsi_demo.py").read_bytes() == PRIVATE
    assert verify_node(result.destination) == result.files_verified


@pytest.mark.parametrize("location", ["state", "runtime", "bundle"])
def test_browser_inspection_assets_are_portable_without_private_cache_state(manager, location):
    from app.capabilities.project_verification import inspection_browser_directory
    root = manager.application_root
    registry = root / "runtime/python/Lib/site-packages/playwright/driver/package/browsers.json"
    registry.parent.mkdir(parents=True)
    registry.write_text(json.dumps({"browsers": [
        {"name": "chromium-headless-shell", "revision": "1243"},
        {"name": "ffmpeg", "revision": "1011"}, {"name": "winldd", "revision": "1007"}]}))
    cache = root / "runtime/python/playwright-browsers" if location == "bundle" else root / location / "playwright"
    resources = {"chromium_headless_shell-1243/chrome-headless-shell-win64/chrome-headless-shell.exe": b"public browser",
                 "chromium_headless_shell-1243/chrome-headless-shell-win64/LICENSE": b"public license",
                 "ffmpeg-1011/ffmpeg-win64.exe": b"public codec", "winldd-1007/PrintDeps.exe": b"public helper"}
    for name, data in {**resources, ".links/private-path": PRIVATE,
                       "chromium_headless_shell-1243/DEPENDENCIES_VALIDATED": b"",
                       "chromium_headless_shell-1243/chrome-headless-shell-win64/debug.log": b"browser diagnostics",
                       "chromium_headless_shell-1/old.exe": PRIVATE}.items():
        path = cache / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    before = preserved(manager)
    result = deploy_node(manager, destination(manager), include_profile=False)
    relocated = result.destination.with_name("relocated browser node")
    result.destination.rename(relocated)
    assert verify_node(relocated) == result.files_verified
    assert not list((relocated / "state").iterdir())
    browser = inspection_browser_directory(relocated / "state", relocated)
    assert browser == relocated / "runtime/playwright"
    assert not (relocated / "runtime/python/playwright-browsers").exists()
    assert {path.relative_to(browser).as_posix(): path.read_bytes() for path in browser.rglob("*") if path.is_file()} == resources
    assert all(PRIVATE not in path.read_bytes() for path in relocated.rglob("*") if path.is_file())
    assert_preserved(manager, before)


@pytest.mark.parametrize("revision", ["1243", "../../private"])
def test_missing_or_invalid_browser_blocks_incomplete_deployment(manager, revision):
    registry = manager.application_root / "runtime/python/Lib/site-packages/playwright/driver/package/browsers.json"
    registry.parent.mkdir(parents=True)
    registry.write_text(json.dumps({"browsers": [{"name": "chromium-headless-shell", "revision": revision}]}))
    before = preserved(manager)
    with pytest.raises(DeploymentError, match="Playwright"):
        deploy_node(manager, destination(manager), include_profile=False)
    assert not destination(manager).exists()
    assert_preserved(manager, before)


def test_complete_public_resources_skills_and_source_fingerprint_survive_relocation(manager):
    root = manager.application_root
    additions = {"app/ui/assets/themes/example/theme.json": b'{"id":"example"}',
        "app/ui/translations/nl.qm": b"synthetic compiled catalog", "app/ui/translations/nl.ts": b"source catalog",
        "app/ui/assets/themes/example/custom.data": b"public asset with new extension",
        "skills/example/SKILL.md": b"synthetic public skill", "skills/example/references/read.md": b"public reference"}
    for path in model_files(ENGLISH_PACK, root / "models/stt").values():
        additions[path.relative_to(root).as_posix()] = b"synthetic public speech pack file"
    for name, value in additions.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value)
    before = preserved(manager)
    result = deploy_node(manager, destination(manager), include_profile=False)
    moved = result.destination.with_name("relocated complete node")
    result.destination.rename(moved)
    manifest = json.loads((moved / MANIFEST).read_text())
    assert manifest["schema_version"] == 2 and manifest["source_kind"] == "working-files"
    expected = {entry["path"]: entry for entry in manifest["source_files"]}
    assert set(additions) <= expected.keys()
    assert len(manifest["source_payload_sha256"]) == 64
    assert all((moved / name).read_bytes() == data for name, data in additions.items())
    assert verify_node(moved) == result.files_verified
    assert not (moved / "app/private.json").exists()
    assert_preserved(manager, before)


def test_real_application_resource_inventory_is_complete():
    root = Path(__file__).resolve().parents[1]
    planned = {name for _, name, _ in deployment._application_payload(root)}
    required = {p.relative_to(root).as_posix() for folder in
        ("app/ui/assets", "app/ui/translations", "app/conversation/personalities")
        for p in (root / folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts
        and p.suffix not in {".pyc", ".pyo"}}
    assert required <= planned
    assert all(p.relative_to(root).as_posix() in planned for p in (root / "app").rglob("*.py")
               if "__pycache__" not in p.parts)


@pytest.mark.parametrize("rewrite_source_inventory", [False, True])
def test_self_consistent_incomplete_manifest_cannot_publish(manager, monkeypatch, rewrite_source_inventory):
    root = manager.application_root
    theme = root / "app/ui/assets/themes/example/theme.json"
    theme.parent.mkdir(parents=True)
    theme.write_text('{"id":"example"}')
    verify = deployment.verify_node
    def omit(staging, **kwargs):
        name = theme.relative_to(root).as_posix()
        (staging / name).unlink()
        manifest = json.loads((staging / MANIFEST).read_text())
        manifest["files"] = [entry for entry in manifest["files"] if entry["path"] != name]
        if rewrite_source_inventory:
            manifest["source_files"] = [entry for entry in manifest["source_files"] if entry["path"] != name]
            manifest["source_payload_sha256"] = deployment._inventory_digest(manifest["source_files"])
        (staging / MANIFEST).write_text(json.dumps(manifest))
        return verify(staging, **kwargs)
    monkeypatch.setattr(deployment, "verify_node", omit)
    with pytest.raises(DeploymentError, match="complete source payload"):
        deploy_node(manager, destination(manager), include_profile=False)
    assert not destination(manager).exists()
    assert not list(root.parent.glob(".orsi-node-*.partial"))


@pytest.mark.parametrize("change", ["replace", "add"])
def test_source_change_during_copy_cannot_publish_mixed_node(manager, change):
    changed = []
    def mutate(value, phase):
        if phase == "Copying node…" and not changed:
            changed.append(True)
            path = manager.application_root / ("app/main.py" if change == "replace" else "app/new.py")
            path.write_bytes(b"changed during export")
    with pytest.raises(DeploymentError, match="Application files changed"):
        deploy_node(manager, destination(manager), include_profile=False, progress=mutate)
    assert changed and not destination(manager).exists()
    assert not list(manager.application_root.parent.glob(".orsi-node-*.partial"))


def test_installed_local_capabilities_are_included_by_default(manager):
    for name in ("models/model.gguf", "runtime/llama-server/llama-server.exe"):
        path = manager.application_root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"public local runtime fixture")
    result = deploy_node(manager, destination(manager), include_profile=False)
    assert result.includes_models
    assert (result.destination / "models/model.gguf").read_bytes() == b"public local runtime fixture"
    assert (result.destination / "runtime/python/Lib/site-packages/nvidia/lib.dll").is_file()


@pytest.mark.parametrize("problem", ["existing", "inside_profile", "aliased_profile", "inside_install", "registered_copy", "missing_parent", "invalid_runtime", "missing_application", "missing_models", "full_drive"])
def test_invalid_destination_or_inputs_preserve_source(manager, monkeypatch, problem):
    target = destination(manager)
    options = {}
    if problem == "existing":
        target.mkdir()
        (target / "preserve.txt").write_bytes(PRIVATE)
    elif problem == "inside_profile":
        target = manager.locator.root / "node"
    elif problem == "aliased_profile":
        outside = manager.application_root.parent / "outside"
        outside.mkdir()
        target = outside / ".." / manager.application_root.name / "profiles/original/node"
    elif problem == "inside_install":
        target = manager.application_root / "new-node"
    elif problem == "registered_copy":
        manager.known_roots.add(target / PROFILE_FOLDER)
    elif problem == "missing_parent":
        target = target / "missing-parent/node"
    elif problem == "invalid_runtime":
        (manager.application_root / "runtime/python/python312._pth").write_text("C:\\nonportable\\path")
    elif problem == "missing_application":
        (manager.application_root / "app/main.py").unlink()
    elif problem == "missing_models":
        options["include_models"] = True
    elif problem == "full_drive":
        monkeypatch.setattr(deployment.shutil, "disk_usage", lambda path: SimpleNamespace(free=0))
    before = preserved(manager)
    with pytest.raises(DeploymentError):
        deploy_node(manager, target, **options)
    if problem == "existing":
        assert (target / "preserve.txt").read_bytes() == PRIVATE
    else:
        assert not target.exists()
    assert_preserved(manager, before)


@pytest.mark.parametrize("phase", ["Copying node…", "Copying your profile…", "Verifying node…"])
def test_cancel_removes_only_owned_partial_output(manager, phase):
    cancellation = CancellationSource()
    before = preserved(manager)
    def cancel(value, text):
        if text == phase:
            cancellation.cancel()
    with pytest.raises(TaskCancelled):
        deploy_node(manager, destination(manager), token=cancellation.token, progress=cancel)
    assert not destination(manager).exists()
    assert_preserved(manager, before)


def test_verification_failure_does_not_publish_or_change_selection(manager, monkeypatch):
    before = preserved(manager)
    verify = deployment.verify_node
    def corrupt(root, **kwargs):
        (root / "ORSI.cmd").write_bytes(b"unexpected change")
        return verify(root, **kwargs)
    monkeypatch.setattr(deployment, "verify_node", corrupt)
    with pytest.raises(DeploymentError, match="verification"):
        deploy_node(manager, destination(manager))
    assert not destination(manager).exists()
    assert_preserved(manager, before)


def test_output_created_during_deployment_is_preserved(manager):
    before = preserved(manager)
    target = destination(manager)
    def create(value, text):
        if text == "Verifying node…" and not target.exists():
            target.mkdir()
            (target / "other.txt").write_bytes(PRIVATE)
    with pytest.raises(DeploymentError, match="existing files were preserved"):
        deploy_node(manager, target, progress=create)
    assert (target / "other.txt").read_bytes() == PRIVATE
    assert_preserved(manager, before)


def test_locked_profile_is_required_only_for_including_personal_data(manager):
    manager.lock()
    with pytest.raises(DeploymentError, match="Unlock or open"):
        deploy_node(manager, destination(manager))
    result = deploy_node(manager, destination(manager), include_profile=False)
    assert not result.includes_profile and not manager.active


def test_copy_tracking_failure_reports_a_ready_node_separately(manager, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("synthetic registry write error")
    monkeypatch.setattr(manager.copies, "remember", fail)
    result = deploy_node(manager, destination(manager))
    assert not result.copy_registered and result.destination.is_dir()
    assert verify_node(result.destination) == result.files_verified and manager.active


def test_cancel_during_encrypted_verification_preserves_source(manager, monkeypatch):
    from app.vault import crypto
    before = preserved(manager)
    cancellation = CancellationSource()
    actual_read = crypto.read_object
    checks = []
    def cancel_during_read(*args, **kwargs):
        def check():
            checks.append(True)
            if len(checks) == 2:
                cancellation.cancel()
            cancellation.token.raise_if_cancelled()
        kwargs["check_cancelled"] = check
        return actual_read(*args, **kwargs)
    monkeypatch.setattr(crypto, "read_object", cancel_during_read)
    with pytest.raises(TaskCancelled):
        deploy_node(manager, destination(manager), token=cancellation.token)
    assert len(checks) == 2 and not destination(manager).exists()
    assert_preserved(manager, before)


def test_busy_managed_backup_blocks_export_without_revoking_source(manager):
    from app.vault.engine import Vault
    from app.vault.types import VaultBusy
    backup = manager.vault().backup()
    other = Vault(backup)
    other.unlock(PASSWORD)
    before = preserved(manager)
    try:
        with pytest.raises(VaultBusy):
            deploy_node(manager, destination(manager))
        assert not destination(manager).exists()
        assert_preserved(manager, before)
    finally:
        other.lock()
    assert deploy_node(manager, destination(manager)).copy_registered
