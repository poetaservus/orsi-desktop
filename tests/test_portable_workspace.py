from io import BytesIO
import json
import os
from pathlib import Path
import sys
from time import monotonic, sleep
from zipfile import ZipFile

import psutil
import pytest

from app.capabilities.catalog import build_builtin_registry
from app.capabilities.contracts import CapabilityExecutionError
from app.portable.developer_python import install, REQUIRED
from app.portable.workspace import Workspace, usage
from app.security.write_policy import HostWritePolicy
from app.settings.agent import AgentFeatureConfig
from app.vault.profiles import ProfileManager
from app.vault.types import QuotaExceeded, RecordWrite
from tests.test_filesystem_read_text import context
from tests.test_project_verification import approved
from tests.test_vault_controls import PASSWORD


@pytest.fixture
def node(tmp_path):
    root = tmp_path / "portable node"
    root.mkdir()
    owner = ProfileManager(root)
    owner.create(root / "profiles/current", password=PASSWORD)
    workspace = Workspace(root, owner.session)
    config = AgentFeatureConfig(filesystem_stat_enabled=True, filesystem_mkdir_enabled=True,
        filesystem_write_text_enabled=True, shell_run_enabled=True)
    registry = build_builtin_registry(config, application_root=root, state_directory=root / "state",
        protected_roots=owner.session.protected_roots, workspace=workspace)
    try:
        yield root, owner, workspace, registry
    finally:
        registry.resolve("shell.run").shutdown()
        owner.lock()


def invoke(tool, args, root):
    return tool.invoke(args, approved(tool, args, context(root)))


def test_approved_tools_can_create_projects_inside_node_but_not_modify_installation(node):
    root, owner, workspace, registry = node
    folder = workspace.root / "rich-project"
    mkdir = registry.resolve("filesystem.mkdir")
    assert not mkdir.invoke({"path": str(folder)}, context(root)).success
    assert invoke(mkdir, {"path": str(folder)}, root).success
    writer = registry.resolve("filesystem.write_text")
    args = {"path": str(folder / "orsi_demo.py"), "text": "print('simulated')\n"}
    assert invoke(writer, args, root).success
    assert (folder / "orsi_demo.py").read_text() == args["text"]
    for target in (root / "app/change.py", root / "runtime/change.py", root / "config/change.json",
                   owner.locator.root / "change.txt", workspace.root):
        with pytest.raises(CapabilityExecutionError):
            writer.permission_resource(writer.validate_arguments({"path": str(target), "text": "x"}), context(root))


def test_workspace_exception_cannot_point_at_another_installation_directory(node):
    root, owner, workspace, _ = node
    with pytest.raises(ValueError, match="workspace directory"):
        HostWritePolicy(root, workspace_root=root / "runtime")
    assert usage(root / "missing") == 0


def test_profile_budget_counts_existing_workspace_even_without_an_agent(tmp_path):
    root = tmp_path / "node without agent"
    workspace = root / "workspace"
    workspace.mkdir(parents=True)
    (workspace / "project.txt").write_bytes(b"x" * 8192)
    owner = ProfileManager(root)
    owner.create(root / "profiles/current", password=PASSWORD)
    try:
        for reopen in (False, True):
            if reopen:
                owner.lock()
                owner.unlock(PASSWORD)
            with pytest.raises(QuotaExceeded):
                owner.vault().set_quota(owner.vault().usage_bytes() + 4096)
    finally:
        owner.lock()


def test_workspace_usage_shares_profile_budget_and_preflights_structured_writes(node):
    root, owner, workspace, registry = node
    vault = owner.vault()
    vault.set_quota(vault.usage_bytes() + 4096)
    target = workspace.root / "too-large.txt"
    writer = registry.resolve("filesystem.write_text")
    result = invoke(writer, {"path": str(target), "text": "x" * 4096}, root)
    assert not result.success and "quota" in result.error.message
    assert not target.exists()
    overflow = workspace.root / "manual-growth.bin"
    overflow.write_bytes(b"x" * 16384)
    assert owner.usage()["personal"] >= vault.usage_bytes() + 16384
    with pytest.raises(QuotaExceeded):
        vault.set_quota(vault.usage_bytes() + 4096)
    with pytest.raises(QuotaExceeded):
        vault.write_batch([RecordWrite("documents/extra", b"test")])
    overflow.unlink()
    workspace.check()


def test_production_executor_cannot_bypass_workspace_budget(node):
    from app.execution.executor import CapabilityExecutor
    from app.security.permissions import prepare_capability_call
    from tests.test_capability_executor import ask
    root, owner, workspace, registry = node
    owner.vault().set_quota(owner.vault().usage_bytes() + 4096)
    target = workspace.root / "executor-write.txt"
    prepared = prepare_capability_call(registry.resolve("filesystem.write_text"),
        {"path": str(target), "text": "x" * 4096}, context(root))
    executor = CapabilityExecutor()
    try:
        result = executor.execute(prepared, ask(prepared))
        assert not result.success and "quota" in result.error.message
        assert not target.exists()
    finally:
        executor.shutdown()


def test_runtime_advertises_workspace_and_bundled_development_python(node):
    from app.agent.bootstrap import build_agent_runtime
    from tests.test_bounded_edit_recovery import RoomyScriptedModel
    root, owner, workspace, _ = node
    python = root / "runtime/development-tools/python/python.exe"
    python.parent.mkdir(parents=True)
    python.write_bytes(b"public executable fixture")
    runtime = build_agent_runtime(RoomyScriptedModel([]),
        config=AgentFeatureConfig(filesystem_stat_enabled=True, shell_run_enabled=True),
        portable_root=root, state_directory=root / "state", workspace=workspace)
    try:
        assert runtime._host_environment["workspace_root"] == str(workspace.root)
        assert runtime._host_environment["python_executable"] == str(python)
        assert runtime.registry.resolve("shell.run").workspace is workspace
    finally:
        runtime.shutdown()


def test_owned_virtual_environment_metadata_rebinds_after_node_relocation(tmp_path):
    from app.portable.developer_python import repair_environments
    old = tmp_path / "former node"
    root = tmp_path / "moved node"
    python = root / "runtime/development-tools/python"
    for name in REQUIRED:
        path = python / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"public Python fixture")
    env = root / "workspace/project/.venv"
    (env / "Scripts").mkdir(parents=True)
    (env / "Scripts/python.exe").write_bytes(b"venv redirector")
    old_python = old / "runtime/development-tools/python"
    old_env = old / "workspace/project/.venv"
    (env / "pyvenv.cfg").write_text(f"home = {old_python}\ninclude-system-site-packages = false\ncommand = {old_python / 'python.exe'} -m venv {old_env}\n")
    (env / "Scripts/activate.bat").write_text(f"set VIRTUAL_ENV={old_env}\n")
    assert repair_environments(root) == 1
    assert f"home = {python}" in (env / "pyvenv.cfg").read_text()
    assert str(old_env) not in (env / "Scripts/activate.bat").read_text()
    assert repair_environments(root) == 0


def test_workspace_shell_uses_local_temporary_storage_and_requires_venv(node):
    root, owner, workspace, registry = node
    tool = registry.resolve("shell.run")
    program = "import os,json; print(json.dumps({k:os.environ.get(k) for k in ['TEMP','PIP_NO_CACHE_DIR','PIP_REQUIRE_VIRTUALENV','PYTHONNOUSERSITE']}))"
    command = "& '" + sys.executable.replace("'", "''") + "' -c '" + program.replace("'", "''") + "'"
    result = invoke(tool, {"workdir": str(workspace.root), "command": command}, root)
    assert result.success and result.output["command_succeeded"]
    env = json.loads(result.output["output"])
    assert Path(env["TEMP"]).is_relative_to(workspace.root)
    assert env["PIP_NO_CACHE_DIR"] == "1" and env["PIP_REQUIRE_VIRTUALENV"] == "true"


@pytest.mark.parametrize("background", [False, True])
def test_workspace_growth_stops_only_owned_shell_process_and_keeps_status_available(node, background):
    root, owner, workspace, registry = node
    owner.vault().set_quota(owner.vault().usage_bytes() + 16384)
    tool = registry.resolve("shell.run")
    program = "import os,time,pathlib; pathlib.Path('worker.pid').write_text(str(os.getpid())); pathlib.Path('growth.bin').write_bytes(b'x'*65536); time.sleep(30)"
    command = "& '" + sys.executable.replace("'", "''") + "' -c '" + program.replace("'", "''") + "'"
    result = invoke(tool, {"workdir": str(workspace.root), "command": command,
                           "background": background, "yield_time_ms": 0}, root)
    if background:
        assert result.success, result.error
        session_id = result.output["session_id"]
        deadline = monotonic() + 10
        while True:
            status = invoke(tool, {"action": "status", "session_id": session_id, "yield_time_ms": 100}, root)
            assert status.success
            if status.output["owned_processes_released"]:
                break
            assert monotonic() < deadline
            sleep(0.025)
        assert status.output["stop_reason"] == "workspace_storage_limit"
        assert not status.output["command_succeeded"]
    else:
        assert not result.success and "quota" in result.error.message
    pid = int((workspace.root / "worker.pid").read_text())
    assert not psutil.pid_exists(pid)
    assert (workspace.root / "growth.bin").stat().st_size == 65536


def test_development_python_install_checks_archive_and_preserves_existing_runtime(tmp_path, monkeypatch):
    import app.portable.developer_python as python
    from hashlib import sha256
    package = BytesIO()
    with ZipFile(package, "w") as z:
        for name in REQUIRED:
            z.writestr("tools/" + name, b"public Python fixture")
    archive = tmp_path / "python.nupkg"
    archive.write_bytes(package.getvalue())
    with pytest.raises(ValueError, match="checksum"):
        install(tmp_path, archive=archive)
    monkeypatch.setattr(python, "SHA256", sha256(package.getvalue()).hexdigest())
    target = install(tmp_path, archive=archive)
    assert install(tmp_path, archive=archive) == target
    (target / "python.exe").unlink()
    with pytest.raises(ValueError, match="preserved"):
        install(tmp_path, archive=archive)
