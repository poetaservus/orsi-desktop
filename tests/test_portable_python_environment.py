import os
from pathlib import Path
import shutil
import subprocess

import pytest

from app.portable.python_environment import EnvironmentError, ProjectEnvironment


ROOT = Path(__file__).resolve().parents[1]
DEVELOPMENT = ROOT / "runtime/development-tools"


@pytest.fixture
def node(tmp_path):
    if os.name != "nt" or not (DEVELOPMENT / "virtualenv/virtualenv/__main__.py").is_file():
        pytest.skip("Provision the bundled Windows development runtime and virtualenv first.")
    root = tmp_path / "old"
    project = root / "workspace/demo"
    project.mkdir(parents=True)
    for name in ("python", "virtualenv"):
        shutil.copytree(DEVELOPMENT / name, root / "runtime/development-tools" / name,
                        ignore=shutil.ignore_patterns("__pycache__"))
    return root, project


def test_bundled_python_creates_environment_without_application_packages(node):
    root, project = node
    python = root / "runtime/development-tools/python/python.exe"
    program = """
import sys

sys.path.insert(0, sys.argv.pop(1))
sys.modules['pydantic'] = None
from app.portable.python_environment import ProjectEnvironment

environment = ProjectEnvironment(*sys.argv[1:])
assert environment.ensure()['status'] == 'healthy'
"""
    subprocess.run([str(python), "-I", "-B", "-c", program, str(ROOT), str(root), str(project)],
                   cwd=root, check=True, timeout=60, creationflags=subprocess.CREATE_NO_WINDOW)


def test_offline_relocation_application_and_tests(node, monkeypatch):
    wheelhouse = os.environ.get("ORSI_TEST_WHEELHOUSE")
    if not wheelhouse:
        pytest.skip("Set ORSI_TEST_WHEELHOUSE to the pytest acceptance wheels.")
    root, project = node
    monkeypatch.setenv("PATH", str(Path(os.environ["SystemRoot"]) / "System32"))
    monkeypatch.setenv("PYTHONPATH", str(project / "poison"))
    requirements = "pytest==8.3.5\ncolorama==0.4.6\niniconfig==2.3.1\npackaging==26.3\npluggy==1.7.0\n"
    (project / "requirements.lock").write_text(requirements)
    (project / "requirements.txt").write_text("this-is-not-the-lock==0\n")
    (project / "app_demo.py").write_text("import colorama\nprint(colorama.__version__)\n")
    (project / "test_demo.py").write_text("def test_dependency():\n    import colorama\n    assert colorama.__version__ == '0.4.6'\n")
    manager = ProjectEnvironment(root, project)
    original = manager.ensure(wheelhouse=wheelhouse, imports=("pytest", "colorama"))
    assert original["action"] == "created"
    assert original["dependencies"] == "requirements.lock"
    assert manager.ensure()["status"] == "healthy"
    assert manager.run(["app_demo.py"]).returncode == 0
    assert manager.run(["-m", "pytest", "-q", "-p", "no:cacheprovider"]).returncode == 0
    assert not (manager.base.parent / "Lib/site-packages/pytest").exists()

    moved = root.with_name("new")
    root.rename(moved)
    manager = ProjectEnvironment(moved, moved / "workspace/demo")
    assert manager.status()["status"] == "relocated"
    restored = manager.ensure(rebuild=True, wheelhouse=wheelhouse, imports=("pytest", "colorama"))
    assert restored["action"] == "rebuilt"
    assert restored["interpreter"] != original["interpreter"]
    assert manager.run(["app_demo.py"]).returncode == 0
    assert manager.run(["-m", "pytest", "-q", "-p", "no:cacheprovider"]).returncode == 0
    assert manager.status()["status"] == "healthy"


def test_failure_and_interrupted_backup_preserve_original(node, monkeypatch):
    root, project = node
    manager = ProjectEnvironment(root, project)
    assert manager.status()["status"] == "missing"
    manager.ensure()
    cfg = manager.target / "pyvenv.cfg"
    original = cfg.read_bytes()
    wheelhouse = root / "empty"
    wheelhouse.mkdir()
    lock = project / "requirements.lock"
    lock.write_text("missing-example-package==1.0\n")
    assert manager.status()["status"] == "dependencies_required"
    with pytest.raises(EnvironmentError, match="missing-example-package"):
        manager.ensure(rebuild=True, wheelhouse=wheelhouse)
    assert cfg.read_bytes() == original
    lock.write_text("demo @ https://example.invalid/demo.whl\n")
    with pytest.raises(EnvironmentError, match="without URL"):
        manager.ensure(rebuild=True, wheelhouse=wheelhouse)
    assert cfg.read_bytes() == original
    lock.unlink()
    manager.target.rename(manager.backup)
    assert manager.status()["status"] == "interrupted"
    assert manager.ensure(rebuild=True)["status"] == "healthy"
    assert cfg.read_bytes() == original
    cfg.write_text("include-system-site-packages = false\n")
    assert manager.status()["status"] == "corrupted"
    stale_home = str(manager.base.parent).replace(manager.base.drive, "Z:", 1)
    cfg.write_text(original.decode().replace(str(manager.base.parent), stale_home))
    assert manager.status()["status"] == "relocated"
    cfg.write_bytes(original)
    executable = manager.target / "Scripts/python.exe"
    executable.write_bytes(b"broken")
    assert manager.status()["status"] == "corrupted"
    validate = manager._validate

    def fail_after_rename(path):
        if path == manager.target:
            raise EnvironmentError("Publication probe failed.")
        validate(path)

    monkeypatch.setattr(manager, "_validate", fail_after_rename)
    with pytest.raises(EnvironmentError, match="Publication probe failed"):
        manager.ensure(rebuild=True)
    assert executable.read_bytes() == b"broken"
    assert not manager.backup.exists()
    assert not list(manager.transaction.glob("stage-*"))


def test_workspace_escape_and_unmanaged_environment(tmp_path):
    root = tmp_path
    project = root / "workspace/demo"
    project.mkdir(parents=True)
    with pytest.raises(EnvironmentError, match="below"):
        ProjectEnvironment(root, project / "../..")
    manager = ProjectEnvironment(root, project)
    manager.target.mkdir()
    (manager.target / "important.txt").write_text("preserve")
    with pytest.raises(EnvironmentError, match="ownership marker"):
        manager.ensure(rebuild=True)
    assert (manager.target / "important.txt").read_text() == "preserve"


@pytest.mark.skipif(os.name != "nt", reason="Windows junction")
def test_environment_junction_is_rejected(tmp_path):
    project = tmp_path / "workspace/demo"
    project.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    manager = ProjectEnvironment(tmp_path, project)
    subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/J", str(manager.target), str(outside)],
                   check=True, capture_output=True)
    from app.vault.types import VaultError
    with pytest.raises(VaultError, match="links"):
        manager.ensure(rebuild=True)
    assert outside.is_dir()

def test_bootstrap_payload_keeps_license_files(tmp_path, monkeypatch):
    from app.portable.developer_python import REQUIRED
    from app.portable.developer_tools import DeveloperToolsError, developer_payload

    monkeypatch.setattr(shutil, "which", lambda _: None)
    tools = tmp_path / "runtime/development-tools"
    names = {f"python/{name}" for name in REQUIRED}
    for name in names:
        path = tools / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture")
    with pytest.raises(DeveloperToolsError, match="build-developer-python"):
        developer_payload(tmp_path)

    bootstrap = {
        "virtualenv/__main__.py", "distlib/__init__.py", "filelock/__init__.py",
        "platformdirs/__init__.py", "virtualenv/seed/wheels/embed/pip-25.1.1-py3-none-any.whl",
        "virtualenv.dist-info/licenses/LICENSE",
    }
    names.update(f"virtualenv/{name}" for name in bootstrap)
    for name in names:
        path = tools / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture")
    assert {destination for _, destination, _ in developer_payload(tmp_path)} == {
        f"runtime/development-tools/{name}" for name in names
    }
