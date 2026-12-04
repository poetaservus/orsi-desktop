"""Deterministic workspace Python operations for the approved shell workflow."""
import argparse
from hashlib import sha256
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import sleep
from uuid import uuid4

from app.runtime.process_environment import isolated_home, process_environment
from app.portable.developer_python import VERSION, complete
from app.vault import files
from app.vault.types import VaultError


OWNER = ".orsi-python-env.json"
PROBE = """import json, sys, pip
print(json.dumps([sys.executable, sys.prefix, sys._base_executable,
                  list(sys.version_info[:3]), pip.__file__]))
"""
BOOTSTRAP = """import runpy, sys
sys.path.insert(0, sys.argv.pop(1))
runpy.run_module('virtualenv', run_name='__main__')
"""


class EnvironmentError(ValueError):
    pass


def _rename(source, target):
    """Allow brief Windows sharing violations to settle before reporting a blocker."""
    for attempt in range(5):
        try:
            source.rename(target)
            return
        except OSError as error:
            if getattr(error, "winerror", None) not in {5, 32, 33} or attempt == 4:
                raise
            sleep(0.2 * (attempt + 1))


class ProjectEnvironment:
    def __init__(self, root, project):
        self.root = Path(root).absolute()
        workspace = self.root / "workspace"
        self.project = Path(project).absolute()
        if (".." in self.project.parts or self.project == workspace
                or not self.project.is_relative_to(workspace)):
            raise EnvironmentError("Select a project directory below the node workspace.")
        files.ordinary(self.project)
        if self.project.resolve() != self.project or not self.project.is_dir():
            raise EnvironmentError("Project must be an existing canonical directory.")
        self.base = self.root / "runtime/development-tools/python/python.exe"
        self.bootstrap = self.base.parent.parent / "virtualenv"
        self.target = self.project / ".venv"
        self.transaction = self.project / ".orsi-python"
        self.backup = self.transaction / "previous"
        self.env = process_environment()
        self.env.update(PIP_CONFIG_FILE=os.devnull, PIP_REQUIRE_VIRTUALENV="1",
                        PIP_DISABLE_PIP_VERSION_CHECK="1", PIP_NO_CACHE_DIR="1")

    def _run(self, python, args, *, capture=True, timeout=300, isolated=True):
        files.ordinary(python)
        env = dict(self.env, PATH=os.pathsep.join((str(python.parent), str(self.base.parent),
                                                self.env.get("PATH", ""))))
        flags = ["-I"] if isolated else ["-E", "-s"]
        with TemporaryDirectory(prefix="orsi-python-home-") as home:
            isolated_home(env, home)
            # Requests must not consult even a project-supplied credential file.
            env.update(NETRC=os.devnull, PIP_KEYRING_PROVIDER="disabled")
            return subprocess.run([str(python), *flags, "-B", *args], cwd=self.project,
                                  env=env, check=True, text=True,
                                  capture_output=capture, timeout=timeout)

    def _spec(self):
        for name in ("requirements.lock", "requirements.txt"):
            path = self.project / name
            files.ordinary(path)
            if path.exists():
                return path, files.read_bytes(path, 1024**2)
        return None, b""

    @staticmethod
    def _owner(env):
        return json.loads(files.read_bytes(env / OWNER, 16384))

    def _validate(self, env):
        python = env / "Scripts/python.exe"
        files.ordinary(env / "Lib/site-packages")
        exe, prefix, base, version, pip = json.loads(
            self._run(python, ["-c", PROBE], timeout=15).stdout)
        if version != list(map(int, VERSION.split("."))):
            raise EnvironmentError("Interpreter version differs from the bundled runtime.")
        if (Path(exe) != python or Path(prefix) != env or Path(base) != self.base
                or not Path(pip).is_relative_to(env / "Lib/site-packages")):
            raise EnvironmentError("Interpreter, base or pip is outside its expected location.")

    def _packages(self, env):
        return json.loads(self._run(env / "Scripts/python.exe",
                                    ["-m", "pip", "list", "--format=json"], timeout=30).stdout)

    def status(self):
        files.ordinary(self.target)
        files.ordinary(self.backup)
        if self.backup.exists():
            return {"status": "interrupted", "detail": str(self.backup)}
        return self._status()

    def _status(self):
        path = self.target
        if not path.exists():
            return {"status": "missing"}
        try:
            cfg = dict((key.strip(), value.strip()) for key, value in (
                line.split("=", 1) for line in
                files.read_bytes(path / "pyvenv.cfg", 16384).decode("utf-8").splitlines()
                if "=" in line))
            if cfg.get("include-system-site-packages") != "false":
                return {"status": "incompatible", "detail": "System packages are enabled or isolation is unspecified."}
            home = Path(cfg["home"])
            if home != self.base.parent:
                bundled_suffix = self.base.parent.parts[-3:]
                state = "relocated" if home.is_absolute() and home.parts[-3:] == bundled_suffix else "incompatible"
                return {"status": state, "detail": "Configured base differs from this node's bundled Python."}
            for key, expected in (("base-executable", self.base), ("executable", self.base),
                                  ("base-prefix", self.base.parent), ("base-exec-prefix", self.base.parent)):
                if key in cfg and Path(cfg[key]) != expected:
                    return {"status": "incompatible", "detail": f"Unexpected interpreter path in {key}."}
            if cfg.get("version", VERSION) != VERSION or not cfg.get("version_info", VERSION + ".").startswith(VERSION + "."):
                return {"status": "incompatible", "detail": "Python version differs from the bundled runtime."}
            files.ordinary(self.base)
            if not complete(self.base.parent):
                return {"status": "incompatible", "detail": "Bundled development Python is missing or incomplete."}
            if (path / OWNER).exists():
                owner = self._owner(path)
                if Path(owner["environment"]) != path:
                    return {"status": "relocated", "detail": "The project environment moved."}
            else:
                owner = None
            self._validate(path)
            spec, data = self._spec()
            expected = [spec.name, sha256(data).hexdigest()] if spec else None
            if (owner["spec"] if owner else None) != expected:
                return {"status": "dependencies_required",
                        "detail": spec.name if spec else "Dependency specification is missing."}
            self._run(path / "Scripts/python.exe", ["-m", "pip", "check"], timeout=30)
            packages = self._packages(path)
            if owner and any(package not in packages for package in owner["packages"]):
                return {"status": "dependencies_required", "detail": "Recorded package versions changed."}
            return {"status": "healthy", "interpreter": str(path / "Scripts/python.exe"),
                    "packages": packages}
        except subprocess.CalledProcessError as error:
            state = "dependencies_required" if "check" in error.cmd else "corrupted"
            return {"status": state, "detail": "Environment command failed validation."}
        except (OSError, ValueError, KeyError, TypeError, VaultError, subprocess.TimeoutExpired) as error:
            return {"status": "corrupted", "detail": str(error)}

    def _restore(self, stage, spec, data, wheelhouse, online):
        if not spec:
            return
        python = stage / "Scripts/python.exe"
        args = ["-m", "pip", "install"]
        local_spec = None
        if online:
            args += ["-r", str(spec)]
        else:
            from pip._vendor.packaging.requirements import Requirement

            if wheelhouse is None:
                raise EnvironmentError("Provide a local --wheelhouse or explicitly enable --online.")
            wheelhouse = Path(wheelhouse).absolute()
            files.ordinary(wheelhouse)
            remote = str(wheelhouse).startswith("\\\\")
            if os.name == "nt":
                from ctypes import windll
                remote = remote or windll.kernel32.GetDriveTypeW(wheelhouse.anchor) == 4
            if not wheelhouse.is_dir() or remote:
                raise EnvironmentError("Offline wheelhouse must be a local directory.")
            for wheel in wheelhouse.glob("*.whl"):
                files.ordinary(wheel)
            args += ["--no-index", "--no-deps", "--only-binary=:all:", "--find-links", str(wheelhouse)]
            requirements = []
            for line in re.sub(r"\\\r?\n", "", data.decode("utf-8-sig")).splitlines():
                requirement = line.split(" #", 1)[0].strip()
                if not requirement or requirement.startswith("#"):
                    continue
                segments = re.split(r"\s+--hash=", requirement)
                parsed = Requirement(segments[0])
                if any(not re.fullmatch(r"sha256:[a-fA-F0-9]{64}", digest) for digest in segments[1:]):
                    raise EnvironmentError("Offline lock hashes must be SHA-256 digests.")
                if parsed.url:
                    raise EnvironmentError("Offline restoration requires named wheels, without URL requirements.")
                requirements.append(str(parsed) + "".join(" --hash=" + digest for digest in segments[1:]))
            if not requirements:
                return
            local_spec = stage / ".orsi-requirements.txt"
            local_spec.write_text("\n".join(requirements), encoding="utf-8")
            args += ["-r", str(local_spec)]
        try:
            self._run(python, args)
        except subprocess.CalledProcessError as error:
            raise EnvironmentError(f"Dependency installation from {spec.name} failed. "
                                   f"{error.stderr or error.stdout}") from None
        finally:
            if local_spec is not None:
                local_spec.unlink(missing_ok=True)

    def _lease(self):
        files.ordinary(self.transaction)
        self.transaction.mkdir(exist_ok=True)
        return files.Lease(self.transaction, child_directories=())

    def ensure(self, *, rebuild=False, wheelhouse=None, online=False, imports=()):
        lease = self._lease()
        try:
            files.ordinary(self.target)
            files.ordinary(self.backup)
            if self.backup.exists():
                if self.target.exists():
                    raise EnvironmentError(f"Interrupted publication. Inspect both {self.target} and {self.backup}.")
                if self._owner(self.backup).get("managed") is not True:
                    raise EnvironmentError("Interrupted backup has no O.R.S.I. ownership marker.")
                _rename(self.backup, self.target)
            current = self._status()
            if current["status"] == "healthy":
                return current
            if self.target.exists():
                if not rebuild:
                    raise EnvironmentError(f"{current}. Use rebuild to restore a managed environment.")
                if not (self.target / OWNER).is_file() or self._owner(self.target).get("managed") is not True:
                    raise EnvironmentError("Existing environment has no O.R.S.I. ownership marker.")
            files.ordinary(self.base)
            files.ordinary(self.bootstrap / "virtualenv/__main__.py")
            if not complete(self.base.parent) or not (self.bootstrap / "virtualenv/__main__.py").is_file():
                raise EnvironmentError("Bundle development Python and virtualenv with build-developer-python.ps1.")
            spec, data = self._spec()
            if self.target.exists() and not spec and self._owner(self.target).get("spec"):
                raise EnvironmentError("The original dependency specification is missing.")
            stage = self.transaction / ("stage-" + uuid4().hex)
            stage.mkdir()
            try:
                self._run(self.base, ["-c", BOOTSTRAP, str(self.bootstrap), "--copies",
                          "--no-download", "--no-periodic-update", "--activators", "",
                          "--app-data", str(stage / ".seed"), str(stage)])
                self._validate(stage)
                self._restore(stage, spec, data, wheelhouse, online)
                self._run(stage / "Scripts/python.exe", ["-m", "pip", "check"])
                if imports:
                    self._run(stage / "Scripts/python.exe", ["-c",
                              "import importlib,sys; [importlib.import_module(n) for n in sys.argv[1:]]", *imports])
                if self._spec() != (spec, data):
                    raise EnvironmentError("Dependency specification changed during restoration.")
                (stage / OWNER).write_text(json.dumps({
                    "managed": True, "environment": str(self.target), "packages": self._packages(stage),
                    "spec": [spec.name, sha256(data).hexdigest()] if spec else None,
                }), encoding="utf-8")
                if self.target.exists():
                    _rename(self.target, self.backup)
                try:
                    _rename(stage, self.target)
                    self._validate(self.target)
                    versions = self._packages(self.target)
                except BaseException:
                    if not stage.exists() and self.target.exists():
                        _rename(self.target, stage)
                    if self.backup.exists():
                        _rename(self.backup, self.target)
                    raise
                previous = None
                if self.backup.exists():
                    previous = self.transaction / ("retained-" + uuid4().hex)
                    _rename(self.backup, previous)
                return {"status": "healthy", "action": "rebuilt" if previous else "created",
                        "interpreter": str(self.target / "Scripts/python.exe"),
                        "dependencies": spec.name if spec else None, "packages": versions,
                        "previous": str(previous) if previous else None}
            finally:
                if stage.exists():
                    # This invocation owns only its unique staging directory.
                    files.ordinary(stage)
                    shutil.rmtree(stage)
        finally:
            lease.close()

    def run(self, args):
        lease = self._lease()
        try:
            state = self.status()
            if state["status"] != "healthy":
                raise EnvironmentError(str(state))
            return self._run(self.target / "Scripts/python.exe", args, capture=False, timeout=None, isolated=False)
        finally:
            lease.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("status")
    for action in ("create", "rebuild"):
        command = commands.add_parser(action)
        mode = command.add_mutually_exclusive_group()
        mode.add_argument("--wheelhouse")
        mode.add_argument("--online", action="store_true")
        command.add_argument("--import", dest="imports", action="append", default=[])
    run = commands.add_parser("run")
    run.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    try:
        manager = ProjectEnvironment(Path(__file__).resolve().parents[2], args.project)
        if args.action == "run":
            return manager.run(args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments).returncode
        result = manager.status() if args.action == "status" else manager.ensure(
            rebuild=args.action == "rebuild", wheelhouse=args.wheelhouse,
            online=args.online, imports=args.imports)
        print(json.dumps(result))
    except subprocess.CalledProcessError as error:
        parser.exit(error.returncode, (error.stderr or error.stdout or "") + "\n")
    except (OSError, ValueError, VaultError, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
