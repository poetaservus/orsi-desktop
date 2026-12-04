"""Public Windows developer distributions used by portable project tools."""
from pathlib import Path
import shutil

from app.runtime.git_runtime import GIT_BUNDLE, bundled_git_executable
from app.vault import files


_GIT_RUNTIMES = ("mingw64", "ucrt64")


class DeveloperToolsError(ValueError):
    pass


def virtualenv_complete(root):
    required = ("virtualenv/__main__.py", "distlib/__init__.py", "filelock/__init__.py",
                "platformdirs/__init__.py", "virtualenv/seed/wheels/embed/pip-25.1.1-py3-none-any.whl")
    return all((root / name).is_file() for name in required)


def _public(path):
    return not any(part.lower() in {"__pycache__", ".git", ".ssh", ".cache", ".env", ".npmrc",
                                   ".gitconfig", ".git-credentials", "gitconfig", "credentials"}
                   for part in path.parts)


def _directory(source, destination, *, exclude=()):
    return [(path, destination + "/" + path.relative_to(source).as_posix(), size)
            for path, size in files.iter_files(source) if _public(path.relative_to(source))
            and path.relative_to(source).as_posix() not in exclude]


def developer_payload(root, *, require_python=False):
    """Never copy user homes, global npm packages, Git credentials or caches."""
    paths = []
    bundled = root / "runtime/development-tools"
    from app.portable.developer_python import complete

    python = bundled / "python"
    virtualenv = bundled / "virtualenv"
    if require_python or python.exists() or virtualenv.exists():
        if not complete(python) or not virtualenv_complete(virtualenv):
            raise DeveloperToolsError(
                "Portable project Python is incomplete. Run packaging/build-developer-python.ps1 before deploying.")
        paths.extend(_directory(python, "runtime/development-tools/python"))
        paths.extend(_directory(virtualenv, "runtime/development-tools/virtualenv"))
    node = bundled / "node"
    if (node / "node.exe").is_file():
        if (node / "npm.cmd").is_file() and not all((node / name).is_file() for name in
                ("node_modules/npm/bin/npm-cli.js", "node_modules/npm/package.json")):
            raise DeveloperToolsError("Bundled npm is incomplete. Repair Node/npm before deploying.")
        paths.extend(_directory(node, "runtime/development-tools/node"))
    else:
        node_exe, npm = shutil.which("node.exe"), shutil.which("npm.cmd")
        if node_exe or npm:
            wrapper = Path(npm) if npm else None
            executable = wrapper.with_name("node.exe") if wrapper and wrapper.with_name("node.exe").is_file() else Path(node_exe) if node_exe else None
            if executable is None or not executable.is_file():
                raise DeveloperToolsError("Installed npm is missing its Node runtime. Repair Node/npm before deploying.")
            files.ordinary(executable)
            paths.append((executable, "runtime/development-tools/node/node.exe", executable.stat().st_size))
            home = wrapper.parent if wrapper else executable.parent
            if wrapper:
                package = home / "node_modules/npm"
                files.ordinary(package)
                if not (package / "bin/npm-cli.js").is_file() or not (package / "package.json").is_file():
                    raise DeveloperToolsError("Installed npm is incomplete. Repair Node/npm before deploying.")
                paths.extend(_directory(package, "runtime/development-tools/node/node_modules/npm"))
                corepack = home / "node_modules/corepack"
                if corepack.is_dir():
                    paths.extend(_directory(corepack, "runtime/development-tools/node/node_modules/corepack"))
                for name in ("npm", "npm.cmd", "npm.ps1", "npx", "npx.cmd", "npx.ps1", "corepack", "corepack.cmd", "corepack.ps1"):
                    path = home / name
                    files.ordinary(path)
                    if path.is_file():
                        paths.append((path, "runtime/development-tools/node/" + name, path.stat().st_size))
            for name in ("LICENSE", "LICENSE.txt", "LICENSE.md"):
                path = executable.parent / name
                files.ordinary(path)
                if path.is_file():
                    paths.append((path, "runtime/development-tools/node/" + name, path.stat().st_size))
    launcher = bundled_git_executable(root)
    git = launcher.parent.parent if launcher is not None else bundled / GIT_BUNDLE
    if (git / "cmd/git.exe").is_file():
        if (not any((git / name / "bin/git.exe").is_file() for name in _GIT_RUNTIMES)
                or not (git / "LICENSE.txt").is_file()):
            raise DeveloperToolsError("The bundled Git distribution is incomplete. Repair it before deploying.")
        # MSYS's system-marked mount-table link points to host runtime state.
        paths.extend(_directory(git, "runtime/development-tools/git", exclude=("etc/mtab",)))
    else:
        executable = shutil.which("git.exe")
        if executable:
            executable = Path(executable)
            home = executable.parent.parent
            if (executable.parent.name.lower() not in {"cmd", "bin"}
                    or not (home / "cmd/git.exe").is_file()
                    or not any((home / name / "bin/git.exe").is_file() for name in _GIT_RUNTIMES)
                    or not (home / "LICENSE.txt").is_file()):
                raise DeveloperToolsError("The installed Git distribution cannot be copied portably. Use a complete Windows Git installation before deploying.")
            for name in ("cmd", *_GIT_RUNTIMES, "usr", "etc"):
                directory = home / name
                files.ordinary(directory)
                if directory.is_dir():
                    paths.extend(_directory(directory, "runtime/development-tools/git/" + name,
                                            exclude=("mtab",) if name == "etc" else ()))
            paths.append((home / "LICENSE.txt", "runtime/development-tools/git/LICENSE.txt", (home / "LICENSE.txt").stat().st_size))
    return paths
