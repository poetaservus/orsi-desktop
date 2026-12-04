"""Prepare pinned project runtimes on demand before exporting a portable node."""

from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from urllib.request import urlopen
from zipfile import ZipFile

from app.portable import developer_python
from app.portable.developer_tools import DeveloperToolsError, virtualenv_complete
from app.runtime.git_runtime import MINGIT_FILES, bundled_git_executable
from app.runtime.owned_process import ProcessOwnershipError, start_owned_process
from app.runtime.process_environment import isolated_home, process_environment
from app.vault import files


def _git_complete(root):
    return all((root / name).is_file() for name in MINGIT_FILES)


def prepare_developer_tools(root, token, progress):
    """Use local bundles where possible. Publish only verified, complete directories."""
    # Older standalone desktop packages can export their already bundled tools.
    if not (root / "packaging/virtualenv.lock").is_file():
        return
    tools = root / "runtime/development-tools"
    checks = {"python": developer_python.complete, "virtualenv": virtualenv_complete}
    if bundled_git_executable(root) is None:
        checks["git"] = _git_complete
    missing = []
    for name, complete in checks.items():
        target = tools / name
        files.ordinary(target)
        if not complete(target):
            if target.exists():
                raise DeveloperToolsError(f"Existing portable {name} is incomplete and was preserved.")
            missing.append(name)
    if not missing:
        return
    token.raise_if_cancelled()
    tools.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="p-", dir=tools) as temporary:
        stage = Path(temporary)
        for name in missing:
            token.raise_if_cancelled()
            progress(0, f"Preparing portable {name}…")
            candidate = stage / name
            _build(root, candidate, name, token)
            target = tools / name
            if not checks[name](candidate):
                raise DeveloperToolsError(f"Portable {name} setup did not produce a complete runtime.")
            token.raise_if_cancelled()
            try:
                candidate.rename(target)
            except FileExistsError:
                files.ordinary(target)
                if not checks[name](target):
                    raise DeveloperToolsError(f"Existing portable {name} is incomplete and was preserved.") from None


def _build(root, candidate, name, token):
    env = process_environment()
    env.update(TEMP=str(candidate.parent), TMP=str(candidate.parent), PIP_CONFIG_FILE=os.devnull)
    isolated_home(env, candidate.parent)
    python = root / "runtime/python/python.exe"
    try:
        process = start_owned_process([str(python), "-I", "-B", "-m", "app.portable.provision",
                                       name, str(root), str(candidate)], cwd=root, env=env)
        try:
            deadline = monotonic() + 300
            while process.poll() is None:
                token.raise_if_cancelled()
                if monotonic() >= deadline:
                    raise DeveloperToolsError(f"Portable {name} setup timed out. Check the connection and retry.")
                token.wait(0.1)
            token.raise_if_cancelled()
            if process.returncode:
                raise DeveloperToolsError(f"Portable {name} setup failed. Check the connection and retry deployment.")
        finally:
            process.close()
    except (OSError, ProcessOwnershipError):
        raise DeveloperToolsError(f"Could not run portable {name} setup from this installation.") from None


def _install_virtualenv(root, target):
    subprocess.run([sys.executable, "-I", "-B", "-m", "pip", "--isolated", "install",
                    "--disable-pip-version-check", "--no-cache-dir", "--no-input", "--keyring-provider", "disabled",
                    "--no-compile", "--no-deps", "--only-binary=:all:", "--require-hashes",
                    "--index-url", "https://pypi.org/simple", "--target", str(target),
                    "-r", str(root / "packaging/virtualenv.lock")], check=True)


def _install_git(root, target):
    pin = json.loads((root / "packaging/public-git.lock.json").read_bytes())
    url, digest = pin["url"], pin["sha256"]
    if not re.fullmatch(r"https://github\.com/git-for-windows/git/releases/download/v[0-9.]+\.windows\.[0-9]+/MinGit-[0-9.]+-64-bit\.zip", url):
        raise ValueError("Invalid portable Git download pin.")
    limit = 64 * 1024**2
    with urlopen(url, timeout=120) as response:
        data = response.read(limit + 1)
    if len(data) > limit or sha256(data).hexdigest() != digest:
        raise ValueError("Portable Git archive does not match the pinned checksum.")
    with ZipFile(BytesIO(data)) as package:
        package.extractall(target)


if __name__ == "__main__":
    name, root, target = sys.argv[1:]
    root, target = Path(root), Path(target)
    if name == "python":
        developer_python.install(root, destination=target)
    elif name == "virtualenv":
        _install_virtualenv(root, target)
    elif name == "git":
        _install_git(root, target)
    else:
        raise ValueError("Unknown portable tool.")
