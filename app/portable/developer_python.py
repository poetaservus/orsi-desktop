"""Pinned full CPython for projects, separate from the embedded GUI runtime."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PurePosixPath
import shutil
from urllib.request import urlopen
from uuid import uuid4
from zipfile import ZipFile


VERSION = "3.12.10"
URL = "https://api.nuget.org/v3-flatcontainer/python/3.12.10/python.3.12.10.nupkg"
SHA256 = "0eb85c2dfccccf1b17352de4c397f69194035b7d37149eacc16f1147d93de3b8"
REQUIRED = ("python.exe", "python312.dll", "LICENSE.txt", "Lib/venv/__init__.py",
            "Lib/venv/scripts/nt/python.exe", "Lib/ensurepip/__init__.py",
            "Lib/ensurepip/_bundled/pip-25.0.1-py3-none-any.whl")


def complete(root):
    return all((root / name).is_file() for name in REQUIRED)


def repair_environments(root):
    """Rebind our own venv metadata after relocation; never execute project code."""
    from app.vault import files
    root = Path(root).absolute()
    python = root / "runtime/development-tools/python"
    workspace = root / "workspace"
    if not complete(python) or not workspace.is_dir():
        return 0
    repaired = 0
    for config, size in files.iter_files(workspace):
        if config.name != "pyvenv.cfg" or size > 16384 or not (config.parent / "Scripts/python.exe").is_file():
            continue
        if (".orsi-python" in config.relative_to(workspace).parts
                or (config.parent / ".orsi-python-env.json").exists()):
            continue  # Managed environments are restored explicitly by the project CLI.
        text = config.read_text(encoding="utf-8")
        values = dict(line.split("=", 1) for line in text.splitlines() if "=" in line)
        home = next((value.strip() for key, value in values.items() if key.strip() == "home"), "")
        old_python = Path(home)
        if (not old_python.is_absolute() or old_python == python
                or old_python.parts[-3:] != ("runtime", "development-tools", "python")):
            continue
        old_root = old_python.parents[2]
        old_environment = old_root / config.parent.relative_to(root)
        updated = text.replace(str(old_python), str(python)).replace(str(old_environment), str(config.parent))
        files.atomic_write(config, updated.encode("utf-8"))
        for name in ("activate", "activate.bat", "Activate.ps1"):
            script = config.parent / "Scripts" / name
            files.ordinary(script)
            if script.is_file() and script.stat().st_size <= 65536:
                body = script.read_text(encoding="utf-8")
                files.atomic_write(script, body.replace(str(old_environment), str(config.parent)).encode("utf-8"))
        repaired += 1
    return repaired


def install(root, *, archive=None, destination=None):
    from app.vault.files import ordinary
    target = (Path(destination).absolute() if destination is not None
              else Path(root).absolute() / "runtime/development-tools/python")
    ordinary(target)
    if target.exists():
        if not complete(target):
            raise ValueError("Existing development Python is incomplete; it was preserved.")
        return target
    if archive is None:
        with urlopen(URL, timeout=120) as response:
            data = response.read(64 * 1024**2 + 1)
    else:
        data = Path(archive).read_bytes()
    if len(data) > 64 * 1024**2 or sha256(data).hexdigest() != SHA256:
        raise ValueError("Development Python archive does not match the pinned checksum.")
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = target.parent / (".python-" + uuid4().hex + ".partial")
    staging.mkdir()
    try:
        with ZipFile(BytesIO(data)) as package:
            for entry in package.infolist():
                path = PurePosixPath(entry.filename)
                if path.parts[:1] != ("tools",) or entry.is_dir():
                    continue
                if path.is_absolute() or ".." in path.parts or "\\" in entry.filename:
                    raise ValueError("Development Python archive contains an invalid path.")
                output = staging.joinpath(*path.parts[1:])
                output.parent.mkdir(parents=True, exist_ok=True)
                with output.open("xb") as stream:
                    stream.write(package.read(entry))
        if not complete(staging):
            raise ValueError("Development Python archive is incomplete.")
        staging.rename(target)
    finally:
        if staging.exists():
            # Only the unique sibling created above is owned by this installer.
            ordinary(staging)
            if staging.parent != target.parent or not staging.name.startswith(".python-"):
                raise ValueError("Unexpected development Python staging location.")
            shutil.rmtree(staging)
    return target
