"""Ordinary project files carried by a node, with the active profile's budget."""
from dataclasses import replace
from pathlib import Path
import os
import stat
from time import monotonic

from app.capabilities.contracts import CapabilityErrorCode as Code, CapabilityExecutionError as Error
from app.runtime.cancellation import CancellationToken
from app.vault import files


def usage(root, *, check_cancelled=lambda: None):
    if os.name == "nt":
        from app.portable.workspace_inventory import windows_usage
        return windows_usage(root, check_cancelled=check_cancelled)
    root = Path(root)
    files.ordinary(root)
    total, seen, pending = 0, 0, [root]
    while pending:
        directory = pending.pop()
        files.ordinary(directory)
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    check_cancelled()
                    seen += 1
                    if seen > 100000:
                        raise Error(Code.INACCESSIBLE, "The node workspace inventory exceeds its safe limit.")
                    try:
                        info = entry.stat(follow_symlinks=False)
                    except FileNotFoundError:
                        continue  # Build tools can remove temporary files during accounting.
                    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
                        raise Error(Code.INACCESSIBLE, "Workspace storage cannot follow filesystem links.")
                    if stat.S_ISDIR(info.st_mode):
                        pending.append(Path(entry.path))
                    elif stat.S_ISREG(info.st_mode):
                        total += info.st_size
        except FileNotFoundError:
            continue
    return total


class Workspace:
    def __init__(self, application_root, session=None):
        self.root = Path(application_root).absolute() / "workspace"
        files.ordinary(self.root)
        self.root.mkdir(exist_ok=True)
        self.session = session
        from app.portable.developer_python import repair_environments
        repair_environments(application_root)
        if session is not None and session.encrypted:
            session._vault.external_usage = lambda: usage(self.root)

    def contains(self, path):
        if path is None:
            return False
        return Path(path).absolute().is_relative_to(self.root)

    def check(self, additional=0):
        used = usage(self.root)
        if self.session is not None:
            with self.session.operation() as backend:
                if self.session.encrypted:
                    if used + backend.usage_bytes() + additional > backend.quota_bytes:
                        raise Error(Code.INACCESSIBLE,
                            "The node workspace and profile have reached their storage quota. "
                            "Free workspace space or increase the profile quota; existing files are preserved.")

    def monitor(self):
        next_check = 0
        def check():
            nonlocal next_check
            if monotonic() >= next_check:
                self.check()
                next_check = monotonic() + 0.25
        return check

    def environment(self):
        paths = {name: self.root / name for name in (".tmp", ".cache")}
        for path in paths.values():
            files.ordinary(path)
            path.mkdir(exist_ok=True)
        return {"TEMP": str(paths[".tmp"]), "TMP": str(paths[".tmp"]),
                "PIP_NO_CACHE_DIR": "1", "PIP_REQUIRE_VIRTUALENV": "true",
                "PIP_CONFIG_FILE": "NUL", "PYTHONNOUSERSITE": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
                "XDG_CACHE_HOME": str(paths[".cache"]),
                "npm_config_cache": str(paths[".cache"] / "npm")}

    def execute(self, capability, arguments, context):
        if not self.contains(context.authorized_resource):
            return capability.execute(arguments, context)
        if capability.name == "shell.run" and getattr(arguments, "action", "run") != "run":
            return capability.execute(arguments, context)
        # Deletion must remain available to recover an over-quota workspace.
        if capability.name == "filesystem.trash":
            return capability.execute(arguments, context)
        additional = len(getattr(arguments, "text", "").encode("utf-8")) * 2
        self.check(additional)
        token = _WorkspaceToken(context.cancellation, self.monitor())
        result = capability.execute(arguments, replace(context, cancellation=token))
        self.check()
        return result


class _WorkspaceToken(CancellationToken):
    def __init__(self, parent, check):
        self.parent, self.check = parent, check

    @property
    def is_cancelled(self):
        return self.parent.is_cancelled

    @property
    def reason(self):
        return self.parent.reason

    def wait(self, timeout=None):
        return self.parent.wait(timeout)

    def raise_if_cancelled(self):
        self.parent.raise_if_cancelled()
        self.check()
