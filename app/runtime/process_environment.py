"""Explicit environment shared by owned Windows subprocesses."""
import os
from pathlib import Path


SYSTEM = frozenset({"systemroot", "systemdrive", "windir"})
EXECUTION = SYSTEM | {"path", "pathext", "comspec", "temp", "tmp", "programfiles",
                      "programfiles(x86)", "programw6432"}
PROFILE = {"userprofile", "appdata", "localappdata", "homedrive", "homepath"}


def process_environment(names=EXECUTION):
    return {key.upper(): value for key, value in os.environ.items() if key.casefold() in names}


def isolated_home(environment, root):
    """Keep dependency caches and implicit credential lookup away from the user's home."""
    root = Path(root)
    environment.update(HOME=str(root), USERPROFILE=str(root), APPDATA=str(root), LOCALAPPDATA=str(root),
                       HOMEDRIVE=root.drive, HOMEPATH=str(root)[len(root.drive):],
                       XDG_CONFIG_HOME=str(root), XDG_CACHE_HOME=str(root), XDG_DATA_HOME=str(root),
                       NETRC=os.devnull)
