"""Application-local Git locations for Windows source and portable builds."""

from pathlib import Path


GIT_BUNDLE = "git"
GIT_LAUNCHER = Path("cmd/git.exe")
MINGIT_FILES = (
    GIT_LAUNCHER,
    Path("ucrt64/bin/git.exe"),
    Path("ucrt64/bin/git-remote-https.exe"),
    Path("ucrt64/etc/ssl/certs/ca-bundle.crt"),
    Path("LICENSE.txt"),
)
_APPLICATION_ROOT = Path(__file__).resolve().parents[2]


def bundled_git_executable(application_root=None):
    root = Path(application_root).resolve() if application_root is not None else _APPLICATION_ROOT
    runtime = root / "runtime"
    for location in (runtime / "python", runtime / "development-tools"):
        candidate = location / GIT_BUNDLE / GIT_LAUNCHER
        if candidate.is_file():
            return candidate
    return None
