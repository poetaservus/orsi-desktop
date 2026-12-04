"""Extract only the Vosk native runtime from the pinned Windows wheel."""
from hashlib import file_digest
from pathlib import Path
import sys
from zipfile import ZipFile

from app.settings.paths import PATHS
from app.voice.recognizer import VOSK_RUNTIME


WHEEL_SHA256 = "6994ddc68556c7e5730c3b6f6bad13320e3519b13ce3ed2aa25a86724e7c10ac"


def install(wheel: Path, *, python_root: Path = PATHS.root / "runtime/python"):
    with wheel.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != WHEEL_SHA256:
            raise ValueError("The Vosk wheel failed its SHA-256 check.")
        with ZipFile(source) as archive:
            target = python_root / VOSK_RUNTIME.relative_to("runtime/python")
            target.mkdir(parents=True, exist_ok=True)
            for name in ("libgcc_s_seh-1.dll", "libstdc++-6.dll", "libvosk.dll", "libwinpthread-1.dll"):
                (target / name).write_bytes(archive.read("vosk/" + name))


if __name__ == "__main__":
    install(Path(sys.argv[1]))
