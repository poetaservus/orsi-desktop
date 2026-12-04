"""Verify the local native speech runtime without using a microphone or network."""
import platform
import sys


def main(python_root=None):
    from PySide6.QtMultimedia import QAudioSource
    import numpy
    from app.voice.recognizer import VOSK_RUNTIME, load_vosk

    if sys.version_info[:2] != (3, 12) or platform.machine().lower() not in {"amd64", "x86_64"}:
        raise RuntimeError("Speech runtime requires CPython 3.12 x64.")
    if QAudioSource is None or numpy.float32 is None:
        raise RuntimeError("Portable speech runtime is incomplete.")
    if python_root is None:
        load_vosk()
    else:
        load_vosk(library=python_root / VOSK_RUNTIME.relative_to("runtime/python") / "libvosk.dll")
    print("Portable Vosk CPU streaming speech runtime verified.")


if __name__ == "__main__":
    main()
