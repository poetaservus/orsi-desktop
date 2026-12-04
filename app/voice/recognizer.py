"""Local Vosk CPU recognition through its native streaming interface."""
from ctypes import CDLL, c_char_p, c_float, c_int, c_void_p
import json
from pathlib import Path
from typing import Protocol

from app.settings.paths import PATHS
from app.voice.models import verified_model


VOSK_RUNTIME = Path("runtime/python/Lib/site-packages/orsi_vosk_native")


class StreamingRecognizer(Protocol):
    def initialize(self) -> None: ...
    def start_stream(self) -> None: ...
    def accept_audio(self, pcm: bytes, rate: int, channels: int, sample_format: str) -> None: ...
    def get_partial(self) -> str: ...
    def finalize(self) -> str: ...
    def cancel(self) -> None: ...
    def shutdown(self) -> None: ...


class SpeechInputError(RuntimeError):
    """A fixed, user-facing speech input error."""


def mono_pcm16(pcm, channels, sample_format):
    import numpy as np

    samples = np.frombuffer(pcm, dtype=sample_format).astype(np.float32)
    samples = samples.reshape(-1, channels).mean(axis=1)
    samples *= {"<i2": 1, "<i4": 1 / 65536, "<f4": 32768}[sample_format]
    return samples.clip(-32768, 32767).astype("<i2")


def load_vosk(root: Path = PATHS.root, *, library: Path | None = None):
    library = library if library is not None else root / VOSK_RUNTIME / "libvosk.dll"
    api = CDLL(str(library.resolve()))
    for name, result, args in (
        ("set_log_level", None, (c_int,)),
        ("model_new", c_void_p, (c_char_p,)),
        ("model_free", None, (c_void_p,)),
        ("recognizer_new", c_void_p, (c_void_p, c_float)),
        ("recognizer_free", None, (c_void_p,)),
        ("recognizer_accept_waveform", c_int, (c_void_p, c_char_p, c_int)),
        ("recognizer_partial_result", c_char_p, (c_void_p,)),
        ("recognizer_final_result", c_char_p, (c_void_p,)),
    ):
        fn = getattr(api, "vosk_" + name)
        fn.restype = result
        fn.argtypes = args
    api.vosk_set_log_level(-1)
    return api


class VoskRecognizer:
    def __init__(self, model_id: str, root: Path = PATHS.models / "stt"):
        self.model_id = model_id
        self.root = root
        self.api = self.model = self.stream = None
        self.remainder = b""

    def initialize(self):
        path = verified_model(self.model_id, self.root)
        try:
            self.api = load_vosk()
        except (OSError, AttributeError):
            raise RuntimeError("The portable Vosk runtime could not load. See Settings → Voice.") from None
        self.model = self.api.vosk_model_new(str(path.resolve()).encode("utf-8"))
        if not self.model:
            raise RuntimeError("The selected Vosk speech pack could not be initialized.")

    def start_stream(self):
        self.remainder = b""

    def accept_audio(self, pcm, rate, channels, sample_format):
        frame_size = channels * (2 if sample_format == "<i2" else 4)
        pcm = self.remainder + pcm
        usable = len(pcm) // frame_size * frame_size
        pcm, self.remainder = pcm[:usable], pcm[usable:]
        if not pcm:
            return
        if channels != 1 or sample_format != "<i2" or rate < 16000:
            samples = mono_pcm16(pcm, channels, sample_format)
            if rate < 16000:
                if rate != 8000:
                    raise RuntimeError("The microphone sample rate is unsupported.")
                samples = samples.repeat(2)
            pcm = samples.tobytes()
        if not self.stream:
            self.stream = self.api.vosk_recognizer_new(self.model, max(16000, rate))
            if not self.stream:
                raise RuntimeError("The Vosk stream could not be opened.")
        # Vosk can suggest an endpoint. Keep decoding the same stream until release.
        if self.api.vosk_recognizer_accept_waveform(self.stream, pcm, len(pcm)) < 0:
            raise RuntimeError("Vosk could not decode the captured audio.")

    def get_partial(self):
        if not self.stream:
            return ""
        return json.loads(self.api.vosk_recognizer_partial_result(self.stream)).get("partial", "").strip()

    def finalize(self):
        try:
            if not self.stream:
                return ""
            return json.loads(self.api.vosk_recognizer_final_result(self.stream)).get("text", "").strip()
        finally:
            self.cancel()

    def cancel(self):
        if self.stream:
            self.api.vosk_recognizer_free(self.stream)
            self.stream = None
        self.remainder = b""

    def shutdown(self):
        self.cancel()
        if self.model:
            self.api.vosk_model_free(self.model)
            self.model = None
        self.api = None
