"""In-memory push-to-talk recording for OpenAI's completed-audio transcription."""
from io import BytesIO
import wave

from app.voice.recognizer import SpeechInputError, mono_pcm16


class GptTranscribeRecognizer:
    MAX_CAPTURE_BYTES = 12_000_000

    def __init__(self, transcribe):
        self.transcribe = transcribe
        self.pcm = bytearray()
        self.audio_format = None

    def initialize(self):
        if self.transcribe is None:
            raise SpeechInputError("GPT Transcribe needs a connected OpenAI account.")

    def start_stream(self):
        self.cancel()

    def accept_audio(self, pcm, rate, channels, sample_format):
        if len(self.pcm) + len(pcm) > self.MAX_CAPTURE_BYTES:
            raise SpeechInputError("The recording is too long for GPT Transcribe. Try a shorter recording.")
        self.audio_format = rate, channels, sample_format
        self.pcm.extend(pcm)

    def get_partial(self):
        return ""

    def finalize(self, *, cancellation=None):
        try:
            if not self.pcm:
                return ""
            rate, channels, sample_format = self.audio_format
            frame_size = channels * (2 if sample_format == "<i2" else 4)
            del self.pcm[len(self.pcm) // frame_size * frame_size:]
            pcm = (self.pcm if channels == 1 and sample_format == "<i2" else
                   mono_pcm16(self.pcm, channels, sample_format).tobytes())
            if not any(pcm):
                return ""
            with BytesIO() as payload:
                with wave.open(payload, "wb") as wav:
                    wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
                    wav.writeframes(pcm)
                return self.transcribe(payload.getvalue(), cancellation=cancellation)
        finally:
            self.cancel()

    def cancel(self):
        self.pcm.clear()
        self.audio_format = None

    def shutdown(self):
        self.cancel()
