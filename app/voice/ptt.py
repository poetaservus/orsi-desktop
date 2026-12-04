"""Push-to-talk input state, independent of conversation and model routing."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import Enum, auto
from threading import Condition

from PySide6.QtCore import QObject, QTimer, Qt, Signal, Slot

from app.runtime.cancellation import CancellationSource
from app.voice.audio import Microphone, microphone_level
from app.voice.gpt_transcribe import GptTranscribeRecognizer
from app.voice.recognizer import SpeechInputError, StreamingRecognizer, VoskRecognizer


class State(Enum):
    LOADING = auto()
    IDLE = auto()
    RECORDING = auto()
    FINALIZING = auto()
    SUBMITTING = auto()
    CANCELLED = auto()
    ERROR = auto()


@dataclass
class Capture:
    _pending: bytearray = field(default_factory=bytearray)
    _available: Condition = field(default_factory=Condition)
    _format: tuple[int, int, str] | None = None
    _released: bool = False
    _cancelled: bool = False
    _cancellation: CancellationSource = field(default_factory=CancellationSource)
    partial: str = ""

    def append(self, data: bytes, audio_format: tuple[int, int, str]) -> bool:
        rate, channels, sample_format = audio_format
        bytes_per_second = rate * channels * (2 if sample_format == "<i2" else 4)
        with self._available:
            # Bound the backlog by audio duration, independent of callback size.
            if len(self._pending) + len(data) > 30 * bytes_per_second:
                return False
            self._format = audio_format
            self._pending.extend(data)
            self._available.notify()
            return True

    def release(self):
        with self._available:
            self._released = True
            self._available.notify()

    def cancel(self):
        with self._available:
            self._cancelled = True
            self._cancellation.cancel()
            self._pending.clear()
            self._available.notify()

    def run(self, recognizer: StreamingRecognizer):
        recognizer.start_stream()
        try:
            while True:
                with self._available:
                    self._available.wait_for(lambda: self._pending or self._released or self._cancelled)
                    if self._cancelled:
                        return ""
                    if not self._pending:
                        break
                    rate, channels, sample_format = self._format
                    # Coalesce callbacks already waiting without delaying fresh audio.
                    batch_size = (rate // 10) * channels * (2 if sample_format == "<i2" else 4)
                    chunk = bytes(self._pending[:batch_size])
                    del self._pending[:batch_size]
                    show_partial = not self._released
                recognizer.accept_audio(chunk, rate, channels, sample_format)
                if show_partial:
                    self.partial = recognizer.get_partial()
            if isinstance(recognizer, GptTranscribeRecognizer):
                return recognizer.finalize(cancellation=self._cancellation.token)
            return recognizer.finalize()
        finally:
            recognizer.cancel()


class PushToTalk(QObject):
    changed = Signal(object, str)
    input_level = Signal(float)
    completed = Signal(object)

    def __init__(self, parent, submit, *, recognizer_factory=VoskRecognizer, microphone_factory=Microphone):
        super().__init__(parent)
        self.submit = submit
        self.recognizer_factory = recognizer_factory
        self.microphone = microphone_factory(self)
        self.microphone.audio.connect(self._audio)
        self.microphone.failed.connect(self._capture_error)
        self.timer = QTimer(self, interval=30)
        self.timer.timeout.connect(self._show_partial)
        self.completed.connect(self._settled, Qt.ConnectionType.QueuedConnection)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="orsi-stt")
        self.state = State.IDLE
        self.recognizer = self.capture = self.future = self.preferences = None
        self.transcript = ""
        self.error = ""
        self._closed = False
        self._shutdown_complete = None
        self._ready = False

    def enable(self, preferences):
        self.disable()
        self.preferences = preferences
        self.recognizer = self.recognizer_factory(preferences.model)
        self._ready = False
        self._update(State.LOADING)
        self._run(self.recognizer.initialize)

    def disable(self):
        self.cancel()
        self.timer.stop()
        if self.recognizer is not None:
            self.executor.submit(self.recognizer.shutdown)
        self.recognizer = self.preferences = self.future = self.capture = None
        self.error = ""
        self._update(State.IDLE)

    def shutdown(self):
        if self._closed:
            return
        self.disable()
        self._closed = True
        self._shutdown_complete = self.executor.submit(lambda: None)
        self.executor.shutdown(wait=False)

    def drain(self):
        if self._shutdown_complete is not None:
            self._shutdown_complete.result(timeout=30)
            self.executor.shutdown(wait=True)

    def press(self):
        if not self._ready or self.preferences is None or self.future is not None:
            return
        if self.state not in (State.IDLE, State.ERROR):
            return
        self.error = ""
        self.capture = Capture()
        self._update(State.RECORDING)
        self._run(self.capture.run, self.recognizer)
        try:
            self.microphone.start(self.preferences.input_device)
        except Exception:
            self._capture_error("The selected microphone could not start. Check the device and Windows microphone permissions.")
        if self.state is State.RECORDING:
            self.timer.start()

    def release(self):
        if self.state is not State.RECORDING:
            return
        self.timer.stop()
        try:
            tail = self.microphone.stop(flush=True)
        except RuntimeError:
            self._capture_error("The microphone stopped before the final audio could be read.")
            return
        if tail:
            self._audio(tail)
        if self.state is State.RECORDING:
            self.capture.release()
            self._update(State.FINALIZING, self.transcript)

    def cancel(self):
        if self.capture is not None and self.state in (State.RECORDING, State.FINALIZING):
            self._abort()
            self._update(State.CANCELLED)

    def _abort(self):
        self.timer.stop()
        self.microphone.stop()
        self.capture.cancel()

    def _audio(self, data):
        if self.state is not State.RECORDING:
            return
        if not self.capture.append(data, self.microphone.format):
            self._capture_error("Speech recognition is over 30 seconds behind. Try a shorter recording.")
            return
        self.input_level.emit(microphone_level(data, self.microphone.format[2]))

    def _capture_error(self, error):
        if self.state is State.RECORDING:
            self._abort()
            self.error = error
            self._update(State.ERROR)

    def _run(self, operation, *args):
        self.future = self.executor.submit(operation, *args)
        self.future.add_done_callback(self._notify_completion)

    def _notify_completion(self, future):
        try:
            self.completed.emit(future)
        except RuntimeError:
            # The native work may finish after the window is destroyed.
            pass

    def _show_partial(self):
        partial = self.capture.partial
        if partial != self.transcript:
            self._update(State.RECORDING, partial)

    @Slot(object)
    def _settled(self, future):
        if future is not self.future:
            return
        self.timer.stop()
        self.future = None
        self.capture = None
        if self.state is State.CANCELLED:
            self._update(State.IDLE)
            return
        if self.state is State.ERROR:
            return
        try:
            final = future.result()
        except Exception as exc:
            self.microphone.stop()
            self.error = (str(exc) if isinstance(exc, SpeechInputError)
                          or (self.state is State.LOADING and type(exc) is RuntimeError) else
                          "Speech recognition failed. Try again or check the selected speech pack.")
            self._update(State.ERROR)
            return
        if self.state is State.FINALIZING and final:
            self._update(State.SUBMITTING, final)
            try:
                submitted = self.submit(final)
            except Exception:
                submitted = False
            if not submitted:
                self.error = "The transcript could not be sent."
                self._update(State.ERROR, final)
                return
        if self.state is State.LOADING:
            self._ready = True
        self.error = "No speech recognized." if final == "" else ""
        self._update(State.IDLE)

    def _update(self, state, transcript=""):
        self.state, self.transcript = state, transcript
        self.changed.emit(state, transcript)
