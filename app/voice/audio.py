"""Asynchronous Qt microphone input and a display-only PCM level meter."""
from math import isfinite, log10, sqrt
from struct import Struct
from time import monotonic

from PySide6.QtCore import QObject, QTimer, Signal, Slot
from PySide6.QtMultimedia import QAudioFormat, QAudioSource, QMediaDevices, QtAudio


_METER_FORMATS = {"<i2": (Struct("<h"), 32768), "<i4": (Struct("<i"), 2147483648),
                  "<f4": (Struct("<f"), 1)}


def microphone_level(pcm, sample_format):
    """Map the most recent samples from -48 to -12 dBFS into brightness."""
    sample, full_scale = _METER_FORMATS[sample_format]
    end = len(pcm) // sample.size * sample.size
    recent = memoryview(pcm)[max(0, end - 2048 * sample.size):end]
    if not recent:
        return 0.0
    mean_square = sum(value * value for value, in sample.iter_unpack(recent)) / (len(recent) // sample.size)
    if mean_square <= 0 or not isfinite(mean_square):
        return 0.0
    db = 20 * log10(sqrt(mean_square) / full_scale)
    return max(0.0, min(1.0, (db + 48) / 36))


def device_key(device):
    return bytes(device.id()).hex()


def input_devices():
    return [(device.description(), device_key(device)) for device in QMediaDevices.audioInputs()]


class Microphone(QObject):
    audio = Signal(bytes)
    failed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.source = self.io = None
        self.format = None
        self._last_data = 0
        self._watchdog = QTimer(self, interval=250)
        self._watchdog.timeout.connect(self._check_stream)

    def start(self, device_id, *, rate=16000):
        device = (QMediaDevices.defaultAudioInput() if device_id is None else
                  next((d for d in QMediaDevices.audioInputs() if device_key(d) == device_id), None))
        if device is None or device.isNull():
            raise RuntimeError("The selected microphone is unavailable.")
        fmt = QAudioFormat()
        fmt.setSampleRate(rate)
        fmt.setChannelCount(1)
        fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)
        if not device.isFormatSupported(fmt):
            fmt = device.preferredFormat()
        sample_format = {
            QAudioFormat.SampleFormat.Int16: "<i2",
            QAudioFormat.SampleFormat.Int32: "<i4",
            QAudioFormat.SampleFormat.Float: "<f4",
        }.get(fmt.sampleFormat())
        if not sample_format or not fmt.isValid():
            raise RuntimeError("The selected microphone uses an unsupported format.")
        self.format = fmt.sampleRate(), fmt.channelCount(), sample_format
        self.source = QAudioSource(device, fmt, self)
        self.io = self.source.start()
        if self.io is None or self.source.error() != QtAudio.Error.NoError:
            self.stop()
            raise RuntimeError("The microphone could not start.")
        self._last_data = monotonic()
        self.io.readyRead.connect(self._read)
        self.source.stateChanged.connect(self._state_changed)
        self._watchdog.start()
        self._read()

    def _read(self):
        if self.io is not None and self.sender() in (None, self.io):
            try:
                data = bytes(self.io.readAll())
            except RuntimeError:
                self.failed.emit("The microphone disconnected or stopped.")
                return
            if data:
                self._last_data = monotonic()
                self.audio.emit(data)

    @Slot()
    def _state_changed(self):
        # Read the native state directly. Some PySide builds cannot marshal
        # the signal's legacy QAudio::State argument into Python.
        if (self.source is not None and self.sender() is self.source
                and self.source.state() == QtAudio.State.StoppedState):
            self.failed.emit("The microphone disconnected or stopped.")

    def _check_stream(self):
        if monotonic() - self._last_data > 2:
            self.failed.emit("The microphone stopped delivering audio.")

    def stop(self, *, flush=False):
        source, io = self.source, self.io
        self.source = self.io = None
        self._watchdog.stop()
        if source is None:
            return b""
        try:
            if flush and io is not None:
                # Suspend preserves buffered PCM. Stop invalidates the QIODevice.
                source.suspend()
                return bytes(io.readAll())
            return b""
        finally:
            source.stop()
            source.deleteLater()
