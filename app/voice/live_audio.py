"""Bounded Qt PCM playback and continuous format conversion for Live."""
from collections import deque
from time import monotonic

import numpy as np
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtMultimedia import QAudioFormat, QAudioSink, QMediaDevices, QtAudio

from app.voice.live import PCM_RATE
from app.voice.recognizer import mono_pcm16


_OUTPUT_BUFFER_US = 350_000
_PREFILL_US = 270_000
_MAX_PREFILL_SECONDS = 0.35


class PcmConverter:
    def __init__(self, input_rate, output_rate, channels=1, sample_format="<i2", output_channels=1):
        self.step = input_rate / output_rate
        self.channels, self.sample_format, self.output_channels = channels, sample_format, output_channels
        self.frame_size = channels * np.dtype(sample_format).itemsize
        self.tail = b""
        self.last = None
        self.position = 0.0

    def convert(self, pcm):
        pcm = self.tail + pcm
        size = len(pcm) // self.frame_size * self.frame_size
        self.tail = pcm[size:]
        if not size:
            return b""
        data = pcm[:size]
        if self.channels == 1 and self.sample_format == "<i2":
            if self.step == 1 and self.output_channels == 1:
                return data
            samples = np.frombuffer(data, dtype="<i2")
        else:
            samples = mono_pcm16(data, self.channels, self.sample_format)
        if self.step != 1:
            if self.last is not None:
                samples = np.concatenate((self.last, samples))
            self.last = samples[-1:]
            stop = len(samples) - 1
            points = np.arange(self.position, stop, self.step)
            samples = np.interp(points, np.arange(len(samples)), samples).astype("<i2")
            self.position += len(points) * self.step - stop
        return samples.repeat(self.output_channels).tobytes()


class LiveSpeaker(QObject):
    failed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.sink = self.io = None
        self.buffer = bytearray()
        self.timer = QTimer(self, interval=10)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self._write)
        self._prime_until = 0.0
        self._accepted_bytes = self._speech_end_us = 0
        self._levels = deque(maxlen=512)

    @property
    def speech_pending(self):
        return (self.sink is not None and self._speech_end_us > 0
                and self.sink.processedUSecs() + 1_000 < self._speech_end_us)

    @property
    def output_level(self):
        if self.sink is None or not self._levels:
            return 0.0
        played_us = self.sink.processedUSecs()
        while self._levels and self._levels[0][1] <= played_us:
            self._levels.popleft()
        if self._levels and self._levels[0][0] < played_us:
            return self._levels[0][2]
        return 0.0

    def start(self):
        device = QMediaDevices.defaultAudioOutput()
        if device.isNull():
            raise RuntimeError("No audio output is available. Use push-to-talk or chat.")
        fmt = QAudioFormat()
        fmt.setSampleRate(PCM_RATE)
        fmt.setChannelCount(1)
        fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)
        if not device.isFormatSupported(fmt):
            preferred = device.preferredFormat()
            fmt.setSampleRate(preferred.sampleRate())
            fmt.setChannelCount(preferred.channelCount())
        if not device.isFormatSupported(fmt):
            raise RuntimeError("The audio output format is unsupported. Use push-to-talk or chat.")
        self.sink = QAudioSink(device, fmt, self)
        self._format = fmt
        self.sink.setBufferSize(fmt.bytesForDuration(_OUTPUT_BUFFER_US))
        self._prefill = fmt.bytesForDuration(_PREFILL_US)
        self.limit = fmt.bytesForDuration(2_000_000)
        self.converter = PcmConverter(PCM_RATE, fmt.sampleRate(), output_channels=fmt.channelCount())
        self.io = self.sink.start()
        if self.io is None or self.sink.error() != QtAudio.Error.NoError:
            self.stop()
            raise RuntimeError("Audio output could not start. Use push-to-talk or chat.")

    def play(self, pcm, *, level=0.0):
        if self.io is None:
            return
        data = self.converter.convert(pcm)
        if not data:
            return
        if len(data) + len(self.buffer) > self.limit:
            self.failed.emit("Live audio playback fell behind. Reconnect to try again.")
            return
        if (not self.buffer and self.sink.state() == QtAudio.State.IdleState
                and self.sink.bytesFree() >= self.sink.bufferSize()):
            # Live can deliver 100 ms per packet. Starting on one packet makes
            # ordinary arrival jitter audible as a gap.
            self._prime_until = monotonic() + _MAX_PREFILL_SECONDS
        self.buffer.extend(data)
        end = self._accepted_bytes + len(data)
        if level:
            start_us = self._format.durationForBytes(self._accepted_bytes)
            self._speech_end_us = self._format.durationForBytes(end)
            self._levels.append((start_us, self._speech_end_us, level))
        self._accepted_bytes = end
        self._write()
        if self.buffer and self.io is not None and not self.timer.isActive():
            self.timer.start()

    def _write(self):
        if self.buffer and self.io is not None:
            if self.sink.state() == QtAudio.State.StoppedState:
                self.failed.emit("Audio output stopped. Reconnect to try again.")
                return
            if len(self.buffer) < self._prefill and monotonic() < self._prime_until:
                return
            self._prime_until = 0.0
            size = min(len(self.buffer), self.sink.bytesFree())
            if size > 0:
                written = self.io.write(bytes(self.buffer[:size]))
                if written < 0:
                    self.failed.emit("Audio output stopped. Reconnect to try again.")
                    return
                del self.buffer[:written]
        if not self.buffer:
            self.timer.stop()

    def stop(self):
        self.buffer.clear()
        self._prime_until = 0.0
        self._accepted_bytes = self._speech_end_us = 0
        self._levels.clear()
        self.timer.stop()
        sink, self.sink, self.io = self.sink, None, None
        if sink is not None:
            sink.reset()
            sink.deleteLater()
