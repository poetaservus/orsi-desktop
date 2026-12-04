"""Bridge Live media and connection events to the existing conversation worker."""
from collections import deque
import logging
from time import monotonic

from PySide6.QtCore import QObject, QTimer, Signal

from app.runtime.semantic_progress import ProgressPhase
from app.security.confidentiality import bind_recipient, capture_recipient
from app.settings.model_capabilities import model_label
from app.voice.audio import Microphone, microphone_level
from app.voice.live import LiveConnection, PCM_RATE
from app.voice.live_audio import LiveSpeaker, PcmConverter
from app.voice.orchestrator import TaskState, VoiceOrchestrator, spoken_summary


log = logging.getLogger(__name__)

_PHASES = {
    ProgressPhase.PREPARE: "Preparing the admitted request.",
    ProgressPhase.WORK: "The existing agent is working on the request.",
    ProgressPhase.REVIEW: "Checking the outcome against the request.",
    ProgressPhase.FINALIZE: "Settling the result.",
}
_TRANSCRIPT_TIMEOUT = 3.0
_IMAGE_FALLBACK_QUIET = 1.5
_APPROVAL_QUEUE_NOTICE = "The current task needs approval in the app. Resolve it there, then repeat the new request."


class LiveVoiceController(QObject):
    changed = Signal()
    caption = Signal(str)
    activity_level = Signal(float)
    dispatch = Signal()
    stop_agent = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.tasks = VoiceOrchestrator()
        self.transport = None
        self.microphone = Microphone(self)
        self.speaker = LiveSpeaker(self)
        self.microphone.audio.connect(self._input)
        self.microphone.failed.connect(self.unavailable)
        self.speaker.failed.connect(self.unavailable)
        self.timer = QTimer(self, interval=65)
        self.timer.timeout.connect(self._tick)
        self.status = ""
        self._proposals = {}
        self._image_fallback_at = None
        self._queue_notices = {}
        self._announcements = deque()
        self._unacknowledged = None
        self._pending_handoff = None
        self._pending_progress = None
        self._last_spoken_progress = (float("-inf"), "")
        self._readback = None
        self._converter = None
        self._user_until = self._assistant_until = 0.0
        self._speaking = False
        self._approval_blocked = False
        self._recipient = None

    @property
    def speaking(self):
        return self._speaking

    @property
    def connected(self):
        return self.transport is not None and self.transport.ready and self._recipient_current()

    def _recipient_current(self):
        return self._recipient is None or self._recipient == capture_recipient(self._recipient[0])

    def start(self, backend, prefs, *, personality=None, language_code="auto"):
        recipient = capture_recipient(backend)
        if self._recipient is not None and recipient != self._recipient:
            self.reset_chat()
        else:
            self.stop(immediate=True)
        self._recipient = recipient
        self.tasks.begin_connection()
        self._device = prefs.input_device
        self._set_status("Connecting to OpenAI Live…")
        self.transport = wire = LiveConnection(self, voice=prefs.live_voice, personality=personality,
                                               language_code=language_code)
        wire.started.connect(self._ready)
        wire.audio_received.connect(self._output)
        wire.user_text.connect(self._transcript)
        wire.assistant_text.connect(self.caption)
        wire.assistant_transcript.connect(self._assistant_transcript)
        wire.delegated.connect(self._delegate)
        wire.acknowledged.connect(self._acknowledge)
        wire.failed.connect(self.unavailable)
        wire.closed.connect(self._closed)
        try:
            with bind_recipient(recipient):
                backend.open_live_voice(wire, prefs.model)
        except (RuntimeError, ValueError):
            self.unavailable("The OpenAI connection is unavailable. Reconnect OpenAI or use push-to-talk.")

    def _ready(self):
        try:
            self.speaker.start()
            self.microphone.start(self._device, rate=PCM_RATE)
        except (RuntimeError, OSError):
            self.unavailable("Live audio could not start. Check your microphone and speaker, or use push-to-talk.")
            return
        if not self.connected:
            return
        self._set_status("")
        self.timer.start()
        recent = self.tasks.recent()[-3:]
        unsettled = self.tasks.pending()
        if recent or unsettled:
            snapshot = "; ".join(task.label for task in unsettled + recent)
            self.transport.update("Current chat's voice task states: " + snapshot)

    def stop(self, *, immediate=False):
        self._readback = None
        self.timer.stop()
        self.microphone.stop()
        self.speaker.stop()
        self._converter = None
        self._proposals.clear()
        self._image_fallback_at = None
        self._queue_notices.clear()
        self.tasks.clear_dialogue()
        self._pending_handoff = None
        self._pending_progress = None
        self._last_spoken_progress = (float("-inf"), "")
        self._user_until = self._assistant_until = 0.0
        self._speaking = False
        if self.transport is not None:
            self.transport.stop(immediate=immediate)
        self.activity_level.emit(0.0)

    def reset_chat(self):
        self.stop(immediate=True)
        self.tasks = VoiceOrchestrator()
        self._approval_blocked = False
        self._announcements.clear()
        self._unacknowledged = None

    def unavailable(self, message):
        self._set_status(message)
        self.stop(immediate=True)

    def _closed(self, metrics):
        wire, self.transport = self.transport, None
        if wire is not None:
            wire.deleteLater()
        self.stop()
        self._unacknowledged = None
        log.info("Live voice session diagnostics: %s", metrics)
        self.changed.emit()

    def _input(self, pcm):
        if not self.connected or self.microphone.format is None:
            return
        if self._converter is None:
            rate, channels, sample_format = self.microphone.format
            self._converter = PcmConverter(rate, PCM_RATE, channels, sample_format)
        data = self._converter.convert(pcm)
        level = microphone_level(data, "<i2")
        # The microphone can pick up Live's reply during playback.
        if not self._speaking:
            self.activity_level.emit(level)
            if level >= 0.12:
                now = monotonic()
                self._user_until = now + 0.42
                if self._image_fallback_at is not None:
                    self._image_fallback_at = now + _IMAGE_FALLBACK_QUIET
        if self.connected:
            self.transport.input_audio(data)

    def _output(self, pcm):
        level = microphone_level(pcm, "<i2")
        if level:
            self._assistant_until = monotonic() + 0.4
            self._set_speaking(True)
        # Preserve provider silence to keep the audio stream continuous.
        self.speaker.play(pcm, level=level)

    def _transcript(self, delta):
        if not self.tasks.transcript(delta, privacy_only=self._approval_blocked):
            return
        now = monotonic()
        self._image_fallback_at = now + _IMAGE_FALLBACK_QUIET
        self._user_until = max(self._user_until, now + 0.42)
        for key, (proposal, due, deadline) in self._proposals.items():
            if delta.start_ms <= proposal.offset_ms + 350:
                self._proposals[key] = proposal, min(now + 0.28, deadline), deadline

    def _assistant_transcript(self, delta):
        if not self._approval_blocked:
            self.tasks.transcript(delta, assistant=True)

    def _delegate(self, proposal):
        if not self._recipient_current() or proposal.id in self._proposals:
            return
        if self._approval_blocked:
            self.transport.update(_APPROVAL_QUEUE_NOTICE, proposal.id)
            self._queue_announcement(self.tasks.connection, proposal.id, _APPROVAL_QUEUE_NOTICE)
            return
        if len(self._proposals) >= 4:
            notice = "The app could not queue this request. Try again after the other work settles."
            self.transport.update(notice, proposal.id)
            self._queue_announcement(self.tasks.connection, proposal.id, notice)
            return
        # Cancel the provider's automatic acknowledgment while matching speech locally.
        self.transport.update("", proposal.id)
        now = monotonic()
        self._proposals[proposal.id] = proposal, now + 0.35, now + _TRANSCRIPT_TIMEOUT

    def _tick(self):
        if not self._recipient_current():
            self.reset_chat()
            self._set_status("The OpenAI connection changed. Reconnect Live to continue.")
            return
        now = monotonic()
        proposals = sorted(self._proposals.items(), key=lambda item: item[1][0].offset_ms)
        for key, (proposal, due, deadline) in proposals:
            if now < deadline and (now < due or now < self._user_until):
                break
            result = self.tasks.propose(proposal, wait_for_transcript=now < deadline)
            if result is None:
                # A later delegation must not consume speech before this one is resolved.
                break
            self._proposals.pop(key)
            task, reason = result
            if task is not None:
                self._task_queued(task, "The app queued the request for the selected chat model.")
            elif reason:
                self._queue_announcement(self.tasks.connection, proposal.id, reason)
        if (self._image_fallback_at is not None and not self._proposals and not self._approval_blocked
                and now >= max(self._image_fallback_at, self._user_until)):
            self._image_fallback_at = None
            task, reason = self.tasks.propose_image_from_speech()
            if task is not None:
                self._task_queued(task, "The app queued the image request. Wait for its outcome before reporting an image.")
            elif reason:
                self._queue_announcement(self.tasks.connection, None, reason)
        speech_pending = self.speaker.speech_pending
        if now >= self._assistant_until and not speech_pending:
            self._set_speaking(False)
        if self._speaking:
            self.activity_level.emit(self.speaker.output_level)
        self.pump()
        if now >= max(self._user_until, self._assistant_until) and not speech_pending:
            self._announce(now)

    def _task_queued(self, task, note):
        self._queue_notices[task.id] = task.delegation_id
        self._send_state(task, note)

    def pump(self):
        # MainWindow checks admission availability before calling start_next.
        if self.tasks.active_id is None and self.tasks.pending():
            self.dispatch.emit()

    def begin_task(self):
        if not self._recipient_current():
            self.reset_chat()
            return None
        task = self.tasks.start_next()
        if task is not None:
            self._queue_notices.pop(task.id, None)
            self._last_spoken_progress = (float("-inf"), "")
            self._send_state(task, "The app is preparing to send this task.")
        return task

    def handoff(self, task, worker_model):
        if self.connected and task.connection == self.tasks.connection and task.id == self.tasks.active_id:
            self._pending_handoff = task.id, model_label(worker_model) or "the selected chat model"

    def progress(self, task_id, phase):
        old = self.tasks.tasks.get(task_id)
        if old is not None and old.phase != phase:
            self._send_state(self.tasks.progress(task_id, phase), _PHASES[phase])

    def narrate(self, task_id, note):
        if not self.connected or not self.tasks.allows_worker_progress(task_id):
            return
        # Screen the full note before shortening could hide part of a credential or path.
        summary = spoken_summary(self.transport.protect_commentary(note, omit_blocked=True))
        if summary and summary != self._last_spoken_progress[1]:
            self._pending_progress = task_id, summary

    def approval(self, task_id, waiting):
        if task_id == self.tasks.active_id:
            self._approval_blocked = waiting
            if waiting:
                for delegation_id in self._proposals:
                    self._queue_announcement(self.tasks.connection, delegation_id, _APPROVAL_QUEUE_NOTICE)
                self._proposals.clear()
                self._image_fallback_at = None
                self.tasks.clear_transcript()
        note = ("The application is waiting for approval in the chat interface. Speech does not authorize it."
                if waiting else "The approval dialog closed. Await the settled task outcome.")
        self._send_state(self.tasks.approval(task_id, waiting), note)

    def cancel(self, task_id):
        task = self.tasks.cancel(task_id)
        if task is not None and task.state == TaskState.STOPPING:
            self._send_state(task, "Cancellation was requested. Wait for the app to report the outcome.")
            self.stop_agent.emit(task_id)
        elif task is not None:
            self._settled(task)

    def revise(self, task_id, request):
        task = self.tasks.revise(task_id, request)
        if task is None:
            return False
        self.changed.emit()
        if task.state == TaskState.STOPPING:
            self.stop_agent.emit(task.id)
        return True

    def settle(self, task_id, status, result="", *, error=False, needs_input=False, image_ready=False):
        task = self.tasks.settle(task_id, status, result, error=error, needs_input=needs_input,
                                 image_ready=image_ready)
        if task is not None:
            self._approval_blocked = False
            self._settled(task, image_ready=image_ready)

    def _settled(self, task, *, image_ready=False):
        self._queue_notices.pop(task.id, None)
        if self._pending_handoff is not None and self._pending_handoff[0] == task.id:
            self._pending_handoff = None
        if self._pending_progress is not None and self._pending_progress[0] == task.id:
            self._pending_progress = None
        note = "Image generated. See chat for details." if image_ready and task.state == TaskState.COMPLETED else (
            f"{task.label}. See chat for details.")
        self._queue_announcement(task.connection, task.delegation_id, note)
        self.changed.emit()

    def _readback_task(self, task_id):
        task = self.tasks.tasks.get(task_id)
        if self.connected and task is not None and task.state == TaskState.COMPLETED and task.result:
            return task

    def can_readback(self, task_id):
        return self._readback_task(task_id) is not None

    def readback_preview(self, task_id):
        """Reserve one review of the exact excerpt on the current connection."""
        task = self._readback_task(task_id)
        excerpt = self.transport.protect_commentary(task.result) if task is not None else ""
        self._readback = (self.transport, task, excerpt) if excerpt else None
        return self._readback

    def send_approved_readback(self, preview):
        if preview is None or preview is not self._readback:
            return False
        self._readback = None
        transport, task, excerpt = preview
        if self.transport is not transport or self._readback_task(task.id) is not task:
            return False
        origin = task.delegation_id if task.connection == self.tasks.connection else None
        # Send once. This authorization is never queued for reconnect or retry.
        return transport.update(excerpt, origin, speak=True) is not None

    def _queue_announcement(self, connection, delegation_id, content):
        if len(self._announcements) >= 12:
            # Preserve the in-flight head while retaining the latest outcomes.
            del self._announcements[1]
        self._announcements.append((connection, delegation_id, content))

    def _send_state(self, task, note):
        if task is not None:
            if self.connected:
                origin = task.delegation_id if task.connection == self.tasks.connection else None
                self.transport.update(f"{task.label}. {note}", origin)
            self.changed.emit()

    def _announce(self, now):
        if not self.connected:
            return
        if self._unacknowledged is not None:
            if now - self._unacknowledged[1] >= 8:
                self.unavailable("Live could not confirm delivery. Reconnect for the task update, or see chat.")
            return
        if not self._announcements:
            if self._queue_notices:
                task_id, origin = next(iter(self._queue_notices.items()))
                if self.transport.update("Your request is queued. It will start when the worker is free.", origin, speak=True):
                    del self._queue_notices[task_id]
                    self._assistant_until = now + 0.65
            else:
                self._announce_active_task(now)
            return
        connection, delegation_id, content = self._announcements[0]
        event_id = self.transport.update(content, delegation_id if connection == self.tasks.connection else None, speak=True)
        if event_id is not None:
            self._unacknowledged = event_id, now

    def _announce_active_task(self, now):
        task = self.tasks.tasks.get(self.tasks.active_id)
        if task is None or task.state not in (TaskState.RUNNING, TaskState.APPROVAL):
            return
        origin = task.delegation_id if task.connection == self.tasks.connection else None
        if self._pending_handoff is not None and self._pending_handoff[0] == task.id:
            worker = self._pending_handoff[1]
            if self.transport.update(f"I'm sending your request to {worker}.", origin, speak=True):
                self._pending_handoff = None
                self._assistant_until = now + 0.65
            return
        if self._pending_progress is None:
            return
        task_id, text = self._pending_progress
        if not self.tasks.allows_worker_progress(task_id):
            self._pending_progress = None
            return
        if now - self._last_spoken_progress[0] < 12:
            return
        self._pending_progress = None
        if self.transport.update("Progress while the task is still running: " + text, origin, speak=True):
            self._last_spoken_progress = now, text
            self._assistant_until = now + 0.65

    def _acknowledge(self, event_id):
        if self._unacknowledged is not None and event_id == self._unacknowledged[0]:
            self._unacknowledged = None
            self._announcements.popleft()
            # Allow Live to start speaking before asking it to announce again.
            self._assistant_until = max(self._assistant_until, monotonic() + 0.65)

    def _set_status(self, status):
        self.status = status
        self.changed.emit()

    def _set_speaking(self, speaking):
        if speaking != self._speaking:
            self._speaking = speaking
            self.changed.emit()
