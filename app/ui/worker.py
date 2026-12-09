from __future__ import annotations

import logging
from threading import Event, Lock
from uuid import uuid4

from PySide6.QtCore import QObject, QThread, Signal, Slot
from app.inference.completion import CompletionMetadata, CompletionText, IncompleteResponseError, AgentStoppedError
from app.inference.attachments import attachment_references
from app.conversation.questions import present_questions
from app.runtime.cancellation import CancellationSource
from app.security.confidentiality import bind_recipient, capture_recipient
from app.runtime.semantic_progress import ProgressEvent, NarrativeEvent, attention_event


log = logging.getLogger(__name__)


class HistoryWorker(QObject):
    """Read history catalog/display pages away from the interface thread."""
    finished = Signal(object)
    failed = Signal()

    def __init__(self, service, session_id=None, *, cursor=None):
        super().__init__()
        self.service, self.session_id = service, session_id
        self.cursor = cursor
        self.cancelled = Event()

    def cancel(self):
        self.cancelled.set()

    @Slot()
    def run(self):
        try:
            if self.cancelled.is_set():
                return
            if self.session_id is None:
                result = self.service.list_sessions(cancelled=self.cancelled)
            else:
                result = self.service.read_session_page(self.session_id, cursor=self.cursor, cancelled=self.cancelled)
                result["prepend"] = self.cursor is not None
            if not self.cancelled.is_set():
                self.finished.emit(result)
        except Exception as exc:
            if not self.cancelled.is_set():
                log.warning("Conversation history read failed (%s).", type(exc).__name__)
                self.failed.emit()
        finally:
            # quit() is thread-safe and also releases a cancelled listing.
            QThread.currentThread().quit()


class NewSessionWorker(QObject):
    """Preserve the old chat and create its replacement off the interface thread."""
    finished = Signal(object)
    failed = Signal(object)

    def __init__(self, service, *, directory=None, session_id=None):
        super().__init__()
        self.service = service
        self.directory = directory
        self.session_id = session_id

    @Slot()
    def run(self):
        try:
            if callable(getattr(self.service, "restore_session", None)):
                self.service.new_session(preserve_history=True, directory=self.directory, session_id=self.session_id)
            else:
                self.service.new_session()
                if self.directory is not None:
                    self.service.select_directory(self.directory)
            self.finished.emit(getattr(getattr(self.service, "store", None), "session_id", None))
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            # Closing/profile drain must not depend on a queued GUI quit callback.
            QThread.currentThread().quit()


class StatusWorker(QObject):
    """Read-only native dashboard; no turn admission or inference callbacks."""
    finished = Signal(object)
    failed = Signal(object)

    def __init__(self, service, *, context=None, fresh=False):
        super().__init__()
        self.service, self.context, self.fresh = service, context, fresh

    @Slot()
    def run(self):
        try:
            self.finished.emit(self.service.status_dashboard(context=self.context, fresh=self.fresh))
        except Exception:
            log.warning("Native status snapshot unavailable.")
            self.failed.emit("Runtime status is unavailable. Try Refresh again.")
        finally:
            QThread.currentThread().quit()


class AnswerVisualizationWorker(QObject):
    """Convert an existing answer without admitting another agent turn."""

    finished = Signal(object)
    failed = Signal(object)

    def __init__(self, service, message_key):
        super().__init__()
        self.service, self.message_key = service, message_key
        self._recipient = capture_recipient(getattr(service, "inference", None))

    @Slot()
    def run(self):
        from app.runtime.cancellation import TaskCancelled
        try:
            with bind_recipient(self._recipient):
                self.finished.emit(self.service.visualize_answer(self.message_key))
        except TaskCancelled:
            self.failed.emit("Visualization stopped. You can try again.")
        except ValueError as error:
            self.failed.emit(str(error))
        except Exception:
            self.failed.emit("Could not visualize this answer. You can try again.")


class ConversationWorker(QObject):
    """Run one conversation turn away from the GUI event loop."""

    finished = Signal(object)
    failed = Signal(object)
    activity = Signal(str)
    text_updated = Signal(str)
    skill_used = Signal(str)
    admitted = Signal()
    draft_rejected = Signal()
    progress = Signal(object)
    narrative = Signal(object)
    history_cursor = Signal(object)
    context_updated = Signal(object)

    def __init__(self, service, message: str, *, skill_name: str | None = None, attachments=(), report_admission=False,
                 narrative_enabled=False, resume_session_id=None, working_directory=None, working_directory_changed=False,
                 history_anchor=None, resume_task=False, voice_task_id=None, voice_context=()):
        super().__init__()
        self.service = service
        self._recipient = capture_recipient(getattr(service, "inference", None))
        self.resume_session_id = resume_session_id
        self.working_directory = working_directory
        self.working_directory_changed = working_directory_changed
        self.history_anchor = history_anchor
        self.message = message
        self.resume_task = resume_task
        self.voice_task_id = voice_task_id
        self.voice_context = voice_context
        self.voice_cancellation = CancellationSource() if voice_task_id is not None else None
        self.skill_name = skill_name
        self.attachments = attachment_references(attachments)
        self._admitted = False
        self._report_admission = report_admission
        self.task_id = uuid4().hex
        self.run_id = uuid4().hex
        self.attention = None
        self.status = None
        self._start_lock = Lock()
        self._started = False
        self._narrative_enabled = narrative_enabled

    def _report_progress(self, phase):
        self.progress.emit(ProgressEvent(self.task_id, self.run_id, phase))

    def _report_narrative(self, item):
        self.narrative.emit(NarrativeEvent(self.task_id, self.run_id, item))

    def _mark_admitted(self):
        self._admitted = True
        self.admitted.emit()

    def _restore_unadmitted(self):
        if (self.attachments or self._report_admission) and not self._admitted and getattr(self.service, 'supports_admission_reporting', False) is True:
            self.draft_rejected.emit()

    def _report_history_cursor(self):
        if self.resume_session_id is None:
            return
        try:
            if self.resume_session_id != self.service.store.session_id:
                return
            page = self.service.read_session_page(self.resume_session_id)
            if self.history_anchor is not None:
                page["next_cursor"] = self.service.store.history_cursor_before(self.history_anchor)
            self.history_cursor.emit(page)
        except Exception:
            pass  # Paging metadata cannot change a settled turn outcome.

    @Slot()
    def run(self) -> None:
        # A queued worker owns exactly one submission, even if started twice.
        with self._start_lock:
            if self._started:
                return
            self._started = True
        invoked = False
        error = False
        try:
            if self.resume_session_id is not None:
                if self.resume_session_id != self.service.store.session_id:
                    self.service.restore_session(self.resume_session_id)
                if self.working_directory_changed and self.service.selected_directory != self.working_directory:
                    self.service.select_directory(self.working_directory, keep_pending_chat=True)
            kwargs = {}
            if self.voice_cancellation is not None:
                kwargs["cancellation_source"] = self.voice_cancellation
            if self.voice_context:
                kwargs["voice_context"] = self.voice_context
            if self.attachments:
                kwargs["attachments"] = self.attachments
            if (self.attachments or self._report_admission) and getattr(self.service, 'supports_admission_reporting', False) is True:
                kwargs['admission_observer'] = self._mark_admitted
            if self.skill_name is not None:
                kwargs["skill_name"] = self.skill_name
            if getattr(self.service, "supports_text_streaming", False) is True:
                kwargs["text_observer"] = self.text_updated.emit
            if getattr(self.service, "supports_skill_reporting", False) is True:
                kwargs["skill_observer"] = self.skill_used.emit
            if getattr(self.service, "supports_progress_reporting", False) is True:
                kwargs["progress_observer"] = self._report_progress
            if getattr(self.service, "supports_context_reporting", False) is True:
                kwargs["context_observer"] = self.context_updated.emit
            if self._narrative_enabled and getattr(self.service, "supports_narrative_reporting", False) is True:
                kwargs["narrative_observer"] = self._report_narrative
                if self.voice_task_id is not None:
                    kwargs["live_delegated"] = True
            with bind_recipient(self._recipient):
                invoked = True
                response = (self.service.resume_pending_task(self.activity.emit, **kwargs) if self.resume_task else
                            self.service.run(self.message, self.activity.emit, **kwargs))
            if isinstance(response, str) and getattr(response, "completion", None) is not None:
                if response.completion.incomplete and not response.strip():
                    raise IncompleteResponseError("The response was cut off.", response.completion,
                                                  history=response.completion_history)
            if response is None or not str(response).strip():
                raise RuntimeError("O.R.S.I finished processing, but returned an empty response.")
        except (IncompleteResponseError, AgentStoppedError) as exc:
            error = True
            from app.conversation.interactive import present_interactive
            stopped = CompletionText(exc.partial_text or str(exc), exc.completion,
                exc.completion_history, status_message=str(exc) if exc.partial_text else None)
            stopped = present_interactive(stopped, requested=getattr(self.service, "_irui_requested", False), completed=False)
            response = present_questions(stopped, allow_forms=False)
        except Exception as exc:
            error = True
            log.exception("A conversation turn failed in the UI worker.")
            from app.vault.types import VaultError
            from app.vault.profiles import public_error
            message = public_error(exc) if isinstance(exc, VaultError) else str(exc)
            completion = getattr(exc, "completion", None)
            if isinstance(completion, CompletionMetadata) and completion.request_phase == "image_generation":
                message = CompletionText(message, completion, getattr(exc, "completion_history", None))
            response = message
        if invoked:
            self.status = getattr(self.service, "turn_status", None)
        self.attention = attention_event(response, status=self.status, error=error)
        self._restore_unadmitted()
        self._report_history_cursor()
        signal = self.failed if error else self.finished
        signal.emit(response)


class ModelSwitchWorker(QObject):
    finished = Signal()
    failed = Signal(str)

    def __init__(self, service, model_id: str):
        super().__init__()
        self.service, self.model_id = service, model_id

    @Slot()
    def run(self):
        try:
            self.service.select_local_model(self.model_id)
            self.finished.emit()
        except Exception as exc:
            log.warning("Local model selection failed: %s", type(exc).__name__)
            self.failed.emit(str(exc))
