"""Bounded, content-free encrypted diagnostics while a profile is selected."""
from collections import deque
import logging
from time import time

from app.state.storage import JsonStore
from app.inference.openai_diagnostics import safe_stream_event
from app.vault.types import VaultLocked
from app.agent.review_diagnostics import safe_review_event
from app.agent.context_diagnostics import safe_context_event
from app.inference.openai_metrics import safe_metrics_event
from app.conversation.diagnostics import safe_conversation_event
from app.conversation.interactive import safe_interactive_event
from app.conversation.compaction import safe_compaction_event


_PERSISTED_SANITIZERS = {
    "openai_stream_failure": safe_stream_event,
    "completion_review": safe_review_event, "context_recovery": safe_context_event,
    "openai_request_metrics": safe_metrics_event, "route_decision": safe_conversation_event,
    "agent_turn": safe_conversation_event,
    "interactive_response": safe_interactive_event,
    "task_compaction": safe_compaction_event,
}


def _safe_saved_event(value):
    if not isinstance(value, dict):
        return None
    kind = value.get("event")
    sanitizer = _PERSISTED_SANITIZERS.get(kind) if isinstance(kind, str) else None
    event = sanitizer(value) if sanitizer else (
        {"event": "application_diagnostic"} if kind == "application_diagnostic" else None)
    if event is None:
        return None
    level = value.get("level")
    stamp = value.get("timestamp_ms")
    recorded = value.get("recorded_at_ms")
    return {**event, "level": level if isinstance(level, str) and level in {"info", "warning", "error"} else "info",
            "timestamp_ms": stamp if type(stamp) is int and 0 <= stamp <= 2**63 - 1 else None,
            "recorded_at_ms": recorded if type(recorded) is int and 0 <= recorded <= 2**63 - 1 else None}


class ProfileLogHandler(logging.Handler):
    def __init__(self, session):
        super().__init__()
        self.session = session
        self._events = deque(maxlen=200)
        self._store = JsonStore(session.storage_path("diagnostics/events_v1.json"))
        self._writable = True
        try:
            path = self._store.path
            # Read an explicitly bounded personal record; do not replace damaged
            # or oversized evidence with a fresh, empty ring.
            if path.exists():
                if path.stat().st_size > 8 * 1024 * 1024:
                    raise ValueError("Diagnostic record exceeds the retention bound.")
                previous = self._store.load()
                if not isinstance(previous, list):
                    raise ValueError("Diagnostic record is not a list.")
                for value in previous[-200:]:
                    event = _safe_saved_event(value)
                    if event is not None:
                        self._events.append(event)
        except Exception:
            self._writable = False
        session.register(stop=self.detach, clear=self._events.clear)

    def emit(self, record):
        # Do not format messages, arguments, exception strings or tracebacks.
        if not (record.name == "app" or record.name.startswith("app.")):
            return
        try:
            event = None
            if record.name == 'app.agent.review_diagnostics':
                event = safe_review_event(getattr(record, 'orsi_completion_review_diagnostic', None))
            elif record.name == 'app.agent.context_diagnostics':
                event = safe_context_event(getattr(record, 'orsi_context_recovery_diagnostic', None))
            elif record.name == 'app.conversation.compaction':
                event = safe_compaction_event(getattr(record, 'orsi_compaction', None))
            elif record.name == 'app.conversation.orchestrator':
                event = safe_conversation_event(getattr(record, 'orsi_conversation_diagnostic', None))
            elif record.name == 'app.conversation.interactive':
                event = safe_interactive_event(getattr(record, 'orsi_interactive_diagnostic', None))
            elif record.name.startswith("app.inference."):
                event = (safe_stream_event(getattr(record, "orsi_openai_stream_diagnostic", None)) or
                         safe_metrics_event(getattr(record, "orsi_openai_metrics_diagnostic", None)))
            event = event or {"event": "application_diagnostic"}
            recorded = round(time() * 1000)
            stamp = event.get("timestamp_ms")
            self._events.append({**event,
                "timestamp_ms": stamp if type(stamp) is int and 0 <= stamp <= 2**63 - 1 else recorded,
                "recorded_at_ms": recorded,
                "level": "error" if record.levelno >= logging.ERROR else
                "warning" if record.levelno >= logging.WARNING else "info"})
            if self._writable:
                self._store.save(list(self._events))
        except Exception:
            pass

    def detach(self):
        root = logging.getLogger()
        root.removeHandler(self)
        if not root.handlers:
            root.addHandler(logging.NullHandler())
        self.close()


def configure_profile_logging(session):
    session.require_active()
    root = logging.getLogger()
    for handler in tuple(root.handlers):
        if isinstance(handler, ProfileLogHandler) and handler.session is session:
            return
        root.removeHandler(handler)
        handler.close()
    root.setLevel(logging.INFO)
    root.addHandler(ProfileLogHandler(session))


def stream_diagnostics(session, *, turn_id, request_id):
    if session is None or turn_id is None or request_id is None:
        return []
    for handler in tuple(logging.getLogger().handlers):
        if isinstance(handler, ProfileLogHandler) and handler.session is session:
            handler.acquire()
            try:
                session.require_active()
                return [safe_stream_event(event) for event in handler._events
                        if event["event"] == "openai_stream_failure"
                        and event["turn_id"] == turn_id and event["request_id"] == request_id]
            except VaultLocked:
                return []
            finally:
                handler.release()
    return []


def latest_compaction_failure(session):
    """Read the newest retained failure for the selected, unlocked profile."""
    if session is None:
        return None
    for handler in tuple(logging.getLogger().handlers):
        if isinstance(handler, ProfileLogHandler) and handler.session is session:
            handler.acquire()
            try:
                session.require_active()
                for value in reversed(handler._events):
                    if value["event"] != "task_compaction" or value["outcome"] != "failed":
                        continue
                    return {key: value[key] for key in ("timestamp_ms", "trigger", "failure_category",
                        "before_tokens", "provider_input_tokens", "summary_input_tokens", "summary_output_tokens")}
            except VaultLocked:
                return None
            finally:
                handler.release()
    return None
