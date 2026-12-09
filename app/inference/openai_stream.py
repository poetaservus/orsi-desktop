"""Bounded Responses SSE state; deltas never authorize tool execution.

Terminal handling adapts the pinned OpenCode Responses protocol. OpenAI's
documented typed events and complete response payload govern acceptance.
"""
from __future__ import annotations

import json
import logging
from time import monotonic

from app.inference.completion import CompletionMetadata, IncompleteResponseError, ResponseFailureReason
from app.inference.openai_diagnostics import event_fingerprint, event_labels, record_stream_failure

log = logging.getLogger(__name__)
# Allow a 128,000-token response with multiple deltas per token and control
# events while retaining finite protocol limits independent of model settings.
_MAX_EVENTS = 262_144
_MAX_EVENT_BYTES = 64 * 1024 * 1024
_MAX_TEXT_CHARS = 1_000_000
_TERMINALS = {"response.completed": "completed", "response.incomplete": "incomplete", "response.failed": "failed"}
_PASSIVE = {"response.content_part.done", "response.output_text.done",
    "response.output_text.annotation.added", "response.refusal.done", "response.function_call_arguments.done",
    "response.reasoning_summary_part.added", "response.reasoning_summary_part.done",
    "response.reasoning_summary_text.delta", "response.reasoning_summary_text.done",
    "response.reasoning_text.delta", "response.reasoning_text.done"}
_KNOWN_EVENTS = _PASSIVE | set(_TERMINALS) | {"response.created", "response.queued", "response.in_progress", "error",
    "response.output_item.added", "response.content_part.added", "response.output_text.delta",
    "response.refusal.delta", "response.function_call_arguments.delta", "response.output_item.done"}
_IMAGE_EVENTS = {"response.image_generation_call." + suffix for suffix in
                 ("in_progress", "generating", "partial_image", "completed")}


class StreamProtocolError(ValueError):
    """A fixed validation category, never a provider-controlled message."""
    def __init__(self, failure_reason: ResponseFailureReason):
        metadata = CompletionMetadata(failure_reason=failure_reason)
        self.failure_reason = metadata.failure_reason
        super().__init__(metadata.failure_message)


class ResponsesStreamState:
    def __init__(self, observer=None, *, allow_images=False, activity=None, request_phase="reply"):
        self.observer = observer
        self.allow_images, self.activity = allow_images, activity
        self.started = False
        self.queued = False
        self.active = False
        self.identity = None
        self.request_phase = request_phase
        self.observed_function_call = False
        self.sequence = -1
        self.events = 0
        self._empty_lifecycle_events = 0
        self.bytes = 0
        self.chars = 0
        self.texts, self.refusals = [], []
        self.items, self.parts = {}, {}
        self._last_publish = 0.0
        self._published_chars = None
        self.last_event = "none"
        self.last_event_supported = False
        self.last_event_fingerprint = None

    @property
    def partial_text(self):
        return "".join(self.refusals or self.texts) or None

    @property
    def only_empty_lifecycle_events(self):
        return self.started and self.events == self._empty_lifecycle_events

    @property
    def unknown_event_before_output(self):
        # The rejected event is already included in the stream's counters.
        return (self.started and self.last_event_fingerprint is not None
                and self.events == self._empty_lifecycle_events + 1)

    def publish(self, *, force=False):
        # A terminal event may flush new deltas, but never redeliver the same snapshot.
        if self.observer is None or self._published_chars == self.chars:
            return
        now = monotonic()
        if not force and self._published_chars and now - self._last_publish < 0.05:
            return
        self._published_chars = self.chars
        self._last_publish = now
        try:
            self.observer(self.partial_text or "")
        except Exception:
            log.warning("OpenAI text preview observer failed.")
            self.observer = None

    def interrupted(self, reason="error", *, failure_reason: ResponseFailureReason = "stream_ended"):
        self.publish(force=True)
        completion = CompletionMetadata(finish_reason=reason, interrupted=True,
            failure_reason="cancelled" if reason == "cancelled" else failure_reason,
            request_phase=self.request_phase, observed_function_call=self.observed_function_call)
        log.warning("OpenAI stream interruption: reason=%s event=%s events=%s sequence=%s bytes=%s text_chars=%s",
            completion.failure_reason, self.last_event, self.events, self.sequence, self.bytes, self.chars)
        record_stream_failure(log, self, reason=completion.failure_reason)
        return IncompleteResponseError(completion.failure_message, completion, self.partial_text)

    def accept(self, event):
        value = event.model_dump(mode="json", exclude_none=True)
        kind = value.get("type")
        self.last_event_fingerprint = event_fingerprint(kind)
        self.last_event, _ = event_labels(kind)
        self.last_event_supported = isinstance(kind, str) and kind in (_KNOWN_EVENTS | (_IMAGE_EVENTS if self.allow_images else set()))
        self.events += 1
        self.bytes += len(json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8"))
        if self.events > _MAX_EVENTS or self.bytes > _MAX_EVENT_BYTES:
            raise StreamProtocolError("protocol_limit")
        sequence, kind = value.get("sequence_number"), value.get("type")
        if type(sequence) is not int or sequence != self.sequence + 1:
            raise StreamProtocolError("invalid_sequence")
        self.sequence = sequence
        if kind == "response.created":
            payload = value.get("response")
            if (self.started or not isinstance(payload, dict) or not isinstance(payload.get("id"), str)
                    or not payload["id"]):
                raise StreamProtocolError("invalid_identity")
            self.started, self.identity = True, payload["id"]
            if payload.get("status") in ("queued", "in_progress") and payload.get("output") == []:
                self._empty_lifecycle_events += 1
            self.publish(force=True)
            return None
        if not self.started:
            raise StreamProtocolError("missing_creation")
        if kind in {"response.queued", "response.in_progress"}:
            payload = value.get("response")
            if not isinstance(payload, dict) or payload.get("id") != self.identity:
                raise StreamProtocolError("invalid_identity")
            expected = "queued" if kind == "response.queued" else "in_progress"
            if payload.get("status") != expected:
                raise StreamProtocolError("invalid_lifecycle")
            if kind == "response.queued":
                # A queue notification is metadata, never executable output.
                # It may follow created even when created reported in_progress,
                # but cannot move an active response back into its queue.
                if self.queued or self.active or payload.get("output") != []:
                    raise StreamProtocolError("invalid_lifecycle")
                self.queued = True
            else:
                self.active = True
            if payload.get("output") == []:
                self._empty_lifecycle_events += 1
            return None
        if kind in _TERMINALS:
            payload = value.get("response")
            if (not isinstance(payload, dict) or payload.get("id") != self.identity
                    or payload.get("status") != _TERMINALS[kind]):
                raise StreamProtocolError("invalid_terminal")
            output = payload.get("output")
            if isinstance(output, list):
                for index, item in self.items.items():
                    if index >= len(output) or not isinstance(output[index], dict) or any(
                            output[index].get(key) != item.get(key) for key in ("id", "type")):
                        raise StreamProtocolError("contradictory_output")
            self.publish(force=True)
            return payload
        if kind == "error":
            # Caller maps only known error codes; messages/params are private.
            return {"id": self.identity, "status": "failed", "error": {"code": value.get("code")}, "output": []}
        self.active = True
        if kind == "response.output_item.added":
            index, item = value.get("output_index"), value.get("item")
            if (type(index) is not int or index != len(self.items) or index >= 64 or not isinstance(item, dict)
                    or item.get("type") not in ({"message", "function_call", "reasoning", "image_generation_call"}
                                               if self.allow_images else {"message", "function_call", "reasoning"})
                    or not isinstance(item.get("id"), str)):
                raise StreamProtocolError("invalid_output_item")
            self.items[index] = item
            if item["type"] == "function_call":
                self.observed_function_call = True
        elif kind == "response.content_part.added":
            index, part_index, part = value.get("output_index"), value.get("content_index"), value.get("part")
            item = self.items.get(index)
            if (item is None or item.get("type") != "message" or type(part_index) is not int
                    or not 0 <= part_index < 64 or (index, part_index) in self.parts or not isinstance(part, dict)):
                raise StreamProtocolError("invalid_message_part")
            self.parts[index, part_index] = part.get("type")
        elif kind in {"response.output_text.delta", "response.refusal.delta"}:
            index, part_index = value.get("output_index"), value.get("content_index")
            item, delta = self.items.get(index), value.get("delta")
            expected = "output_text" if kind == "response.output_text.delta" else "refusal"
            if (item is None or item.get("id") != value.get("item_id")
                    or self.parts.get((index, part_index)) != expected or not isinstance(delta, str)):
                raise StreamProtocolError("invalid_text")
            self.chars += len(delta)
            if self.chars > _MAX_TEXT_CHARS:
                raise StreamProtocolError("text_limit")
            (self.texts if expected == "output_text" else self.refusals).append(delta)
            self.publish()
        elif kind == "response.function_call_arguments.delta":
            item = self.items.get(value.get("output_index"))
            if item is None or item.get("type") != "function_call" or item.get("id") != value.get("item_id"):
                raise StreamProtocolError("orphan_tool_arguments")
        elif kind == "response.output_item.done":
            item = self.items.get(value.get("output_index"))
            final = value.get("item")
            if item is None or not isinstance(final, dict) or any(final.get(key) != item.get(key) for key in ("id", "type")):
                raise StreamProtocolError("unknown_completed_item")
        elif kind in _IMAGE_EVENTS and self.allow_images:
            item = self.items.get(value.get("output_index"))
            if item is None or item.get("type") != "image_generation_call" or item.get("id") != value.get("item_id"):
                raise StreamProtocolError("invalid_output_item")
            from app.runtime.activity import report_activity
            report_activity(self.activity, "Generating image…")
        elif kind not in _PASSIVE:
            raise StreamProtocolError("unsupported_event")
        return None
