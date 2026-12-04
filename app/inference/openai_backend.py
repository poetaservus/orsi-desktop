"""OpenAI Responses with stateless HTTP fallback and optional socket continuation.

Response storage remains disabled. WebSocket state is connection-local and is
used only when the SDK/runtime supports it; otherwise the stateless HTTP replay
path remains authoritative.
"""
from __future__ import annotations

import asyncio
from concurrent.futures import CancelledError
from collections import OrderedDict
from hashlib import sha256
import logging
import json
import os
from pathlib import Path
from threading import RLock
from typing import Any, Iterable
from uuid import uuid4

from app.agent.task_completion import completion_review_schema
from app.inference.cloud_errors import CLOUD_ACCESS_DENIED, CLOUD_INPUT_BLOCKED, CloudErrorCode, CloudInferenceError
from app.inference.completion import CompletionMetadata, CompletionText, IncompleteResponseError, TokenUsage, ResponseFailureReason
from app.inference.engine import InferenceEngine, InferenceUnavailable
from app.security.confidentiality import credential_scope, recipient_changed, require_recipient
from app.inference.protocol import (
    ModelCapabilityDefinition, ModelProtocolFailureCode, ModelResponse, ModelResponseKind, model_capability_definitions,
)
from app.inference.openai_tools import responses_function_tools, responses_input, normalize_responses_calls
from app.inference.openai_replay import OpenAIReplay, REPLAY_KEY, neutral_messages
from app.inference.openai_stream import ResponsesStreamState, StreamProtocolError
from app.inference.openai_diagnostics import record_stream_failure
from app.inference.openai_transport import openai_wire_guard, private_http_client, private_sdk_client
from app.inference.openai_transport import (
    OpenAIRequestRunner,
    OpenAIResponsesWebSocketRunner,
    ResponsesWebSocketError,
)
from app.inference.openai_context import (
    InputUsageBoundary, context_input_items, estimate_input_tokens, estimate_schema_tokens, reported_input_tokens,
)
from app.inference.openai_metrics import RequestMeasurement, record_request_metrics
from app.inference.openai_rate_limits import OpenAIRatePacer
from app.settings.model_capabilities import CHAT_CONTRACTS
from app.settings.openai_cloud import OpenAIAccountRateLimits, OpenAICloudConfig, OpenAIModelCatalog
from app.state.storage import JsonStore
from app.runtime.activity import report_activity
from app.inference.attachments import AttachmentError, has_attachments, attachment_references


log = logging.getLogger(__name__)
_MAX_TEXT_CHARS = 1_000_000
_MAX_TERMINAL_RESPONSE_BYTES = 64 * 1024 * 1024
_EARLY_STREAM_RETRY_DELAY = 0.5
_CONTEXT_ERROR_CODES = {"context_length_exceeded", "context_window_exceeded", "input_too_long"}
_QUOTA_ERROR_CODES = {"insufficient_quota", "billing_hard_limit_reached", "billing_not_active"}
_STREAM_ERROR_REASONS = {
    **dict.fromkeys(_CONTEXT_ERROR_CODES, "provider_context_overflow"),
    **dict.fromkeys(_QUOTA_ERROR_CODES, "provider_quota"),
    "rate_limit_exceeded": "provider_rate_limit",
    "invalid_api_key": "provider_authentication",
    "permission_denied": "provider_permission",
    "model_not_found": "provider_permission",
    "server_error": "provider_unavailable",
    "internal_error": "provider_unavailable",
    "internal_server_error": "provider_unavailable",
    "invalid_parameter": "provider_bad_request",
    "invalid_argument": "provider_bad_request",
    "invalid_request_error": "provider_bad_request",
}


def _incremental_responses_input(messages, definitions, model_id, previous_response_id):
    """Return only post-response evidence when it matches the previous response."""
    previous_index = None
    previous_replay = None
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if message.get("role") != "assistant" or REPLAY_KEY not in message:
            continue
        try:
            replay = OpenAIReplay.model_validate(message[REPLAY_KEY])
        except (TypeError, ValueError):
            return None
        if replay.response_id == previous_response_id:
            previous_index, previous_replay = index, replay
            break
    if previous_index is None:
        return None

    results = []
    call_ids = set(previous_replay.call_ids)
    for message in messages[previous_index + 1:]:
        role = message.get("role")
        if role == "capability":
            call_id, result = message.get("provider_call_id"), message.get("result")
            if not isinstance(call_id, str) or call_id not in call_ids or not isinstance(result, dict):
                return None
            try:
                output = json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            except (TypeError, ValueError, UnicodeError, RecursionError):
                return None
            results.append({"type": "function_call_output", "call_id": call_id, "output": output})
        elif role in {"system", "user"} and "attachments" not in message:
            if not isinstance(message.get("content"), str):
                return None
            try:
                results.extend(responses_input((message,), definitions, model_id=model_id))
            except (TypeError, ValueError, UnicodeError, RecursionError):
                return None
        else:
            return None
    return results or None


def _stream_error_diagnostic(code, *, default: ResponseFailureReason = "provider_stream_error"):
    """Only explicitly recognized codes can enter diagnostics, never raw bodies."""
    if isinstance(code, str) and code in _STREAM_ERROR_REASONS:
        return _STREAM_ERROR_REASONS[code], code
    return default, "unrecognized"


class _ResponsePayload(dict):
    """Bind replay to the requested profile even when an alias resolves to a snapshot."""
    def __init__(self, payload, requested_model, request_metrics=None, *, request_phase=None, observed_function_call=None):
        super().__init__(payload)
        self.requested_model = requested_model
        self.request_metrics = request_metrics
        self.request_phase = request_phase
        self.observed_function_call = observed_function_call


def _count(value: Any) -> int | None:
    return value if type(value) is int and 0 <= value <= 2**63 - 1 else None


def _token_usage(payload):
    usage = payload.get("usage") if isinstance(payload, dict) else None
    usage = usage if isinstance(usage, dict) else {}
    input_tokens, output_tokens = _count(usage.get("input_tokens")), _count(usage.get("output_tokens"))
    inputs, outputs = usage.get("input_tokens_details"), usage.get("output_tokens_details")
    inputs = inputs if isinstance(inputs, dict) else {}
    outputs = outputs if isinstance(outputs, dict) else {}
    cached, writes = _count(inputs.get("cached_tokens")), _count(inputs.get("cache_write_tokens"))
    reasoning = _count(outputs.get("reasoning_tokens"))
    if input_tokens is None or (cached or 0) + (writes or 0) > input_tokens:
        cached = writes = None
    if output_tokens is None or reasoning is not None and reasoning > output_tokens:
        reasoning = None
    return TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens,
        total_tokens=_count(usage.get("total_tokens")), cached_input_tokens=cached,
        cache_write_tokens=writes, reasoning_tokens=reasoning)


def _error_code(payload: Any) -> str | None:
    if not isinstance(payload, dict):
        return None
    error = payload.get("error", payload)
    return error.get("code") if isinstance(error, dict) and isinstance(error.get("code"), str) else None


def _provider_error(status: int | None, code: str | None) -> CloudInferenceError:
    # Provider exception messages and bodies are content-bearing; never forward
    # or log them. Error classification uses only known codes and HTTP status.
    if code in _CONTEXT_ERROR_CODES:
        kind, message, retryable, fallback = CloudErrorCode.CONTEXT_OVERFLOW, "The OpenAI request exceeds the model's context limit.", False, False
    elif code in _QUOTA_ERROR_CODES or status == 402:
        kind, message, retryable, fallback = CloudErrorCode.QUOTA, "OpenAI API quota or billing is unavailable. Check the API account.", False, False
    elif status == 401:
        kind, message, retryable, fallback = CloudErrorCode.AUTHENTICATION, "The OpenAI API key was rejected. Enter a valid session key.", False, False
    elif status == 403:
        kind, message, retryable, fallback = CloudErrorCode.PERMISSION, CLOUD_ACCESS_DENIED, False, False
    elif status == 429:
        kind, message, retryable, fallback = CloudErrorCode.RATE_LIMIT, "OpenAI rate limits were reached. Try again later.", True, True
    elif status in {408, 409} or status is not None and status >= 500:
        kind, message, retryable, fallback = CloudErrorCode.PROVIDER_UNAVAILABLE, "OpenAI is temporarily unavailable. Try again later.", True, True
    else:
        kind, message, retryable, fallback = CloudErrorCode.BAD_REQUEST, "OpenAI rejected the request. Check the configured model and request settings.", False, False
    return CloudInferenceError(message, code=kind, retryable=retryable, allow_local_fallback=fallback)


def _malformed() -> CloudInferenceError:
    return CloudInferenceError("OpenAI returned an invalid Responses payload.", code=CloudErrorCode.MALFORMED_RESPONSE)


def _completion_metadata(payload: dict[str, Any]) -> CompletionMetadata:
    status = payload.get("status")
    if status == "failed":
        raise _provider_error(None, _error_code(payload))
    if not isinstance(status, str) or status not in {"completed", "incomplete", "cancelled"}:
        raise _malformed()
    finish_reason, failure_reason = "stop", None
    if status == "incomplete":
        details = payload.get("incomplete_details")
        reason = details.get("reason") if isinstance(details, dict) else None
        finish_reason = "length" if reason == "max_output_tokens" else "content_filter" if reason == "content_filter" else "error"
        failure_reason = "output_limit" if reason == "max_output_tokens" else "content_filter" if reason == "content_filter" else "provider_incomplete"
    elif status == "cancelled":
        finish_reason = "cancelled"
        failure_reason = "cancelled"
    if failure_reason is not None:
        log.warning("OpenAI incomplete response: reason=%s", failure_reason)
    return CompletionMetadata(finish_reason=finish_reason, usage=_token_usage(payload),
                              request_metrics=getattr(payload, "request_metrics", None), failure_reason=failure_reason,
                              request_phase=getattr(payload, 'request_phase', None),
                              observed_function_call=getattr(payload, 'observed_function_call', None))


def normalize_text_response(payload: dict[str, Any]) -> CompletionText:
    completion = _completion_metadata(payload)
    status = payload["status"]
    output = payload.get("output")
    if not isinstance(output, list):
        raise _malformed()
    texts: list[str] = []
    refusals: list[str] = []
    total_chars = 0
    for item in output:
        if not isinstance(item, dict):
            raise _malformed()
        if item.get("type") == "reasoning":
            continue  # Private reasoning is retained separately from visible text.
        if item.get("type") != "message" or item.get("role") != "assistant":
            raise _malformed()  # No tools were supplied: a call cannot execute.
        if status == "completed" and item.get("status") != "completed":
            raise _malformed()
        content = item.get("content")
        if not isinstance(content, list):
            raise _malformed()
        for part in content:
            if not isinstance(part, dict):
                raise _malformed()
            kind = part.get("type")
            value = part.get("text") if kind == "output_text" else part.get("refusal") if kind == "refusal" else None
            if not isinstance(value, str):
                raise _malformed()
            total_chars += len(value)
            if total_chars > _MAX_TEXT_CHARS:
                raise _malformed()
            (refusals if kind == "refusal" else texts).append(value)
    content = "".join(refusals or texts)
    if not content.strip():
        if completion.incomplete:
            raise IncompleteResponseError("The OpenAI response ended before producing text.", completion)
        raise _malformed()
    if refusals and not completion.incomplete:
        completion = completion.model_copy(update={"finish_reason": "refusal"})
    log.info("OpenAI completion: finish_reason=%s input_tokens=%s output_tokens=%s total_tokens=%s",
             completion.finish_reason, completion.usage.input_tokens,
             completion.usage.output_tokens, completion.usage.total_tokens)
    return CompletionText(content, completion)


def normalize_tool_response(payload: dict[str, Any], definitions, *, previous_ids=None,
                            keep_argument_rejections=False) -> ModelResponse:
    completion = _completion_metadata(payload)
    output = payload.get("output")
    if not isinstance(output, list) or any(not isinstance(item, dict) for item in output):
        raise _malformed()
    calls = [item for item in output if item.get("type") == "function_call"]
    if calls:
        # A terminal payload may contain calls without incremental item events.
        # Observing them explains a stop; it never validates or dispatches them.
        completion = completion.model_copy(update={'observed_function_call': True})
    messages = [item for item in output if item.get("type") == "message"]
    text = None
    if messages:
        try:
            text = normalize_text_response({**payload, "output": messages})
        except IncompleteResponseError:
            if not completion.incomplete:
                raise
    if completion.incomplete:
        if calls or text is None:
            return ModelResponse.failure(ModelProtocolFailureCode.OUTPUT_TRUNCATED,
                "OpenAI ended before completing its tool response; no tool calls can execute.").model_copy(
                    update={"completion": completion, "partial_text": str(text) if text is not None else None})
        return ModelResponse.text(str(text)).model_copy(update={"completion": completion, "partial_text": str(text)})
    if any(item.get("type") not in {"message", "function_call", "reasoning"} for item in output):
        raise _malformed()
    if not calls:
        result = normalize_text_response(payload)
        return ModelResponse.text(str(result)).model_copy(update={"completion": result.completion})
    if text is not None and text.completion.finish_reason == "refusal":
        return ModelResponse.failure(ModelProtocolFailureCode.MIXED_RESPONSE,
                                    "OpenAI returned both a refusal and tool calls; no calls can execute.").model_copy(
                                        update={"completion": completion})
    if any(item.get("status") is not None and item.get("status") != "completed" for item in calls):
        return ModelResponse.failure(ModelProtocolFailureCode.OUTPUT_TRUNCATED,
                                    "OpenAI returned an unfinished tool call; no calls can execute.").model_copy(
            update={"completion": completion.model_copy(update={"finish_reason": "error", "interrupted": True,
                                                                  "failure_reason": "unfinished_tool_call"})})
    result = normalize_responses_calls(calls, definitions, completion,
                                      assistant_text=str(text) if text is not None else None,
                                      previous_ids=previous_ids, keep_argument_rejections=keep_argument_rejections)
    if result.kind == ModelResponseKind.CAPABILITY_CALLS:
        commentary = [item for item in messages if item.get("phase") in (None, "commentary")]
        if len(commentary) != len(messages):
            # Keep the original text and phase metadata for chat and provider replay.
            live_text = "".join(part["text"] for item in commentary for part in item["content"])
            result = result.model_copy(update={"live_commentary": live_text.strip()})
    log.info("OpenAI tool completion: outcome=%s call_count=%s input_tokens=%s output_tokens=%s total_tokens=%s",
             result.kind.value, len(result.capability_calls), completion.usage.input_tokens,
             completion.usage.output_tokens, completion.usage.total_tokens)
    return result


class OpenAIResponsesInferenceEngine(InferenceEngine):
    mode = "cloud"
    supports_openai_replay = True
    supports_text_streaming = True
    supports_openai_context = True
    def __init__(self, config: OpenAICloudConfig, api_key: str | None = None, *,
                 selection_path: Path | None = None, rate_limits_path: Path | None = None,
                 profile_session=None, model_cache_path=None):
        self.config = config
        from app.settings.pricing import default_pricing
        self._pricing = default_pricing()
        self._api_key = (api_key if api_key is not None else os.environ.get(config.api_key_environment, "")).strip()
        self._recipient_id = uuid4().hex
        self._saved_recipient = None
        self._recipient_revision = 0
        from app.inference.model_discovery import ModelDiscovery
        cache_store = JsonStore(model_cache_path) if model_cache_path is not None else None
        self.model_discovery = ModelDiscovery(config.base_url, self._api_key, session=profile_session, cache_store=cache_store)
        self.catalog = OpenAIModelCatalog(config, selection_path, discovery=self.model_discovery)
        from app.settings.images import ImageSettingsStore
        self.image_settings = ImageSettingsStore(config.image_generation,
            selection_path.parent / "image_generation_v1.json" if selection_path is not None else None)
        self._lock = RLock()
        self._runner = None
        self._websocket_runner = None
        self._text_observer = None
        self._request_cancellation = None
        self._closed = False
        self._attachments = None
        self._attachment_counts = OrderedDict()
        self.last_attachment_capacity = None
        self.context_revision = 0
        self._last_input_usage = None
        self.last_request_metrics = None
        self._configured_rate_limits = dict(config.rate_limits)
        if rate_limits_path is not None:
            account_limits = OpenAIAccountRateLimits.model_validate(JsonStore(rate_limits_path).load(default={}))
            for model, limits in account_limits.models.items():
                config.profile(model)
                self._configured_rate_limits[model] = limits
        self._rate_pacer = OpenAIRatePacer(self._configured_rate_limits)
        # A per-process namespace keeps cache buckets stable across requests
        # in one turn without sending a user, conversation, or machine ID.
        self._prompt_cache_namespace = uuid4().hex
        self._refresh_limits()

    def _refresh_limits(self) -> None:
        profile = self.catalog.current_profile
        self.context_length = profile.effective_context_length
        self.max_response_tokens = profile.max_output_tokens

    @property
    def supports_attachment_inputs(self):
        return CHAT_CONTRACTS[self.catalog.current_id].attachments

    @property
    def supports_native_attachment_tools(self):
        return self.supports_attachment_inputs

    @property
    def supports_image_generation(self):
        return CHAT_CONTRACTS[self.catalog.current_id].image_generation

    @property
    def has_api_key(self) -> bool:
        with self._lock:
            return bool(self._api_key)

    def open_live_voice(self, connection, model) -> None:
        """Give the native Live transport the active project credential in memory."""
        with self._lock:
            self._ensure_open()
            require_recipient(self)
            if not self._api_key or self.config.base_url.rstrip("/") != "https://api.openai.com/v1":
                raise RuntimeError("Live requires an active official OpenAI connection.")
            api_key = self._api_key
        connection.open(api_key, model)

    def contains_cloud_credential(self, value, *, source=False):
        from app.security.credential_data import contains_credential
        with self._lock:
            api_key = self._api_key
        return contains_credential(value, active_key=api_key, exact_substring=source)

    @property
    def active_model(self) -> str:
        with self._lock:
            return self.catalog.current_id

    def select_model(self, model_id: str) -> None:
        with self._lock:
            self._ensure_open()
            changed = model_id != self.catalog.current_id
            self.catalog.select(model_id)
            self._refresh_limits()
            if changed:
                self.context_revision += 1
                self._last_input_usage = None
                self.last_request_metrics = None
                self._attachment_counts.clear()
                self.last_attachment_capacity = None

    def processing_recipient(self):
        with self._lock:
            return credential_scope(self.config, self._recipient_id), self._recipient_revision

    def set_saved_api_key(self, api_key, record_version):
        self.set_api_key(api_key, record_version=record_version)

    def set_api_key(self, api_key: str, *, record_version=None) -> None:
        key = str(api_key).strip()
        with self._lock:
            self._ensure_open()
            if key == self._api_key and record_version == self._saved_recipient:
                return
            runner, self._runner = self._runner, None
            websocket_runner, self._websocket_runner = self._websocket_runner, None
            self._api_key = key
            self._saved_recipient = record_version
            self._recipient_id = record_version or uuid4().hex
            self._recipient_revision += 1
            self.context_revision += 1
            self._last_input_usage = None
            self.last_request_metrics = None
            self._attachment_counts.clear()
            self.last_attachment_capacity = None
            self._rate_pacer = OpenAIRatePacer(self._configured_rate_limits)
        try:
            self._close_runner(runner)
        finally:
            if websocket_runner is not None:
                websocket_runner.close()
            self.model_discovery.set_api_key(self._api_key)

    def select_reasoning_effort(self, effort: str) -> None:
        with self._lock:
            self._ensure_open()
            previous = self.catalog.current_profile.reasoning_effort
            self.catalog.select_reasoning_effort(effort)
            if previous != self.catalog.current_profile.reasoning_effort:
                self.context_revision += 1
                self._last_input_usage = None
                self.last_request_metrics = None
                self._attachment_counts.clear()
                self.last_attachment_capacity = None

    @property
    def _client(self):
        return self._runner.client if self._runner is not None else None

    def set_text_observer(self, observer=None):
        with self._lock:
            self._text_observer = observer

    def set_request_cancellation(self, token=None):
        with self._lock:
            self._request_cancellation = token

    def cancel_current_request(self):
        with self._lock:
            runner = self._runner
            websocket_runner, self._websocket_runner = self._websocket_runner, None
        if runner is not None:
            runner.cancel()
        if websocket_runner is not None:
            websocket_runner.cancel()
            websocket_runner.close()

    @staticmethod
    def _close_runner(runner):
        if runner is None:
            return
        async def close_client():
            if runner.client is not None:
                await runner.client.close()
        runner.close(close_client)

    def _ensure_open(self) -> None:
        if self._closed:
            raise CloudInferenceError("The OpenAI backend is closed.", code=CloudErrorCode.CLOSED)

    def set_attachment_store(self, store):
        from app.conversation.cloud_attachments import CloudAttachments
        with self._lock:
            self._ensure_open()
            if self._attachments is not None and self._attachments.store.root != store.root:
                self._attachment_counts.clear()
            self._attachments = CloudAttachments(store)

    def _attachment_count_key(self, message):
        # Hashes/counts only; no filenames, paths, source bytes or user text in
        # the cache. Profile and complete immutable metadata bind the measurement.
        encoded = json.dumps([self.active_model, message], ensure_ascii=False,
                             sort_keys=True, separators=(",", ":")).encode("utf-8")
        return sha256(encoded).hexdigest()

    def _measured_attachment_tokens(self, message):
        with self._lock:
            return self._attachment_counts.get(self._attachment_count_key(message))

    def prepare_attachment_context(self, messages, *, cancellation=None):
        """Worker-only measurement before context admission; UI counters stay offline."""
        for message in messages:
            if not message.get("attachments"):
                continue
            if cancellation is not None:
                cancellation.raise_if_cancelled()
            key = self._attachment_count_key(message)
            with self._lock:
                cached = self._attachment_counts.get(key)
                pacer = self._rate_pacer
            if cached is not None:
                continue
            inputs = self._attachment_sources().project([message], cancellation=cancellation,
                contains_secret=lambda text: self.contains_cloud_credential(text, source=True))
            counted = self._request(inputs, attachment_estimate=0, count_only=True)
            if cancellation is not None:
                cancellation.raise_if_cancelled()
            with self._lock:
                if pacer is self._rate_pacer:
                    self._attachment_counts[key] = counted["input_tokens"]
                    while len(self._attachment_counts) > 4096:
                        self._attachment_counts.popitem(last=False)

    def _attachment_sources(self):
        with self._lock:
            self._ensure_open()
            if self._attachments is None:
                raise AttachmentError("The cloud attachment store is unavailable.")
            return self._attachments

    def admit_attachment_inputs(self, references, *, cancellation=None):
        self._attachment_sources().admit(references, cancellation=cancellation)

    def validate_attachment_selection(self, references):
        from app.conversation.cloud_attachments import validate_sources
        validate_sources(references)

    def respond_with_attachments(self, messages, *, attachment_store):
        self.set_attachment_store(attachment_store)
        return self.respond(messages)

    def count_attachment_message_tokens(self, messages):
        return self._attachment_sources().estimate(context_input_items(messages, self.active_model),
            measured=self._measured_attachment_tokens)

    def _project_attachments(self, inputs):
        if not has_attachments(inputs):
            return inputs, None
        sources = self._attachment_sources()
        report_activity(getattr(self, "_activity_observer", None), "Preparing cloud attachments…")
        estimate = sources.estimate(inputs, measured=self._measured_attachment_tokens)
        return sources.project(inputs, cancellation=self._request_cancellation,
            contains_secret=lambda text: self.contains_cloud_credential(text, source=True)), estimate

    def respond(self, messages: list[dict[str, str]]) -> str:
        neutral = neutral_messages(messages)
        if not neutral or any(not isinstance(message, dict)
                or set(message) not in ({"role", "content"}, {"role", "content", "attachments"})
                or message.get("role") not in {"system", "user", "assistant"}
                or not isinstance(message.get("content"), str)
                or "attachments" in message and message.get("role") != "user" for message in neutral):
            raise ValueError("OpenAI text requests require a non-empty text-only transcript.")
        for message in neutral:
            if "attachments" in message:
                attachment_references(message["attachments"])
        inputs = []
        for message, plain in zip(messages, neutral, strict=True):
            if REPLAY_KEY in message:
                replay = OpenAIReplay.model_validate(message[REPLAY_KEY])
                if replay.call_ids or replay.text.strip() != plain["content"].strip():
                    raise ValueError("OpenAI text evidence does not match its transcript.")
                inputs.extend(replay.items() if replay.model == self.active_model else [plain])
            else:
                inputs.append(plain)
        inputs, estimate = self._project_attachments(inputs)
        payload = (self._request(inputs) if estimate is None else
                   self._request(inputs, attachment_estimate=estimate))
        result = normalize_text_response(payload)
        if not result.completion.incomplete:
            result = CompletionText(result, openai_response=self._replay(payload))
        return result

    def _replay(self, payload):
        try:
            return OpenAIReplay.from_payload(payload, getattr(payload, "requested_model", self.active_model))
        except (TypeError, ValueError):
            raise _malformed() from None

    def transcribe_voice(self, wav: bytes, *, cancellation=None) -> str:
        """Transcribe a released recording using the active cloud connection."""
        import openai
        from app.runtime.cancellation import TaskCancelled
        from app.voice.models import GPT_TRANSCRIBE
        from app.voice.recognizer import SpeechInputError

        with self._lock:
            if self._closed or not self._api_key:
                raise SpeechInputError("GPT Transcribe needs a connected OpenAI account.")
            try:
                recipient = require_recipient(self)
            except CloudInferenceError:
                raise SpeechInputError("Reconnect GPT Transcribe after changing the OpenAI connection.") from None
            if self._runner is None:
                self._runner = OpenAIRequestRunner()
            runner, api_key = self._runner, self._api_key

        async def guard_recipient(_request):
            if recipient != self.processing_recipient():
                raise recipient_changed()

        async def request():
            async with asyncio.timeout(30):
                async with private_http_client(openai, event_hooks={"request": [openai_wire_guard(api_key), guard_recipient]}) as http:
                    client = private_sdk_client(openai, api_key=api_key, base_url=self.config.base_url,
                                                timeout=30, max_retries=0, http_client=http)
                    if cancellation is not None:
                        cancellation.raise_if_cancelled()
                    upload = asyncio.create_task(client.audio.transcriptions.create(
                        model=GPT_TRANSCRIBE, file=("recording.wav", wav, "audio/wav")))
                    try:
                        while cancellation is not None and not upload.done():
                            cancellation.raise_if_cancelled()
                            await asyncio.wait((upload,), timeout=0.05)
                        result = await upload
                    finally:
                        if not upload.done():
                            upload.cancel()
                            await asyncio.gather(upload, return_exceptions=True)
                    if not isinstance(result.text, str):
                        raise SpeechInputError("OpenAI returned an invalid transcript.")
                    return result.text.strip()

        try:
            return runner.run(request)
        except (TimeoutError, openai.APITimeoutError):
            raise SpeechInputError("GPT Transcribe timed out. Try a shorter recording.") from None
        except openai.APIStatusError as exc:
            raise SpeechInputError(f"OpenAI could not transcribe the recording (HTTP {exc.status_code}).") from None
        except (openai.APIError, CancelledError, TaskCancelled):
            raise SpeechInputError("The OpenAI transcription connection was interrupted.") from None

    def generate_images(self, messages):
        from app.inference.image_generation import image_result
        if not self.image_settings.enabled:
            raise InferenceUnavailable("Image generation is disabled. Enable it in Settings > General.")
        settings = self.image_settings.current
        inputs, estimate = self._project_attachments(messages)
        report_activity(getattr(self, "_activity_observer", None), "Generating image…")
        try:
            payload = self._request(inputs, tools=[settings.tool(self.active_model)],
                                    attachment_estimate=estimate, image_generation=True)
        except CloudInferenceError as exc:
            if exc.code == CloudErrorCode.PERMISSION:
                raise CloudInferenceError("Your OpenAI account cannot access the selected image model. "
                    "Choose another image model in Settings or enable account access, then retry.",
                    code=exc.code) from None
            raise
        return image_result(payload, store=self._attachment_sources().store,
            settings=settings, completion=_completion_metadata(payload), cancellation=self._request_cancellation)

    def _request(self, inputs: list[dict], *, tools: list[dict] | None = None,
                 attachment_estimate: int | None = None, count_only: bool = False,
                 image_generation: bool = False, tool_choice: str = "auto",
                 text_format: dict | None = None, request_phase: str | None = None,
                 source_messages=None) -> dict:
        with self._lock:
            self._ensure_open()
            recipient = require_recipient(self)
            profile = self.catalog.current_profile
            if not self._api_key:
                raise CloudInferenceError("Cloud mode needs an OpenAI API key for this session.", code=CloudErrorCode.AUTHENTICATION)
            try:
                import openai
            except ImportError:
                raise CloudInferenceError("The OpenAI SDK is missing from this runtime.", code=CloudErrorCode.PROVIDER_UNAVAILABLE) from None
            api_key, observer = self._api_key, self._text_observer
            cancellation = self._request_cancellation
            pacer = self._rate_pacer
            activity = getattr(self, "_activity_observer", None)
            context_revision = self.context_revision
        from app.conversation.cloud_attachments import credential_safe_inputs
        if not credential_safe_inputs(inputs, active_key=api_key):
            raise CloudInferenceError(CLOUD_INPUT_BLOCKED, code=CloudErrorCode.CREDENTIALS_IN_INPUT)
        with self._lock:
            self._ensure_open()
            if recipient != self.processing_recipient() or pacer is not self._rate_pacer:
                raise CloudInferenceError("The cloud connection changed while preparing the request. Try again.",
                                          code=CloudErrorCode.AUTHENTICATION)
            if self._runner is None:
                self._runner = OpenAIRequestRunner()
            runner = self._runner
        wire_guard = openai_wire_guard(api_key)
        contract = CHAT_CONTRACTS[profile.id]
        body: dict[str, Any] = {
            "model": profile.id,
            "input": inputs,
            "store": False,
            "stream": contract.stream,
            "truncation": "disabled",
            "max_output_tokens": profile.max_output_tokens,
        }
        if contract.efforts != ("none",):
            body["reasoning"] = {"effort": profile.reasoning_effort}
            body["include"] = ["reasoning.encrypted_content"]
        pricing_revision = self._pricing.active.revision if self._pricing is not None else None
        from app.inference.summary_request import summary_token_limit
        summary_limit = summary_token_limit()
        if summary_limit is not None:
            observer = None  # Internal summaries must never stream into the chat.
            request_phase = "context_compaction"
            body["max_output_tokens"] = min(profile.max_output_tokens, summary_limit)
        if profile.temperature is not None:
            body["temperature"] = profile.temperature
        if tools is not None:
            from app.inference.tool_generation import recovery_level
            body.update(tools=tools, tool_choice=tool_choice, parallel_tool_calls=not bool(recovery_level()))
        if text_format is not None and contract.structured_output:
            body["text"] = {"format": text_format}
        if image_generation:
            body["tool_choice"] = {"type": "image_generation"}
            body["max_output_tokens"] = min(profile.max_output_tokens, 4096)
            # Sunburst can emit an unrecognized event before its final image.
            # Request the terminal JSON directly for this model.
            body["stream"] = contract.stream and tools[0]["model"] != "gpt-image-2.6-sunburst"
        if attachment_estimate is not None:
            from app.conversation.cloud_attachments import MAX_REQUEST_BYTES
            if len(json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) > MAX_REQUEST_BYTES:
                raise AttachmentError("The cloud request exceeds the transport size limit.")
        from app.runtime.diagnostic_context import current_turn_id, current_request_phase, new_request_id
        turn_id = current_turn_id()
        phase = 'image_generation' if image_generation else request_phase or current_request_phase()
        phase = phase if phase in {'reply', 'completion_review', 'image_generation', 'context_compaction'} else None
        usage_scope, estimated_input = None, None
        if turn_id and phase == "reply" and attachment_estimate is None and not count_only:
            # Match the actual wire prefix plus input-shaping options and recipient.
            # Count-only, review, summary and image calls cannot calibrate a reply.
            options = {key: value for key, value in body.items() if key != "input"}
            signature = sha256(json.dumps(options, sort_keys=True, separators=(",", ":")).encode()).digest()
            usage_scope = (turn_id, recipient, context_revision, signature)
            with self._lock:
                previous_usage = self._last_input_usage
            if previous_usage is not None and previous_usage[0] == usage_scope:
                for boundary in previous_usage[1]:
                    suffix = boundary.unmeasured(inputs)
                    if suffix is not None:
                        estimated_input = boundary.tokens + (estimate_input_tokens(suffix) if suffix else 0)
                        break
        if estimated_input is None:
            estimated_input = (estimate_input_tokens(inputs) if attachment_estimate is None else attachment_estimate)
            estimated_input += estimate_schema_tokens(tools)
            if "text" in body:
                estimated_input += estimate_schema_tokens([text_format])
        if attachment_estimate is None and estimated_input + 256 > profile.max_input_tokens:
            raise _provider_error(None, "context_length_exceeded")
        cache_scope = turn_id or self._prompt_cache_namespace
        body["prompt_cache_key"] = sha256(
            f"orsi:{self.config.base_url}:{profile.id}:{cache_scope}".encode("utf-8")
        ).hexdigest()
        # Capture on the caller thread; the SDK transport owns another thread.
        request_id = new_request_id()

        def new_stream_state(observer):
            stream_state = ResponsesStreamState(observer, allow_images=image_generation, activity=activity,
                request_phase=phase)
            stream_state.turn_id, stream_state.request_id = turn_id, request_id
            return stream_state

        state = new_stream_state(observer)
        websocket_runner = None
        websocket_signature = None
        incremental_input = None
        previous_response_id = None
        if body["stream"] and tools is not None and attachment_estimate is None and not image_generation:
            with self._lock:
                if recipient != self.processing_recipient():
                    raise recipient_changed()
                websocket_runner = self._websocket_runner
                if websocket_runner is None:
                    candidate = OpenAIResponsesWebSocketRunner(
                        api_key=api_key, base_url=self.config.base_url,
                        timeout=self.config.timeout_seconds,
                    )
                    if candidate.available:
                        self._websocket_runner = websocket_runner = candidate
                    else:
                        candidate.close()
            if websocket_runner is not None:
                for message in reversed(source_messages or ()):
                    if message.get("role") == "assistant" and REPLAY_KEY in message:
                        try:
                            previous_response_id = OpenAIReplay.model_validate(
                                message[REPLAY_KEY]
                            ).response_id
                        except (TypeError, ValueError):
                            previous_response_id = None
                        break
                if previous_response_id is not None:
                    incremental_input = _incremental_responses_input(
                        source_messages, definitions, profile.id, previous_response_id,
                    )
        measurement = RequestMeasurement()
        stream_opened = False
        reservation = None
        admission_error = None
        measured_input = None
        token_ceiling = pacer.request_token_ceiling(profile.id)
        async def request_hook(request):
            nonlocal reservation, admission_error
            if recipient != self.processing_recipient():
                admission_error = recipient_changed()
                raise admission_error
            # The initial reservation happens outside the SDK, which wraps
            # arbitrary HTTP-hook exceptions as connection failures.
            if measurement.attempts:
                try:
                    reservation = await pacer.acquire(profile.id, estimated_input + 256 + body["max_output_tokens"],
                        activity=activity)
                except CloudInferenceError as exc:
                    admission_error = exc
                    raise
            await measurement.request_hook(request)

        async def no_quota_retry(response):
            pacer.settle(reservation)
            pacer.observe(profile.id, response.headers)
            # The SDK's public response hook runs before status retry handling.
            # Quota is permanent even though its HTTP status can be 429.
            if response.status_code == 429:
                await response.aread()
                try:
                    code = _error_code(response.json())
                except ValueError:
                    code = None
                if code in _QUOTA_ERROR_CODES:
                    response.headers["x-should-retry"] = "false"

        terminal_usage = terminal_tier = terminal_model = terminal_failure = None
        terminal_recovery = False

        def finish(payload):
            nonlocal terminal_usage, terminal_tier, terminal_model, terminal_failure
            terminal_usage = _token_usage(payload)
            terminal_tier, terminal_model = payload.get("service_tier"), payload.get("model")
            if payload.get("status") == "failed":
                failure_reason, safe_code = _stream_error_diagnostic(_error_code(payload), default="provider_failed")
                terminal_failure = failure_reason
                log.warning("OpenAI failed response: category=%s code=%s", failure_reason, safe_code)
                record_stream_failure(log, state, origin="provider_terminal", reason=failure_reason, code=safe_code)
                if (state.partial_text or terminal_recovery
                        or failure_reason == "provider_unavailable" and state.observed_function_call):
                    raise state.interrupted(failure_reason=failure_reason)
                raise _provider_error(None, _error_code(payload))
            pacer.settle(reservation, _token_usage(payload))
            return payload

        async def terminal_response(client, request_body):
            import httpx

            # Read raw HTTP bytes with the same size bound as image replies.
            response = await client.post("/responses", cast_to=httpx.Response, body=request_body, stream=True)
            data = bytearray()
            try:
                async for chunk in response.aiter_bytes(chunk_size=64 * 1024):
                    state.bytes += len(chunk)
                    if state.bytes > _MAX_TERMINAL_RESPONSE_BYTES:
                        raise StreamProtocolError("protocol_limit")
                    data.extend(chunk)
            finally:
                await response.aclose()
            try:
                payload = json.loads(data)
            except (ValueError, RecursionError):
                raise StreamProtocolError("sdk_response_validation") from None
            if (not isinstance(payload, dict) or not isinstance(payload.get("id"), str)
                    or not payload["id"] or payload.get("status") not in ("completed", "incomplete", "failed")):
                raise StreamProtocolError("invalid_terminal")
            measurement.observe(state)
            return finish(payload)

        async def stream_response(client):
            nonlocal state, stream_opened, reservation, terminal_recovery
            retried = False
            while True:
                use_terminal = False
                if cancellation is not None and cancellation.is_cancelled:
                    raise state.interrupted("cancelled")
                stream = await client.responses.create(**body)
                stream_opened = True
                report_activity(activity, "Generating image…" if image_generation else "Generating response…")
                try:
                    async with stream:
                        async for event in stream:
                            payload = state.accept(event)
                            measurement.observe(state)
                            if payload is not None:
                                return finish(payload)
                except (openai.APIStatusError, openai.APIConnectionError, openai.APIResponseValidationError):
                    raise
                except StreamProtocolError as exc:
                    if (exc.failure_reason != "unsupported_event" or phase != "reply"
                            or not tools or any(tool.get("type") != "function" for tool in tools)
                            or not state.unknown_event_before_output):
                        raise
                    # An additive stream event can be unfamiliar to this SDK.
                    # Discard this stream and validate a fresh complete reply.
                    record_stream_failure(log, state, reason=exc.failure_reason)
                    use_terminal = True
                except openai.APIError as exc:
                    # The SDK consumes SSE error envelopes before state.accept().
                    failure_reason, safe_code = _stream_error_diagnostic(_error_code(exc.body))
                    log.warning("OpenAI SDK stream error: category=%s code=%s", failure_reason, safe_code)
                    record_stream_failure(log, state, origin="sdk_envelope", reason=failure_reason, code=safe_code)
                    if (phase != "reply" or failure_reason != "provider_unavailable"
                            or not state.only_empty_lifecycle_events):
                        raise state.interrupted(failure_reason=failure_reason) from None
                else:
                    raise state.interrupted()

                # Start a fresh generation with the same input and local diagnostic ID.
                # The HTTP hook admits it separately against the API rate budget.
                pacer.settle(reservation)
                reservation = None
                if client.max_retries:
                    client = client.with_options(max_retries=0)
                if use_terminal or retried:
                    terminal_recovery = True
                    report_activity(activity, "Requesting the complete cloud reply…")
                    if cancellation is not None and cancellation.is_cancelled:
                        raise state.interrupted("cancelled")
                    state = new_stream_state(state.observer)
                    return await terminal_response(client, {**body, "stream": False})
                report_activity(activity, "Retrying the cloud response…")
                await asyncio.sleep(_EARLY_STREAM_RETRY_DELAY)
                state = new_stream_state(state.observer)
                retried = True

        async def request():
            nonlocal stream_opened, reservation, estimated_input, measured_input, token_ceiling
            nonlocal terminal_failure
            import httpx
            measurement.start()
            try:
                # One deadline includes connection, SDK backoff and stream reads.
                async with asyncio.timeout(self.config.timeout_seconds):
                    if cancellation is not None and cancellation.is_cancelled:
                        raise state.interrupted("cancelled")
                    if attachment_estimate is None:
                        body["max_output_tokens"] = pacer.output_allowance(
                            profile.id, estimated_input + 256, body["max_output_tokens"])
                        token_ceiling = pacer.request_token_ceiling(profile.id)
                        if body["max_output_tokens"] < 32:
                            raise CloudInferenceError("The input leaves no reply space within the API token rate limit.",
                                code=CloudErrorCode.RATE_LIMIT)
                        if body["max_output_tokens"] < profile.max_output_tokens:
                            report_activity(activity, "Fitting the reply to cloud capacity…")
                        reservation = await pacer.acquire(profile.id, estimated_input + 256 + body["max_output_tokens"],
                            activity=activity)
                        if websocket_runner is not None:
                            if recipient != self.processing_recipient():
                                raise recipient_changed()
                            signature_body = {key: value for key, value in body.items()
                                              if key not in {"input", "stream", "truncation"}}
                            websocket_signature = sha256(json.dumps(
                                signature_body, ensure_ascii=False, sort_keys=True,
                                separators=(",", ":"), allow_nan=False,
                            ).encode("utf-8")).hexdigest()
                            measurement.attempts += 1
                            report_activity(activity, "Generating response…")
                            try:
                                payload = await asyncio.to_thread(
                                    websocket_runner.request,
                                    body,
                                    turn_id=turn_id,
                                    request_signature=websocket_signature,
                                    previous_response_id=previous_response_id,
                                    incremental_input=incremental_input,
                                    state=state,
                                    after_event=lambda: measurement.observe(state),
                                    timeout=max(0.1, self.config.timeout_seconds - 0.25),
                                )
                                return finish(payload)
                            except ResponsesWebSocketError as exc:
                                if exc.started:
                                    cause = exc.__cause__
                                    if isinstance(cause, StreamProtocolError):
                                        raise state.interrupted(
                                            failure_reason=cause.failure_reason
                                        ) from None
                                    reason = "stream_timeout" if isinstance(cause, TimeoutError) else "stream_connection"
                                    raise state.interrupted(failure_reason=reason) from None
                                pacer.settle(reservation)
                                reservation = None
                                with self._lock:
                                    if self._websocket_runner is websocket_runner:
                                        self._websocket_runner = None
                                websocket_runner.close()
                    if runner.client is None:
                        runner.http_client = private_http_client(openai, event_hooks={"response": [no_quota_retry]})
                        runner.client = private_sdk_client(openai, api_key=api_key, base_url=self.config.base_url,
                            timeout=self.config.timeout_seconds, max_retries=self.config.max_retries,
                            http_client=runner.http_client)
                    if attachment_estimate is not None:
                        # Counting runs only on the worker, never in the composer
                        # or context meter. The source is native multimodal input,
                        # so base64 bytes cannot be treated as text tokens.
                        report_activity(activity, "Checking cloud attachment context…")
                        count_reservation = await pacer.acquire(profile.id, 1, activity=activity)
                        count_attempts = 0
                        async def count_request(request):
                            nonlocal count_attempts, count_reservation, admission_error
                            if recipient != self.processing_recipient():
                                admission_error = recipient_changed()
                                raise admission_error
                            if count_attempts:
                                try:
                                    count_reservation = await pacer.acquire(profile.id, 1, activity=activity)
                                except CloudInferenceError as exc:
                                    admission_error = exc
                                    raise
                            count_attempts += 1
                        async def count_headers(response):
                            pacer.settle(count_reservation, TokenUsage(input_tokens=0, output_tokens=0, total_tokens=0))
                            pacer.observe(profile.id, response.headers)
                            if response.status_code == 429:
                                await response.aread()
                                try:
                                    code = _error_code(response.json())
                                except ValueError:
                                    code = None
                                if code in _QUOTA_ERROR_CODES:
                                    response.headers["x-should-retry"] = "false"
                        runner.http_client.event_hooks["request"] = [wire_guard, count_request]
                        runner.http_client.event_hooks["response"] = [count_headers]
                        try:
                            count_body = {key: body[key] for key in (
                                "model", "input", "reasoning", "truncation", "tools", "tool_choice", "parallel_tool_calls", "text") if key in body}
                            counted = await runner.client.responses.input_tokens.count(**count_body)
                            actual = getattr(counted, "input_tokens", None)
                            if type(actual) is not int or actual < 0 or actual > 2**63 - 1:
                                raise _malformed()
                            estimated_input = actual
                            measured_input = actual
                            if actual + 256 > profile.max_input_tokens:
                                raise _provider_error(None, "context_length_exceeded")
                        finally:
                            pacer.settle(count_reservation, TokenUsage(input_tokens=0, output_tokens=0, total_tokens=0))
                        if cancellation is not None and cancellation.is_cancelled:
                            raise state.interrupted("cancelled")
                        ceiling = pacer.request_token_ceiling(profile.id)
                        token_ceiling = ceiling
                        allowance = pacer.output_allowance(profile.id, actual + 256, body["max_output_tokens"])
                        if allowance < 32:
                            raise CloudInferenceError("The attached input leaves no reply space within the API token rate limit. "
                                "Use fewer/smaller attachments or increase the model's API rate limit.", code=CloudErrorCode.RATE_LIMIT)
                        if count_only:
                            return {"status": "counted", "input_tokens": actual}
                        body["max_output_tokens"] = allowance
                        with self._lock:
                            self.last_attachment_capacity = {"input_tokens": actual,
                                "output_allowance": allowance, "token_rate_ceiling": ceiling}
                        if allowance < profile.max_output_tokens:
                            report_activity(activity, "Fitting the reply to cloud capacity…")
                    if attachment_estimate is not None:
                        reservation = await pacer.acquire(profile.id, estimated_input + 256 + body["max_output_tokens"],
                            activity=activity)
                    runner.http_client.event_hooks["request"] = [wire_guard, request_hook]
                    runner.http_client.event_hooks["response"] = [no_quota_retry]
                    if image_generation and runner.image_client is None:
                        runner.image_client = private_sdk_client(openai, api_key=api_key, base_url=self.config.base_url,
                            timeout=self.config.timeout_seconds, max_retries=0, http_client=runner.http_client)
                    client = runner.image_client if image_generation else runner.client
                    if not body["stream"]:
                        return await terminal_response(client, body)
                    return await stream_response(client)
            except asyncio.CancelledError:
                raise state.interrupted("cancelled") from None
            except (TimeoutError, openai.APITimeoutError, httpx.TimeoutException):
                if stream_opened:
                    raise state.interrupted(failure_reason="stream_timeout") from None
                raise CloudInferenceError("The OpenAI request timed out.", code=CloudErrorCode.TIMEOUT,
                    retryable=True, allow_local_fallback=True) from None
            except (openai.APIConnectionError, httpx.RequestError):
                if admission_error is not None:
                    raise admission_error from None
                if stream_opened:
                    raise state.interrupted(failure_reason="stream_connection") from None
                raise CloudInferenceError("OpenAI could not connect. Check the internet connection.",
                    code=CloudErrorCode.CONNECTION, retryable=True, allow_local_fallback=True) from None
            except openai.APIStatusError as exc:
                code = _error_code(exc.body)
                error = _provider_error(exc.status_code, code)
                if error.code == CloudErrorCode.PROVIDER_UNAVAILABLE:
                    terminal_failure = "provider_unavailable"
                    _, safe_code = _stream_error_diagnostic(code)
                    record_stream_failure(log, state, origin="http_response", reason=terminal_failure,
                        code=safe_code, http_status=exc.status_code)
                    if terminal_recovery:
                        raise state.interrupted(failure_reason=terminal_failure) from None
                if stream_opened:
                    error.allow_local_fallback = False
                raise error from None
            except StreamProtocolError as exc:
                if terminal_recovery or not body["stream"]:
                    terminal_failure = exc.failure_reason
                    record_stream_failure(log, state, origin="http_response", reason=terminal_failure)
                if stream_opened:
                    raise state.interrupted(failure_reason=exc.failure_reason) from None
                raise _malformed() from None
            except openai.APIResponseValidationError:
                if stream_opened:
                    raise state.interrupted(failure_reason="sdk_response_validation") from None
                raise _malformed() from None
            except openai.APIError:
                raise _malformed() from None
            except (ValueError, TypeError, AttributeError):
                if stream_opened:
                    raise state.interrupted(failure_reason="invalid_stream") from None
                raise _malformed() from None
            finally:
                # Output may arrive long after admission. Keep its capacity
                # reserved for a minute after completion/interruption too.
                pacer.settle(reservation)
        outcome, usage, interrupted = "error", TokenUsage(), None
        cloud_error = None
        payload = None
        try:
            payload = runner.run(request)
            outcome = "completed" if payload.get("status") in {"completed", "counted"} else "incomplete"
            usage = _token_usage(payload)
        except CancelledError:
            interrupted = state.interrupted("cancelled")
            outcome = "cancelled"
            raise interrupted from None
        except IncompleteResponseError as exc:
            interrupted = exc
            outcome = "cancelled" if exc.completion.finish_reason == "cancelled" else "incomplete"
            raise
        except CloudInferenceError as exc:
            cloud_error = exc
            raise
        except RuntimeError:
            self._ensure_open()
            raise CloudInferenceError("The OpenAI transport is unavailable.", code=CloudErrorCode.PROVIDER_UNAVAILABLE) from None
        finally:
            if terminal_usage is not None:
                usage = terminal_usage
            echoed_model = payload.get("model") if isinstance(payload, dict) else terminal_model
            effective_tier = payload.get("service_tier") if isinstance(payload, dict) else terminal_tier
            priced_id = profile.id if echoed_model is None else echoed_model
            # The estimator must receive the same public identity retained in metrics.
            priceable_model = (isinstance(priced_id, str) and priced_id in CHAT_CONTRACTS
                               and self._pricing is not None and self._pricing.active.for_model(priced_id) is not None)
            terminal = ("cancelled" if outcome == "cancelled" else
                        "transport_interrupted" if interrupted is not None else
                        "error" if outcome == "error" else "none")
            if isinstance(payload, dict) and payload.get("status") == "incomplete":
                details = payload.get("incomplete_details")
                reason = details.get("reason") if isinstance(details, dict) else None
                terminal = ({"max_output_tokens": "output_limit", "content_filter": "content_filter"}.get(reason, "provider_incomplete")
                            if isinstance(reason, str) else "provider_incomplete")
            metrics = measurement.finish(outcome, model=profile.id, reasoning_effort=profile.reasoning_effort,
                pricing_revision=pricing_revision if priceable_model else None,
                service_tier=effective_tier,
                cache_ttl=body.get("prompt_cache_options", {}).get("ttl", "30m"),
                regional_processing=False if self.config.base_url == "https://api.openai.com/v1" else None,
                configured_output_tokens=profile.max_output_tokens,
                effective_output_tokens=body["max_output_tokens"] if measurement.attempts else None,
                echoed_output_tokens=payload.get("max_output_tokens") if isinstance(payload, dict) else None,
                echoed_model=echoed_model,
                max_input_tokens=profile.max_input_tokens, measured_input_tokens=measured_input,
                token_rate_ceiling=token_ceiling, request_phase=state.request_phase,
                turn_id=state.turn_id, request_id=state.request_id, terminal_reason=terminal)
            if not count_only:
                with self._lock:
                    self.last_request_metrics = metrics
                record_request_metrics(log, metrics, usage)
            if interrupted is not None:
                interrupted.completion = interrupted.completion.model_copy(update={"request_metrics": metrics,
                    **({"usage": terminal_usage} if terminal_usage is not None else {})})
                interrupted.completion_history = (interrupted.completion,)
            if cloud_error is not None:
                cloud_error.completion = CompletionMetadata(finish_reason="error", usage=usage,
                    request_metrics=metrics, failure_reason=terminal_failure, request_phase=state.request_phase)
                cloud_error.completion_history = (cloud_error.completion,)
        input_tokens = reported_input_tokens(usage)
        if usage_scope is not None and outcome == "completed" and input_tokens:
            boundaries = [InputUsageBoundary.capture(inputs, input_tokens)]
            output = payload.get("output")
            output_tokens = usage.output_tokens
            if output_tokens is None and usage.total_tokens is not None:
                output_tokens = max(0, usage.total_tokens - input_tokens)
            if output_tokens is not None and isinstance(output, list) and output:
                boundaries.insert(0, InputUsageBoundary.capture([*inputs, *output], input_tokens + output_tokens))
            with self._lock:
                if recipient == self.processing_recipient() and context_revision == self.context_revision:
                    self._last_input_usage = usage_scope, tuple(boundaries)
        return _ResponsePayload(payload, profile.id, metrics,
            request_phase=state.request_phase, observed_function_call=state.observed_function_call)

    def respond_with_capabilities(self, messages: list[dict[str, str]],
                                  capabilities: Iterable[ModelCapabilityDefinition]) -> ModelResponse:
        return self._capability_response(messages, capabilities)

    def review_completion(self, messages, capabilities) -> ModelResponse:
        return self._capability_response(messages, capabilities, reviewing=True)

    def _capability_response(self, messages, capabilities, *, reviewing=False) -> ModelResponse:
        from app.security.tool_result_paths import ToolResultPaths
        messages = ToolResultPaths().messages(messages)
        definitions = model_capability_definitions(capabilities, require_nonempty=True)
        from app.inference.tool_generation import recovery_level, bounded_definitions, bounded_calls_fit, keeps_argument_rejections
        level = recovery_level() if not reviewing else 0
        tools = responses_function_tools(bounded_definitions(definitions, level))
        # Settled history is validated with the original schema, never narrowed
        # retroactively by the current generation-only bounds.
        inputs = responses_input(messages, definitions, model_id=self.active_model)
        inputs, estimate = self._project_attachments(inputs)
        from app.inference.local_images import has_image_inputs
        if has_image_inputs(messages):
            estimate = self.count_image_message_tokens(messages)
        previous_ids = {item["call_id"] for item in inputs if item.get("type") == "function_call"}
        # Keep definitions for validating/replaying settled calls, while preventing
        # assessment from initiating another filesystem/verification tool chain.
        options = {"tool_choice": "none", "request_phase": "completion_review"} if reviewing else {}
        if reviewing:
            options["text_format"] = {"type": "json_schema", "name": "completion_review", "strict": True,
                                      "schema": completion_review_schema(messages)}
        try:
            payload = (self._request(inputs, tools=tools, source_messages=messages, **options) if estimate is None else
                       self._request(inputs, tools=tools, attachment_estimate=estimate,
                                     source_messages=messages, **options))
        except IncompleteResponseError as exc:
            return ModelResponse.failure(ModelProtocolFailureCode.STREAM_INTERRUPTED,
                "The OpenAI stream ended before a validated terminal response.").model_copy(
                    update={"completion": exc.completion, "partial_text": exc.partial_text})
        result = normalize_tool_response(payload, definitions, previous_ids=previous_ids,
                                         keep_argument_rejections=keeps_argument_rejections() and not reviewing and not level)
        if (level and not result.completion.incomplete and result.capability_calls
                and not bounded_calls_fit(result.capability_calls, level)):
            return ModelResponse.failure(ModelProtocolFailureCode.RECOVERY_BOUNDS_EXCEEDED,
                "The complete proposal exceeded the recovery operation bounds; no call was dispatched.").model_copy(
                    update={"completion": result.completion})
        if result.protocol_failure is None and not result.rejected_calls and not result.completion.incomplete:
            result = result.model_copy(update={"openai_response": self._replay(payload)})
        return result

    def count_capability_schema_tokens(self, definitions) -> int:
        tools = responses_function_tools(definitions)
        # Keep the existing conservative byte-based reserve, using actual wire
        # schemas after strict/nullable conversion instead of domain schemas.
        return estimate_schema_tokens(tools)

    def count_context_message_tokens(self, messages):
        from app.inference.local_images import has_image_inputs
        if has_image_inputs(messages):
            return self.count_image_message_tokens(messages)
        if has_attachments(messages):
            return self.count_attachment_message_tokens(messages)
        return estimate_input_tokens(context_input_items(messages, self.active_model))

    def count_image_message_tokens(self, messages):
        from app.inference.local_images import image_accounting_messages
        countable = image_accounting_messages(messages)
        images = sum(part.get("type") == "image_url" for message in messages
            if isinstance(message.get("content"), list) for part in message["content"])
        # Bounded inspection viewports; conservative image reserve, never count
        # base64 as text tokens. Provider usage remains authoritative.
        estimate = (self.count_attachment_message_tokens(countable) if has_attachments(countable) else
            estimate_input_tokens(context_input_items(countable, self.active_model)))
        return estimate + images * 16384

    def count_message_tokens(self, messages):
        return self.count_context_message_tokens(messages)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._attachments = None
            self._attachment_counts.clear()
            self._last_input_usage = None
            self.last_attachment_capacity = None
            runner, self._runner = self._runner, None
            websocket_runner, self._websocket_runner = self._websocket_runner, None
            self._api_key = ""
            self._text_observer = None
            self._request_cancellation = None
        try:
            self._close_runner(runner)
        finally:
            if websocket_runner is not None:
                websocket_runner.close()
            self.model_discovery.close()
