"""Completion state retained alongside text, without changing string callers."""
from typing import Annotated, Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, model_serializer

from app.capabilities.contracts import CapabilityErrorCode
from app.inference.diagnostics import completion_diagnostics
from app.inference.openai_metrics import OpenAIRequestMetrics
from app.settings.agent_limits import MAX_AGENT_CAPABILITY_CALLS


UnverifiedClaim = Literal["saved_changes", "completed_tests", "passed_checks", "completed_checks",
                          "completed_inspection", "required_output_files", "visual_verification", "visual_cleanup"]
MAX_UNVERIFIED_STATEMENTS = 32
MAX_UNVERIFIED_STATEMENT_CHARS = 512
_UnverifiedStatement = Annotated[str, Field(min_length=1, max_length=MAX_UNVERIFIED_STATEMENT_CHARS)]
_HistoricalPreviewBlock = Literal[
    "consent_required", "recipient_changed", "vision_unavailable", "visual_scope_required",
    "source_unavailable", "source_changed", "unsupported_source", "source_limit",
    "credential_detected", "preview_unavailable", "evidence_unavailable", "not_dispatched", "delivery_unconfirmed",
]

ResponseFailureReason = Literal[
    "stream_ended", "stream_timeout", "stream_connection", "invalid_stream",
    "protocol_limit", "invalid_sequence", "invalid_identity", "missing_creation",
    "invalid_terminal", "contradictory_output", "invalid_output_item", "invalid_message_part",
    "invalid_text", "text_limit", "orphan_tool_arguments", "unknown_completed_item",
    "unsupported_event", "invalid_lifecycle", "provider_failed", "provider_incomplete", "unfinished_tool_call",
    "output_limit", "content_filter", "cancelled",
    "provider_stream_error", "provider_rate_limit", "provider_quota", "provider_context_overflow",
    "provider_authentication", "provider_permission", "provider_unavailable", "provider_bad_request",
    "sdk_response_validation",
]
# Fixed local wording only: provider messages, event values and exception text
# must never become a diagnostic or status message.
_FAILURE_MESSAGES = {
    "stream_ended": "The cloud stream ended without a completion event.",
    "stream_timeout": "The cloud stream timed out before completion.",
    "stream_connection": "The cloud connection was interrupted before completion.",
    "invalid_stream": "The cloud response stream could not be decoded.",
    "protocol_limit": "The cloud stream exceeded its protocol limit for events or size.",
    "invalid_sequence": "The cloud stream had an invalid event sequence.",
    "invalid_identity": "The cloud stream had an invalid response identity.",
    "missing_creation": "The cloud stream was missing its creation event.",
    "invalid_terminal": "The cloud completion event did not match its response.",
    "contradictory_output": "The cloud completion event contradicted earlier output.",
    "invalid_output_item": "The cloud stream contained an invalid output item.",
    "invalid_message_part": "The cloud stream contained an invalid message part.",
    "invalid_text": "The cloud stream contained an invalid text event.",
    "text_limit": "The cloud stream exceeded its text size limit.",
    "orphan_tool_arguments": "The cloud stream contained tool arguments without a matching call.",
    "unknown_completed_item": "The cloud stream completed an unknown output item.",
    "unsupported_event": "The cloud stream contained an event Orsi does not support.",
    "invalid_lifecycle": "The cloud stream contained an invalid lifecycle event.",
    "provider_failed": "The cloud provider reported a failed response.",
    "provider_incomplete": "The cloud provider reported an incomplete response.",
    "unfinished_tool_call": "The cloud provider returned an unfinished tool call.",
    "output_limit": "The cloud response reached its output token limit.",
    "content_filter": "The cloud response was interrupted by the provider's content filter.",
    "cancelled": "The cloud response was stopped.",
    "provider_stream_error": "The cloud provider reported an error during streaming.",
    "provider_rate_limit": "The cloud provider's rate limit was reached during streaming. Try again later.",
    "provider_quota": "The cloud provider reported a quota or billing limit during streaming.",
    "provider_context_overflow": "The cloud provider reported that the request exceeds its context limit.",
    "provider_authentication": "The cloud provider rejected authentication during streaming.",
    "provider_permission": "The cloud provider rejected access to the request or model during streaming.",
    "provider_unavailable": "The cloud provider reported an internal error during streaming. Try again later.",
    "provider_bad_request": "The cloud provider rejected the request during streaming.",
    "sdk_response_validation": "The cloud response did not match the SDK's expected format.",
}


class TokenUsage(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    cached_input_tokens: int | None = Field(default=None, ge=0)
    cache_write_tokens: int | None = Field(default=None, ge=0)
    reasoning_tokens: int | None = Field(default=None, ge=0)


class _HistoricalToolFailure(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    name: str = Field(min_length=1, max_length=128)
    error_code: CapabilityErrorCode


class CompletionMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    finish_reason: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_.:-]{1,64}$")
    usage: TokenUsage = Field(default_factory=TokenUsage)
    interrupted: bool = False
    request_metrics: OpenAIRequestMetrics | None = None
    failure_reason: ResponseFailureReason | None = None
    # A runtime recovery stop is separate from a provider response failure.
    local_stop_reason: Literal[
        "repeated_call", "semantic_correction_limit", "incomplete", "cancelled", "timed_out",
        "step_limit", "capability_call_limit", "protocol_failure_limit", "model_request_limit", "action_outcome_unknown",
        "approval_required", "transcript_limit", "context_limit", "model_unavailable", "internal_failure",
    ] | None = None
    # Missing in older histories: absence is not proof a function call existed.
    request_phase: Literal['reply', 'completion_review', 'image_generation', 'context_compaction'] | None = None
    observed_function_call: bool | None = None
    unverified_claims: tuple[UnverifiedClaim, ...] = Field(default=(), max_length=len(get_args(UnverifiedClaim)))
    # Local presentation excerpts. Provider request diagnostics export only the fixed claim categories.
    unverified_statements: tuple[_UnverifiedStatement, ...] = Field(default=(), max_length=MAX_UNVERIFIED_STATEMENTS)
    additional_unverified_statements: int = Field(default=0, ge=0, le=1_000_000)
    # Saved diagnostic metadata has no role in selecting, authorizing or replaying tools.
    failed_tools: tuple[_HistoricalToolFailure, ...] = Field(default=(), max_length=MAX_AGENT_CAPABILITY_CALLS)
    blocked_pdf_previews: tuple[_HistoricalPreviewBlock, ...] = Field(default=(), max_length=MAX_AGENT_CAPABILITY_CALLS)

    @model_serializer(mode="wrap")
    def omit_empty_historical_diagnostics(self, serialize):
        value = serialize(self)
        if not self.unverified_statements:
            value.pop("unverified_statements", None)
        if not self.additional_unverified_statements:
            value.pop("additional_unverified_statements", None)
        if not self.failed_tools:
            value.pop("failed_tools", None)
        if not self.blocked_pdf_previews:
            value.pop("blocked_pdf_previews", None)
        return value

    @property
    def failure_message(self) -> str | None:
        if self.finish_reason == "agent_budget_limit":
            return "Task paused at its cloud work budget; completed operations are retained."
        return _FAILURE_MESSAGES.get(self.failure_reason)

    @property
    def incomplete(self) -> bool:
        return (self.local_stop_reason is not None or self.interrupted
                or self.finish_reason in {"length", "content_filter", "cancelled", "error"})

    @classmethod
    def from_payload(cls, payload: Any):
        diagnostics = completion_diagnostics(payload)
        usage = payload.get("usage") if isinstance(payload, dict) else None
        total = usage.get("total_tokens") if isinstance(usage, dict) else None
        if type(total) is not int or total < 0:
            total = None
        return cls(finish_reason=diagnostics.finish_reason, usage=TokenUsage(
            input_tokens=diagnostics.input_tokens, output_tokens=diagnostics.output_tokens,
            total_tokens=total))


_QUESTION_UNSET = object()


class CompletionText(str):
    """A string-compatible value with immutable completion metadata attached.

    Plain strings from older/custom adapters remain supported. Application code
    must rewrap transformed text explicitly rather than silently dropping state.
    """
    def __new__(cls, content: str, completion: CompletionMetadata | None = None,
                history: tuple[CompletionMetadata, ...] | None = None, *, status_message: str | None = None,
                openai_response=None, generated_images=None, question_batch=_QUESTION_UNSET, office_failure=None,
                interactive_response=_QUESTION_UNSET, interactive_issue=_QUESTION_UNSET, generated_files=None):
        value = super().__new__(cls, content)
        value.completion = completion or getattr(content, "completion", CompletionMetadata())
        value.completion_history = history if history is not None else getattr(
            content, "completion_history", (value.completion,))
        value.status_message = status_message or getattr(content, "status_message", None)
        value.office_failure = office_failure or getattr(content, "office_failure", None)
        value.openai_response = openai_response or getattr(content, "openai_response", None)
        value.generated_images = tuple(generated_images if generated_images is not None else
                                       getattr(content, "generated_images", ()))
        value.generated_files = tuple(generated_files if generated_files is not None else
                                      getattr(content, "generated_files", ()))
        value.question_batch = getattr(content, "question_batch", None) if question_batch is _QUESTION_UNSET else question_batch
        value.interactive_response = (getattr(content, "interactive_response", None)
            if interactive_response is _QUESTION_UNSET else interactive_response)
        value.interactive_issue = (getattr(content, "interactive_issue", None)
            if interactive_issue is _QUESTION_UNSET else interactive_issue)
        return value

    @property
    def partial_text(self) -> str | None:
        return str(self) if self.completion.incomplete else None


class IncompleteResponseError(RuntimeError):
    def __init__(self, message: str, completion: CompletionMetadata,
                 partial_text: str | None = None, history=()):
        super().__init__(message)
        self.completion = completion
        self.partial_text = partial_text
        self.completion_history = history or (completion,)


class AgentStoppedError(RuntimeError):
    """A local bounded stop, distinct from provider response incompleteness."""
    def __init__(self, result):
        super().__init__(result.message)
        self.status = result.status
        self.completion = result.completion
        self.partial_text = result.partial_text
        self.completion_history = result.completion_history


def auxiliary_response(inference, messages, completion_observer=None):
    """Preserve helper usage through the same completion-metadata boundary.

    Selection/presentation retains its original request and validation behavior.
    Only immutable metadata is observed, including on failed model responses.
    """
    try:
        response = inference.respond(messages)
    except BaseException as error:
        if completion_observer is not None:
            history = getattr(error, "completion_history", ()) or (
                getattr(error, "completion", CompletionMetadata(request_phase="reply")),)
            completion_observer(tuple(item.model_copy(update={"request_phase": item.request_phase or "reply"})
                                      for item in history if isinstance(item, CompletionMetadata)))
        raise
    if completion_observer is not None:
        history = getattr(response, "completion_history", ()) or (
            getattr(response, "completion", CompletionMetadata(request_phase="reply")),)
        completion_observer(tuple(item.model_copy(update={"request_phase": item.request_phase or "reply"})
                                  for item in history if isinstance(item, CompletionMetadata)))
    return response
