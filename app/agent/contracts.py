from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.inference.engine import InferenceUnavailable
from app.inference.completion import CompletionMetadata
from app.task_engine.contracts import ProgressView
from app.conversation.retired_office import OfficeFailure
from app.inference.protocol import ModelCapabilityCall, model_capability_calls_message, model_capability_result_message
from app.capabilities.contracts import CapabilityResult
from app.agent.goals import TaskGoal
from app.agent.task_completion import CompletionReview
from app.agent.review_diagnostics import ReviewFailure
from app.agent.context_diagnostics import ContextRecoveryFailure
from app.settings.agent_limits import (
    MAX_AGENT_STEPS, MAX_AGENT_CAPABILITY_CALLS,
)


class AgentRunStatus(StrEnum):
    COMPLETED = "completed"
    INCOMPLETE = "incomplete"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"
    STEP_LIMIT = "step_limit"
    CAPABILITY_CALL_LIMIT = "capability_call_limit"
    REPEATED_CALL = "repeated_call"
    PROTOCOL_FAILURE_LIMIT = "protocol_failure_limit"
    SEMANTIC_CORRECTION_LIMIT = "semantic_correction_limit"
    MODEL_REQUEST_LIMIT = "model_request_limit"
    APPROVAL_REQUIRED = "approval_required"
    TRANSCRIPT_LIMIT = "transcript_limit"
    CONTEXT_LIMIT = "context_limit"
    MODEL_UNAVAILABLE = "model_unavailable"
    ACTION_OUTCOME_UNKNOWN = "action_outcome_unknown"
    INTERNAL_FAILURE = "internal_failure"


class SettledCall(BaseModel):
    """One settled result, independent of any later model or batch outcome."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    provider_message_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
    call: ModelCapabilityCall
    result: CapabilityResult
    assistant_text: str | None = Field(default=None, min_length=1, max_length=1_000_000)

    @model_validator(mode="after")
    def validate_pair(self):
        if self.call.capability != self.result.capability:
            raise ValueError("Settled results must match their generating call.")
        self.messages()  # Enforce the existing transcript size/JSON boundary.
        return self

    def messages(self) -> list[dict]:
        return [model_capability_calls_message((self.call,), provider_message_id=self.provider_message_id,
                                              assistant_text=self.assistant_text),
                model_capability_result_message(self.call, self.result.model_dump(mode="json"),
                                                provider_message_id=self.provider_message_id)]


class BlockedCallAttempt(BaseModel):
    """Content-free diagnosis of a proposed call stopped before dispatch.

    This is deliberately not a ModelCapabilityCall: retaining raw arguments here
    would both expose private content and make an unsettled proposal look replayable.
    """

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    capability: str = Field(min_length=3, max_length=128,
        pattern=r"^[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)+$")
    fingerprint: str = Field(pattern=r"^[a-f0-9]{64}$")
    repetition_count: int = Field(ge=1, le=MAX_AGENT_CAPABILITY_CALLS + 1)
    target_kind: Literal["source_file", "project", "office_document", "application", "other"] = "other"
    prerequisite_reason: Literal["source_read_required", "repair_diagnosis_required",
        "current_evidence_required", "unchanged_recovery_state"] | None = None
    evidence_receipt: str | None = Field(default=None,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
    # Runtime-observed, per-turn progress only; this is not a native Office
    # revision or a statement that the full document was independently checked.
    office_progress_revision: int | None = Field(default=None, ge=0, le=MAX_AGENT_CAPABILITY_CALLS)
    office_state_reason: Literal["no_progress_observed", "current_revision_already_saved",
        "snapshot_required", "session_blocked", "connection_changed", "retry_allowance_exhausted",
        "export_already_committed"] | None = None


class CompactionReading(BaseModel):
    """Numeric checkpoint diagnostics; never retains summary or transcript contents."""
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    created_at: str
    before_tokens: int = Field(ge=0)
    after_tokens: int = Field(ge=0)


class AgentRunResult(BaseModel):
    """One bounded terminal outcome from an AgentRuntime invocation."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    engine_schema: Literal["orsi.task-engine.v1", "orsi.t3-runtime.v1"] | None = None
    task_progress: ProgressView | None = None
    office_failure: OfficeFailure | None = None

    status: AgentRunStatus
    run_receipt_unavailable: bool = False
    # Absent in historical outcomes and when execution stops before final settlement.
    fulfillment: Literal["verified_delivery", "unfinished", "unknown"] | None = None
    assistant_text: str | None = Field(default=None, min_length=1, max_length=1_000_000)
    message: str | None = Field(default=None, min_length=1, max_length=500)
    steps: int = Field(ge=0)
    capability_calls: int = Field(ge=0)
    protocol_failures: int = Field(ge=0)
    consecutive_format_failures: int = Field(default=0, ge=0, le=MAX_AGENT_STEPS)
    semantic_corrections: int = Field(default=0, ge=0)
    output_repairs: int = Field(default=0, ge=0, le=2)
    model_requests: int = Field(default=0, ge=0)
    # Includes compaction requests; it is accounting, not the execution budget.
    inference_requests: int = Field(default=0, ge=0)
    estimated_input_tokens: int = Field(default=0, ge=0)
    context_projections: int = Field(default=0, ge=0)
    context_compactions: int = Field(default=0, ge=0)
    last_compaction: CompactionReading | None = None
    compaction_failures: int | None = Field(default=None, ge=0)
    context_recovery_failure: ContextRecoveryFailure | None = None
    completion: CompletionMetadata = Field(default_factory=CompletionMetadata)
    completion_history: tuple[CompletionMetadata, ...] = Field(default=())
    partial_text: str | None = Field(default=None, min_length=1, max_length=1_000_000)
    # A generated answer can survive continued verification without becoming a
    # successful terminal answer or a replayable capability request.
    proposed_answer: str | None = Field(default=None, min_length=1, max_length=1_000_000)
    blocked_attempt: BlockedCallAttempt | None = None
    settled_calls: tuple[SettledCall, ...] = Field(default=())
    goal: TaskGoal | None = None
    completion_review: CompletionReview | None = None
    # None preserves the meaning of outcomes saved before evidence anchoring.
    completion_review_current: bool | None = None
    completion_review_receipt_count: int | None = Field(default=None, ge=0, le=MAX_AGENT_CAPABILITY_CALLS)
    delivered_visuals: tuple[str, ...] = Field(default=())
    review_failures: tuple[ReviewFailure, ...] = Field(default=(), max_length=MAX_AGENT_STEPS)

    @property
    def execution_completed(self) -> bool:
        return self.status == AgentRunStatus.COMPLETED or self.fulfillment == "unfinished"

    @model_validator(mode="after")
    def validate_terminal_outcome(self):
        if self.fulfillment is not None:
            expected = AgentRunStatus.INCOMPLETE if self.fulfillment == "unfinished" else AgentRunStatus.COMPLETED
            if self.status != expected or self.completion.incomplete:
                raise ValueError("Fulfillment evidence requires a naturally settled response.")
        if self.completion_review is not None:
            if self.goal is None or self.completion_review.goal_id != self.goal.goal_id:
                raise ValueError("Completion reviews must belong to the current goal.")
            if self.status == AgentRunStatus.COMPLETED and self.completion_review.status != "ready":
                raise ValueError("Unfinished reviews cannot complete a task.")
        if self.status == AgentRunStatus.COMPLETED:
            if (self.assistant_text is None or self.message is not None
                    or self.completion.incomplete or self.partial_text is not None):
                raise ValueError("Completed agent runs require assistant text only.")
        elif self.assistant_text is not None or self.message is None:
            raise ValueError("Stopped agent runs require one bounded status message.")
        return self


def model_unavailable_message(exc: InferenceUnavailable) -> str:
    """Return a bounded user-safe provider failure without suppressing useful detail."""
    detail = str(exc).strip()
    if not detail:
        return "The selected model provider is unavailable."
    return f"The selected model provider is unavailable: {detail}"[:500]
