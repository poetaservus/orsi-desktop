"""Read-only schema for completion reviews saved by older versions."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.agent.completion_evidence import ReviewEvidence
from app.settings.agent_limits import MAX_AGENT_CAPABILITY_CALLS


class CompletionAssessment(BaseModel):
    """A model assessment of coverage; it does not independently verify behaviour."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True)
    goal_id: str = Field(pattern=r"^turn-[1-9][0-9]*$")
    status: Literal["ready", "continue", "blocked"]
    remaining: tuple[str, ...] = Field(max_length=32, repr=False)

    @model_validator(mode="after")
    def validate_remaining(self):
        if any(not item.strip() or len(item) > 1000 for item in self.remaining):
            raise ValueError("Remaining requirements must be bounded non-empty text.")
        if (self.status == "ready") != (not self.remaining):
            raise ValueError("Only a ready review has no remaining requirements.")
        return self


class CompletionReview(CompletionAssessment):
    """Durable semantic assessment plus independently reconstructed evidence."""
    evidence: tuple[ReviewEvidence, ...] = Field(default=(), max_length=MAX_AGENT_CAPABILITY_CALLS)
    evidence_origin: Literal['model', 'runtime'] = 'model'
    # Missing in old histories: preserve their original project/shell ledger.
    ledger_version: Literal[1, 2] = 1
