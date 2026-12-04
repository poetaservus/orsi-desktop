"""Opt-in task context policy; independent of model sampling and tool authority."""
from math import isfinite
from pydantic import BaseModel, ConfigDict, Field, model_validator


class CompactionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    enabled: bool = False
    soft_threshold: float = Field(default=0.80, gt=0, lt=1)
    target_fraction: float = Field(default=0.50, gt=0, lt=1)
    recent_tokens: int = Field(default=2048, ge=0, le=32768)
    summary_tokens: int = Field(default=4096, ge=128, le=32768)
    timeout_seconds: float = Field(default=60.0, gt=0, le=300)
    max_windows: int = Field(default=64, ge=1, le=1024)
    max_checkpoint_bytes: int = Field(default=64 * 1024 * 1024, ge=4096, le=128 * 1024 * 1024)

    @model_validator(mode="after")
    def valid_policy(self):
        if self.target_fraction >= self.soft_threshold or not isfinite(self.timeout_seconds):
            raise ValueError("Compaction target must be below its trigger and timeout must be finite.")
        return self
