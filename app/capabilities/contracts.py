from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, ClassVar, Generic, Protocol, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from app.runtime.cancellation import CancellationToken, TaskCancelled

log = logging.getLogger(__name__)


class HostAccessPolicyProtocol(Protocol):
    """Narrow tool-facing view of host path resolution authority."""

    def resolve_read(self, raw: str) -> Any: ...


class PermissionClass(StrEnum):
    READ = "read"
    WRITE = "write"
    EXECUTE = "execute"
    SYSTEM = "system"


class ExecutionIsolation(StrEnum):
    IN_PROCESS_COOPERATIVE = "in_process_cooperative"
    SUBPROCESS_REQUIRED = "subprocess_required"


class CapabilityErrorCode(StrEnum):
    INVALID_ARGUMENTS = "invalid_arguments"
    UNKNOWN_CAPABILITY = "unknown_capability"
    DISABLED_CAPABILITY = "disabled_capability"
    PERMISSION_DENIED = "permission_denied"
    NOT_FOUND = "not_found"
    INACCESSIBLE = "inaccessible"
    NOT_DISPATCHED = "not_dispatched"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"
    OUTPUT_LIMITED = "output_limited"
    INVALID_OUTPUT = "invalid_output"
    EXECUTOR_BUSY = "executor_busy"
    CALL_REPLAYED = "call_replayed"
    EXECUTOR_UNAVAILABLE = "executor_unavailable"
    ISOLATION_REQUIRED = "isolation_required"
    INTERNAL_ERROR = "internal_error"
    OUTCOME_UNKNOWN = "outcome_unknown"


class CapabilityFailure(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    code: CapabilityErrorCode
    message: str = Field(min_length=1, max_length=500)
    details: list[dict[str, Any]] = Field(default_factory=list, max_length=32)


class CapabilityResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    call_id: str = Field(min_length=1, max_length=128)
    capability: str = Field(min_length=1, max_length=128)
    success: bool
    output: dict[str, Any] | None = None
    error: CapabilityFailure | None = None
    duration_ms: int = Field(ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def is_undispatched_refusal(self) -> bool:
        """Identify a runtime refusal recorded without a capability dispatch."""
        return (self.metadata.get("undispatched") is True and self.error is not None
                and self.error.code in {CapabilityErrorCode.CALL_REPLAYED, CapabilityErrorCode.NOT_DISPATCHED})

    @model_validator(mode="after")
    def validate_outcome(self):
        if self.success and self.error is not None:
            raise ValueError("A successful result cannot contain an error.")
        if not self.success and self.error is None:
            raise ValueError("A failed result must contain an error.")
        return self


@dataclass(frozen=True)
class CapabilityContext:
    call_id: str
    session_id: str
    turn_id: str
    portable_root: Path
    allowed_read_roots: tuple[Path, ...]
    cancellation: CancellationToken
    host_access_policy: HostAccessPolicyProtocol | None = None
    authorized_resource: str | None = None
    authorized_resource_identity: str | None = None
    explicit_approval: bool = False  # A consumed exact-call approval, reviewed or automatic.
    project_sources: tuple[tuple[str, str], ...] = ()  # Host-only frozen source hashes, never model arguments.
    activity_observer: Callable[[str], None] | None = field(default=None, repr=False, compare=False)
    project_tool_result: Callable[[dict], dict] | None = field(default=None, repr=False, compare=False)
    check_cloud_source: Callable[[Any], None] | None = field(default=None, repr=False, compare=False)


class CapabilityExecutionError(RuntimeError):
    def __init__(self, code: CapabilityErrorCode, message: str):
        super().__init__(message)
        self.code = code


class CapabilityArgumentError(ValueError):
    """Structured validation failure raised before any capability can execute."""

    def __init__(self, failure: CapabilityFailure):
        super().__init__(failure.message)
        self.failure = failure


ArgumentsT = TypeVar("ArgumentsT", bound=BaseModel)


class Capability(ABC, Generic[ArgumentsT]):
    available: bool = True
    requires_exact_approval: bool = False
    name: ClassVar[str]
    description: ClassVar[str]
    arguments_model: ClassVar[type[BaseModel]]
    permission: ClassVar[PermissionClass]
    timeout_seconds: ClassVar[float]
    execution_isolation: ClassVar[ExecutionIsolation]
    # Legacy catalog metadata; sequential settlement no longer uses this as a response-shape gate.
    max_calls_per_batch: ClassVar[int] = 1

    def validate_arguments(self, raw_arguments: Any) -> ArgumentsT:
        """Validate untrusted arguments without executing capability code."""
        try:
            return self.arguments_model.model_validate(raw_arguments)
        except ValidationError as exc:
            details = [
                {
                    "location": [str(item) for item in error["loc"]],
                    "type": error["type"],
                    "message": error["msg"],
                }
                for error in exc.errors(include_url=False, include_input=False)[:32]
            ]
            raise CapabilityArgumentError(
                CapabilityFailure(
                    code=CapabilityErrorCode.INVALID_ARGUMENTS,
                    message=self.argument_error_message(details),
                    details=details,
                )
            ) from exc

    def argument_error_message(self, details: list[dict[str, Any]]) -> str:
        return "The capability arguments did not match the required schema."

    def permission_resource(
        self,
        arguments: ArgumentsT,
        context: CapabilityContext,
    ) -> Path | None:
        """Return the canonical resource used for permission matching, if any."""
        del arguments, context
        return None

    def invoke(self, raw_arguments: Any, context: CapabilityContext) -> CapabilityResult:
        started = perf_counter()
        try:
            arguments = self.validate_arguments(raw_arguments)
        except CapabilityArgumentError as exc:
            return self._failure(
                context,
                started,
                exc.failure.code,
                exc.failure.message,
                details=exc.failure.details,
            )

        try:
            context.cancellation.raise_if_cancelled()
            output = self.execute_bound(arguments, context)
            context.cancellation.raise_if_cancelled()
            return CapabilityResult(
                call_id=context.call_id,
                capability=self.name,
                success=True,
                output=output,
                duration_ms=self._duration_ms(started),
                metadata={
                    "permission": self.permission.value,
                    "result_schema_version": 1,
                },
            )
        except TaskCancelled:
            return self._failure(
                context,
                started,
                CapabilityErrorCode.CANCELLED,
                "The capability call was cancelled.",
            )
        except CapabilityExecutionError as exc:
            return self._failure(context, started, exc.code, str(exc))
        except Exception:
            log.exception("Unhandled capability failure: %s", self.name)
            return self._failure(
                context,
                started,
                CapabilityErrorCode.INTERNAL_ERROR,
                "The capability failed unexpectedly.",
            )

    @abstractmethod
    def execute(self, arguments: ArgumentsT, context: CapabilityContext) -> dict[str, Any]:
        raise NotImplementedError

    def execute_bound(self, arguments: ArgumentsT, context: CapabilityContext) -> dict[str, Any]:
        workspace = getattr(self, "workspace", None)
        if workspace is not None and self.permission in {PermissionClass.WRITE, PermissionClass.EXECUTE}:
            return workspace.execute(self, arguments, context)
        return self.execute(arguments, context)

    def permission_resource_identity(self, arguments: ArgumentsT, context: CapabilityContext) -> str | None:
        """Optional precondition identity bound to the approval and rechecked by a write."""
        return None

    def approval_preview(self, arguments: ArgumentsT, context: CapabilityContext) -> str | None:
        """Optional plain-text side-effect preview shown only in the trusted approval UI."""
        del arguments, context
        return None

    def approval_details(self, arguments: ArgumentsT, context: CapabilityContext) -> tuple[str | None, str | None]:
        """Return preview and identity together; snapshot-based capabilities override this."""
        preview = self.approval_preview(arguments, context)
        return preview, self.permission_resource_identity(arguments, context)

    def _failure(
        self,
        context: CapabilityContext,
        started: float,
        code: CapabilityErrorCode,
        message: str,
        *,
        details: list[dict[str, Any]] | None = None,
    ) -> CapabilityResult:
        return CapabilityResult(
            call_id=context.call_id,
            capability=self.name,
            success=False,
            error=CapabilityFailure(code=code, message=message, details=details or []),
            duration_ms=self._duration_ms(started),
            metadata={
                "permission": self.permission.value,
                "result_schema_version": 1,
            },
        )

    @staticmethod
    def _duration_ms(started: float) -> int:
        return max(0, int((perf_counter() - started) * 1000))
