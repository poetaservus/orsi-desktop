"""Read-only compatibility for persisted Office failure and tool records."""
from typing import Literal
from pydantic import Field
from app.task_engine.contracts import Contract, Digest

Phase = Literal["discovery", "selection", "preparation", "approval", "mutation", "verification",
    "save", "release", "completion"]
FailureCode = Literal["cancelled", "deadline", "scope_limit", "payload_limit", "cell_limit",
    "scope_changed", "binding_changed", "busy", "native_failure", "protocol", "worker_stopped",
    "snapshot_expired", "snapshot_limit", "observer_failed", "unsupported", "writer_busy",
    "legacy_active", "writer_unavailable", "replayed", "uncertain", "host_failure",
    "permission_denied", "no_documents", "invalid_selection", "incomplete_model", "model_protocol",
    "needs_input", "unreleased", "completion_incomplete", "selection_failed", "ledger_unavailable",
    "request_limit", "operation_limit", "stalled", "clock_invalid", "conflict_limit"]
Source = Literal["unknown", "app.office.worker", "app.office.kernel_worker", "app.office.client",
    "app.office.kernel_client", "app.office.native_decimal", "app.office.native_excel",
    "app.office.read_service", "app.office.deadline", "app.office.decimal_task",
    "app.office.task_service", "app.office.desktop_workflow", "app.conversation.decimal_adapter",
    "app.office.writer_lease", "app.office.native_charts", "app.office.surface_inventory",
    "app.office.native_surface", "app.office.service", "app.office.native_chart", "app.office.native_layout",
    "app.mcp.office_com", "app.mcp.office_live_excel", "app.mcp.office_excel"]
Category = Literal["none", "office", "com", "timeout", "os", "value", "type", "runtime", "other"]


class OfficeFailure(Contract):
    code: FailureCode
    phase: Phase
    source: Source = "unknown"
    line: int | None = Field(default=None, ge=1, le=1000000)
    category: Category = "none"
    hresult: int | None = Field(default=None, ge=-2147483648, le=4294967295)
    request_id: int | None = Field(default=None, ge=1, le=1000000000)
    task_digest: Digest | None = None
    target_digest: Digest | None = None
    operation_digest: Digest | None = None
    generation: int | None = Field(default=None, ge=0)
    elapsed_seconds: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    timeout_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    step_timeout_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    model_requests: int = Field(default=0, ge=0, le=128)
    max_model_requests: int | None = Field(default=None, ge=0, le=128)
    operations: int = Field(default=0, ge=0, le=256)
    max_operations: int | None = Field(default=None, ge=0, le=256)
    write_state: Literal["not_dispatched", "no_changes", "unsaved", "saved", "uncertain"] = "not_dispatched"
    revision: int | None = Field(default=None, ge=0)
    verified_revision: int | None = Field(default=None, ge=0)
    saved_revision: int | None = Field(default=None, ge=0)
    worker_released: bool | None = None
    worker_forced_stops: int = Field(default=0, ge=0)
    release_failed: bool = False


def retired_office_tool(name):
    return isinstance(name, str) and name.startswith(("office.", "office_v2."))
