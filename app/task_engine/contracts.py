"""Immutable host contracts. Model text is never an execution receipt or authority."""
from __future__ import annotations

from hashlib import sha256
import json
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA = "orsi.task-engine.v1"
Id = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,95}$")]
Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Items = Annotated[tuple[Id, ...], Field(max_length=4096)]
State = Literal["received", "scoped", "planned", "awaiting_approval", "executing",
                "verifying", "saving", "complete", "needs_input", "blocked", "cancelled", "failed", "uncertain"]
TERMINAL = frozenset({"complete", "needs_input", "blocked", "cancelled", "failed", "uncertain"})
Reason = Literal["none", "missing_evidence", "denied", "unsupported", "operation_failed",
                 "conflict", "conflict_limit", "cancelled", "deadline", "request_limit",
                 "operation_limit", "operation_deadline", "stalled", "uncertain_write", "uncertain_operation", "interrupted",
                 "clock_invalid", "needs_input"]


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def fingerprint(value):
    return sha256(canonical(value).encode("ascii")).hexdigest()


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True)


class Binding(Contract):
    target_id: Id
    identity_digest: Digest
    native_fingerprint: Digest | None
    generation: int = Field(ge=0)


class Requirement(Contract):
    requirement_id: Id
    target_id: Id
    items: Items = Field(min_length=1, repr=False)
    evidence: Literal["observed", "verified"] = "verified"
    save_required: bool = False
    intent_digest: Digest | None = None
    allowed_kinds: tuple[Literal["inspect", "mutate", "verify", "save"], ...] = ("inspect", "verify")

    @model_validator(mode="after")
    def unique(self):
        if (len(set(self.items)) != len(self.items) or not self.allowed_kinds
                or len(set(self.allowed_kinds)) != len(self.allowed_kinds)):
            raise ValueError("Requirement items and allowed operation kinds must be unique.")
        if self.save_required and "save" not in self.allowed_kinds:
            raise ValueError("Saving requires an explicit allowed save operation.")
        if self.evidence == "verified" and "verify" not in self.allowed_kinds:
            raise ValueError("Verified requirements must allow verification.")
        return self


class DomainScope(Contract):
    kind: Literal["capabilities", "website"]
    project_path: Annotated[str, Field(max_length=32767)] | None = None
    files: tuple[Annotated[str, Field(min_length=1, max_length=1024)], ...] = Field(default=(), max_length=32)


class TaskSpec(Contract):
    task_id: Id
    request: str = Field(min_length=1, max_length=1_000_000, repr=False)
    bindings: tuple[Binding, ...] = Field(min_length=1, max_length=32)
    requirements: tuple[Requirement, ...] = Field(min_length=1, max_length=32, repr=False)
    domain_scope: DomainScope | None = Field(default=None, repr=False)

    @model_validator(mode="after")
    def bounded_scope(self):
        targets = {binding.target_id for binding in self.bindings}
        if len(targets) != len(self.bindings):
            raise ValueError("Task bindings must be unique.")
        if len({r.requirement_id for r in self.requirements}) != len(self.requirements):
            raise ValueError("Requirement identities must be unique.")
        if any(r.target_id not in targets for r in self.requirements):
            raise ValueError("Requirements must use bound targets.")
        if targets != {r.target_id for r in self.requirements}:
            raise ValueError("Every target must have an explicit requirement.")
        if sum(len(r.items) for r in self.requirements) > 4096:
            raise ValueError("Task scope exceeds the engine item bound.")
        return self


class Budget(Contract):
    # Required per task; the dashboard's 300s limit is not a global job policy.
    timeout_seconds: float = Field(gt=0, le=86400, allow_inf_nan=False)
    max_model_requests: int = Field(default=6, ge=1, le=128)
    max_operations: int = Field(default=64, ge=1, le=256)
    max_no_progress: int = Field(default=2, ge=1, le=8)
    max_conflict_refreshes: int = Field(default=1, ge=0, le=2)


class OperationPlan(Contract):
    operation_id: Id
    task_id: Id
    target_id: Id
    requirement_ids: tuple[Id, ...] = Field(min_length=1, max_length=32)
    kind: Literal["inspect", "mutate", "verify", "save"]
    items: Items = Field(min_length=1, repr=False)
    intent_digest: Digest
    expected_revision: int = Field(ge=0)
    expected_fingerprint: Digest | None
    binding_digest: Digest
    generation: int = Field(ge=0)

    @model_validator(mode="after")
    def unique(self):
        if len(set(self.items)) != len(self.items) or len(set(self.requirement_ids)) != len(self.requirement_ids):
            raise ValueError("Operation scope must be unique.")
        return self

    @property
    def digest(self):
        return fingerprint(self.model_dump(mode="json"))

    @property
    def canonical_intent(self):
        # Fresh operation/snapshot/revision tokens cannot disguise repeated intent.
        return fingerprint({"target": self.target_id, "kind": self.kind,
                            "requirements": sorted(self.requirement_ids),
                            "items": sorted(self.items), "intent": self.intent_digest})

    @property
    def mutating(self):
        return self.kind in {"mutate", "save"}


class Authorization(Contract):
    """Reference from the trusted approval adapter; not a permission capability."""
    authorization_id: Id
    plan_digest: Digest
    decision: Literal["granted", "denied"]


class Receipt(Contract):
    """A trusted domain adapter's settled result, not model-generated evidence."""
    operation_id: Id
    plan_digest: Digest
    outcome: Literal["succeeded", "unchanged", "unsupported", "conflict", "denied",
                     "failed", "uncertain", "cancelled"]
    revision: int = Field(ge=0)
    native_fingerprint: Digest | None
    covered: Items = Field(default=(), repr=False)
    changed: Items = Field(default=(), repr=False)
    preservation_passed: bool = False

    @model_validator(mode="after")
    def unique(self):
        if len(set(self.covered)) != len(self.covered) or len(set(self.changed)) != len(self.changed):
            raise ValueError("Receipt coverage must be unique.")
        if self.outcome in {"succeeded", "unchanged", "conflict"} and self.native_fingerprint is None:
            raise ValueError("Successful observations and conflicts require an actual native fingerprint.")
        return self


class OperationRecord(Contract):
    plan: OperationPlan
    status: Literal["planned", "dispatched", "settled"] = "planned"
    authorization: Authorization | None = None
    receipt: Receipt | None = None
    deadline_elapsed_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)


class TargetProgress(Contract):
    target_id: Id
    revision: int = Field(default=0, ge=0)
    native_fingerprint: Digest | None
    saved_revision: int | None = Field(default=None, ge=0)
    changed_once: Items = Field(default=(), repr=False)


class Coverage(Contract):
    requirement_id: Id
    revision: int = Field(default=0, ge=0)
    observed: Items = Field(default=(), repr=False)
    verified: Items = Field(default=(), repr=False)


class StagedSource(Contract):
    name: str = Field(min_length=1, max_length=1024)
    text: str = Field(max_length=65536, repr=False)
    continuation: Id
    segments: int = Field(ge=1, le=32)


class Snapshot(Contract):
    engine_schema: Literal["orsi.task-engine.v1"] = SCHEMA
    spec: TaskSpec = Field(repr=False)
    budget: Budget
    version: int = Field(default=0, ge=0)
    state: State = "received"
    reason: Reason = "none"
    elapsed_seconds: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    checkpoint_wall: float = Field(allow_inf_nan=False)
    model_requests: int = Field(default=0, ge=0, le=128)
    semantic_reviews: int = Field(default=0, ge=0, le=1)
    targets: tuple[TargetProgress, ...] = Field(max_length=32, repr=False)
    coverage: tuple[Coverage, ...] = Field(max_length=32, repr=False)
    operations: tuple[OperationRecord, ...] = Field(default=(), max_length=256, repr=False)
    conflict_refreshes: int = Field(default=0, ge=0, le=2)
    last_no_progress_intent: Digest | None = None
    no_progress_count: int = Field(default=0, ge=0)
    staged_sources: tuple[StagedSource, ...] = Field(default=(), max_length=32, repr=False)

    @model_validator(mode="after")
    def consistent_projection(self):
        if (len({s.name for s in self.staged_sources}) != len(self.staged_sources)
                or sum(len(s.text.encode("utf-8")) for s in self.staged_sources) > 512 * 1024):
            raise ValueError("Source staging exceeds its private bounds.")
        targets = {t.target_id: t for t in self.targets}
        requirements = {r.requirement_id: r for r in self.spec.requirements}
        if (set(targets) != {b.target_id for b in self.spec.bindings}
                or len(targets) != len(self.targets)
                or {c.requirement_id for c in self.coverage} != set(requirements)
                or len(self.coverage) != len(requirements)):
            raise ValueError("Task projection does not match its frozen scope.")
        for coverage in self.coverage:
            requirement = requirements[coverage.requirement_id]
            if (coverage.revision != targets[requirement.target_id].revision
                    or not set(coverage.observed).issubset(requirement.items)
                    or not set(coverage.verified).issubset(requirement.items)):
                raise ValueError("Coverage must match the current target revision and scope.")
            if targets[requirement.target_id].native_fingerprint is None and (coverage.observed or coverage.verified):
                raise ValueError("An unobserved target cannot own coverage.")
        if any(t.native_fingerprint is None and (t.revision or t.saved_revision is not None or t.changed_once) for t in self.targets):
            raise ValueError("An unobserved target cannot own mutations or saves.")
        if (len({r.plan.operation_id for r in self.operations}) != len(self.operations)
                or sum(r.status == "dispatched" for r in self.operations) > 1
                or len(self.operations) > self.budget.max_operations
                or self.model_requests > self.budget.max_model_requests):
            raise ValueError("Task operation or request bounds are inconsistent.")
        for record in self.operations:
            if record.plan.task_id != self.spec.task_id:
                raise ValueError("Operations must belong to their task.")
            if record.receipt is not None and (record.receipt.operation_id != record.plan.operation_id
                    or record.receipt.plan_digest != record.plan.digest or record.status != "settled"):
                raise ValueError("Settled receipts must match the exact plan.")
            if (record.status == "settled") != (record.receipt is not None):
                raise ValueError("Settled operations must retain their receipt.")
            if record.authorization is not None and record.authorization.plan_digest != record.plan.digest:
                raise ValueError("Authorization references must match the exact plan.")
            if record.status == "dispatched" and record.plan.mutating and (
                    record.authorization is None or record.authorization.decision != "granted"):
                raise ValueError("Mutating dispatch records require exact approval references.")
            if record.status == "dispatched" and (record.deadline_elapsed_seconds is None
                    or record.deadline_elapsed_seconds > self.budget.timeout_seconds):
                raise ValueError("Dispatch deadlines must fit the remaining task budget.")
        if any(t.saved_revision is not None and t.saved_revision > t.revision for t in self.targets):
            raise ValueError("Saved evidence cannot refer to a future target revision.")
        return self


class Completion(Contract):
    ready: bool
    missing: tuple[tuple[Id, int], ...] = ()
    unsaved_targets: tuple[Id, ...] = ()
    in_flight: bool = False
    pending_operations: int = Field(default=0, ge=0, le=256)


class Dispatch(Contract):
    """Bookkeeping only: the existing executor must still consume real authority."""
    operation_id: Id
    plan_digest: Digest
    timeout_seconds: float = Field(gt=0, allow_inf_nan=False)


class ProgressView(Contract):
    state: State
    reason: Reason
    completed_items: int
    total_items: int
    elapsed_seconds: float
    model_requests: int
    operations: int
