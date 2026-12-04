"""Bounded task transitions. This module cannot call a model, tool or Office.

The host adapter proposes plans and supplies approved/settled references. A
Dispatch is only a durable dispatch-intent acknowledgement, never authority to
bypass the existing journaled executor or native concurrency checks.
"""
from __future__ import annotations

from math import isfinite
from functools import wraps
from threading import RLock
from time import monotonic, time

from app.task_engine.completion import evaluate, progress
from app.task_engine.contracts import (
    Authorization, Budget, Coverage, Dispatch, OperationPlan, OperationRecord,
    Receipt, Snapshot, TargetProgress, TaskSpec, TERMINAL,
)


class TransitionError(ValueError):
    """The request does not match the current task state or frozen scope."""


def _serialized(method):
    @wraps(method)
    def guarded(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return guarded


class TaskController:
    def __init__(self, ledger, task_id, *, clock=monotonic, wall=time):
        self._lock = RLock()
        self.ledger, self.task_id = ledger, task_id
        self._clock, self._wall = clock, wall
        self._anchor = self._observed_clock = clock()
        self._closed = False
        ledger.claim(task_id)

    @classmethod
    def create(cls, ledger, spec: TaskSpec, budget: Budget, *, clock=monotonic, wall=time, elapsed_seconds=0.0,
               model_requests=0):
        if type(model_requests) is not int or not 0 <= model_requests <= budget.max_model_requests:
            raise TransitionError("Initial model usage exceeds the task's request budget.")
        now = wall()
        snapshot = Snapshot(spec=spec, budget=budget, checkpoint_wall=now, elapsed_seconds=elapsed_seconds,
                            model_requests=model_requests,
                            targets=tuple(TargetProgress(target_id=b.target_id, native_fingerprint=b.native_fingerprint)
                                          for b in spec.bindings),
                            coverage=tuple(Coverage(requirement_id=r.requirement_id) for r in spec.requirements))
        ledger.write(snapshot, expected_version=None, kind="created")
        return cls(ledger, spec.task_id, clock=clock, wall=wall)

    @classmethod
    def open(cls, ledger, task_id, *, clock=monotonic, wall=time):
        ledger.get(task_id)
        controller = cls(ledger, task_id, clock=clock, wall=wall)
        try:
            snapshot = ledger.get(task_id)
            if snapshot.state not in TERMINAL:
                gap = wall() - snapshot.checkpoint_wall
                if not isfinite(gap) or gap < 0:
                    snapshot = controller._stop(snapshot, "failed", "clock_invalid")
                elif snapshot.state != "awaiting_approval":
                    snapshot = snapshot.model_copy(update={"elapsed_seconds": snapshot.elapsed_seconds + gap})
                if any(r.status == "dispatched" for r in snapshot.operations):
                    snapshot = controller._stop(snapshot, "failed", "interrupted")
                elif snapshot.elapsed_seconds >= snapshot.budget.timeout_seconds:
                    snapshot = controller._stop(snapshot, "failed", "deadline")
                snapshot = snapshot.model_copy(update={"checkpoint_wall": wall()})
                controller._save(snapshot, "recovered")
            return controller
        except Exception:
            controller.close()
            raise

    @_serialized
    def close(self):
        if not self._closed:
            self.ledger.release(self.task_id)
            self._closed = True

    @property
    @_serialized
    def snapshot(self):
        if self._closed:
            raise TransitionError("The task handle is closed.")
        return self.ledger.get(self.task_id)

    def _current(self):
        snapshot = self.snapshot
        if snapshot.state in TERMINAL:
            return snapshot
        now, wall_now = self._clock(), self._wall()
        delta = now - self._anchor
        self._observed_clock = now
        if not isfinite(delta) or not isfinite(wall_now) or delta < 0 or wall_now < snapshot.checkpoint_wall:
            return self._stop(snapshot, "failed", "clock_invalid")
        elapsed = snapshot.elapsed_seconds + (0.0 if snapshot.state == "awaiting_approval" else delta)
        snapshot = snapshot.model_copy(update={"elapsed_seconds": elapsed, "checkpoint_wall": wall_now})
        if elapsed >= snapshot.budget.timeout_seconds:
            return self._stop(snapshot, "failed", "deadline")
        if any(r.status == "dispatched" and r.deadline_elapsed_seconds is not None
               and elapsed >= r.deadline_elapsed_seconds for r in snapshot.operations):
            return self._stop(snapshot, "failed", "operation_deadline")
        return snapshot

    def _save(self, snapshot, kind):
        updated = snapshot.model_copy(update={"version": snapshot.version + 1})
        self.ledger.write(updated, expected_version=snapshot.version, kind=kind)
        self._anchor = self._observed_clock
        return updated

    @staticmethod
    def _stop(snapshot, state, reason):
        if any(r.status == "dispatched" and r.plan.mutating for r in snapshot.operations):
            state = "uncertain"
        return snapshot.model_copy(update={"state": state, "reason": reason})

    def _active(self, snapshot):
        if snapshot.state in TERMINAL:
            if self.snapshot.state not in TERMINAL:
                self._save(snapshot, "stopped")
            return False
        return True

    @staticmethod
    def _record(snapshot, operation_id):
        return next((r for r in snapshot.operations if r.plan.operation_id == operation_id), None)

    @staticmethod
    def _replace_record(snapshot, record):
        return snapshot.model_copy(update={"operations": tuple(
            record if r.plan.operation_id == record.plan.operation_id else r for r in snapshot.operations)})

    @_serialized
    def scope(self):
        snapshot = self._current()
        if not self._active(snapshot):
            return snapshot
        if snapshot.state != "received":
            raise TransitionError("The task scope is already frozen.")
        return self._save(snapshot.model_copy(update={"state": "scoped"}), "scoped")

    @_serialized
    def checkpoint(self):
        snapshot = self._current()
        if snapshot.state in TERMINAL:
            self._active(snapshot)
            return progress(self.snapshot)
        return progress(self._save(snapshot, "checkpoint"))

    @_serialized
    def request_model(self, *, review_requirements=()):
        snapshot = self._current()
        if not self._active(snapshot):
            return None
        if snapshot.state in {"received", "awaiting_approval"} or any(r.status == "dispatched" for r in snapshot.operations):
            raise TransitionError("A model request is unavailable in this task stage.")
        if review_requirements:
            assessment = evaluate(snapshot)
            missing_ids = {identity for identity, _ in assessment.missing}
            missing_ids.update(r.requirement_id for r in snapshot.spec.requirements
                               if r.target_id in assessment.unsaved_targets)
            if not set(review_requirements).issubset(missing_ids):
                raise TransitionError("Review must name an actually unmet requirement.")
            if snapshot.semantic_reviews:
                self._save(self._stop(snapshot, "failed", "stalled"), "stopped")
                return None
        if snapshot.model_requests >= snapshot.budget.max_model_requests:
            self._save(self._stop(snapshot, "failed", "request_limit"), "stopped")
            return None
        snapshot = snapshot.model_copy(update={"model_requests": snapshot.model_requests + 1,
                                               "semantic_reviews": snapshot.semantic_reviews + bool(review_requirements)})
        self._save(snapshot, "semantic_review" if review_requirements else "model_request")
        return snapshot.budget.timeout_seconds - snapshot.elapsed_seconds

    @_serialized
    def propose(self, plan: OperationPlan):
        snapshot = self._current()
        if not self._active(snapshot):
            return None
        existing = self._record(snapshot, plan.operation_id)
        if existing is not None:
            if existing.plan != plan:
                raise TransitionError("An operation identity cannot be reused for a changed plan.")
            return existing
        if snapshot.state == "received" or any(r.status != "settled" for r in snapshot.operations):
            raise TransitionError("Scope or the preceding operation remains unsettled.")
        if len(snapshot.operations) >= snapshot.budget.max_operations:
            self._save(self._stop(snapshot, "failed", "operation_limit"), "stopped")
            return None
        target = next((t for t in snapshot.targets if t.target_id == plan.target_id), None)
        binding = next((b for b in snapshot.spec.bindings if b.target_id == plan.target_id), None)
        requirements = {r.requirement_id: r for r in snapshot.spec.requirements}
        if (plan.task_id != self.task_id or target is None or binding is None
                or any(identity not in requirements or requirements[identity].target_id != plan.target_id
                       or plan.kind not in requirements[identity].allowed_kinds
                       for identity in plan.requirement_ids)
                or not set(plan.items).issubset({item for identity in plan.requirement_ids for item in requirements[identity].items})
                or plan.expected_revision != target.revision or plan.expected_fingerprint != target.native_fingerprint
                or plan.binding_digest != binding.identity_digest or plan.generation != binding.generation):
            raise TransitionError("The plan does not match frozen scope, identity or current revision.")
        if target.native_fingerprint is None and plan.kind != "inspect":
            raise TransitionError("Observe the exact native scope before preparing other operations.")
        if plan.kind != "inspect" and any(requirements[i].intent_digest is not None
                and requirements[i].intent_digest != plan.intent_digest for i in plan.requirement_ids):
            raise TransitionError("The plan does not match the frozen requirement intent.")
        if plan.kind == "mutate" and any(r.plan.canonical_intent == plan.canonical_intent and r.receipt is not None
                                         and r.receipt.outcome == "succeeded" for r in snapshot.operations):
            raise TransitionError("A settled mutation intent cannot be replayed.")
        record = OperationRecord(plan=plan)
        self._save(snapshot.model_copy(update={"state": "awaiting_approval" if plan.mutating else "planned",
                                               "operations": (*snapshot.operations, record)}), "planned")
        return record

    @_serialized
    def authorize(self, operation_id, authorization: Authorization):
        snapshot = self._current()
        if not self._active(snapshot):
            return None
        record = self._record(snapshot, operation_id)
        if (record is None or not record.plan.mutating or record.status != "planned"
                or authorization.plan_digest != record.plan.digest):
            raise TransitionError("Approval reference does not match a pending exact plan.")
        if record.authorization is not None:
            if record.authorization != authorization:
                raise TransitionError("An approval reference cannot be replaced.")
            return record
        if any(r.authorization is not None and r.authorization.authorization_id == authorization.authorization_id
               for r in snapshot.operations):
            raise TransitionError("An approval reference cannot authorize another operation.")
        record = record.model_copy(update={"authorization": authorization})
        snapshot = self._replace_record(snapshot, record)
        snapshot = (self._stop(snapshot, "blocked", "denied") if authorization.decision == "denied"
                    else snapshot.model_copy(update={"state": "planned"}))
        self._save(snapshot, "authorized")
        return record

    @_serialized
    def begin(self, operation_id, *, timeout_seconds):
        if not isinstance(timeout_seconds, (int, float)) or isinstance(timeout_seconds, bool) or not isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise TransitionError("A finite positive operation timeout is required.")
        snapshot = self._current()
        if not self._active(snapshot):
            return None
        record = self._record(snapshot, operation_id)
        if record is None:
            raise TransitionError("Prepare the exact operation before dispatch.")
        if record.status != "planned":
            # In-flight or settled duplicates never get another dispatch acknowledgement.
            return None
        if record.plan.mutating and (record.authorization is None or record.authorization.decision != "granted"):
            raise TransitionError("Exact approval reference is required before dispatch.")
        if any(r.status == "dispatched" for r in snapshot.operations):
            raise TransitionError("Another operation is already in flight.")
        timeout = min(float(timeout_seconds), snapshot.budget.timeout_seconds - snapshot.elapsed_seconds)
        record = record.model_copy(update={"status": "dispatched",
                                          "deadline_elapsed_seconds": snapshot.elapsed_seconds + timeout})
        snapshot = self._replace_record(snapshot, record).model_copy(update={
            "state": {"verify": "verifying", "save": "saving"}.get(record.plan.kind, "executing")})
        self._save(snapshot, "dispatched")
        return Dispatch(operation_id=operation_id, plan_digest=record.plan.digest,
                        timeout_seconds=timeout)

    @_serialized
    def settle(self, receipt: Receipt):
        snapshot = self._current()
        record = self._record(snapshot, receipt.operation_id)
        if record is None or receipt.plan_digest != record.plan.digest:
            raise TransitionError("Receipt does not match a prepared exact operation.")
        if record.receipt is not None:
            if record.receipt != receipt:
                raise TransitionError("A settled receipt cannot be replaced.")
            self._active(snapshot)
            return self.snapshot
        if record.status != "dispatched":
            raise TransitionError("A receipt cannot precede dispatch acknowledgement.")
        plan = record.plan
        if not (set(receipt.covered) | set(receipt.changed)).issubset(plan.items):
            raise TransitionError("Receipt exceeds approved scope.")
        target = next(t for t in snapshot.targets if t.target_id == plan.target_id)
        success = receipt.outcome in {"succeeded", "unchanged"}
        changed = success and plan.kind == "mutate" and receipt.outcome == "succeeded"
        conflict = receipt.outcome == "conflict"
        initial_observation = plan.kind == "inspect" and target.native_fingerprint is None and receipt.outcome == "succeeded"
        if (changed and (not receipt.changed or receipt.native_fingerprint == target.native_fingerprint)
                or not changed and success and receipt.changed
                or success and receipt.revision != target.revision + int(changed)
                or success and not changed and not initial_observation and receipt.native_fingerprint != target.native_fingerprint
                or initial_observation and not receipt.covered
                or conflict and (receipt.changed or receipt.revision != target.revision + 1)
                or plan.kind == "verify" and success and not receipt.preservation_passed):
            raise TransitionError("Receipt revision, preservation or change claims are inconsistent.")
        if receipt.outcome not in {"succeeded", "unchanged", "uncertain"} and receipt.changed:
            raise TransitionError("Partial mutation needs explicit settled or uncertain evidence.")
        terminal_before = snapshot.state in TERMINAL
        novel = False
        coverages = list(snapshot.coverage)
        if initial_observation:
            target = target.model_copy(update={"native_fingerprint": receipt.native_fingerprint})
        if changed or conflict:
            novel = changed and bool(set(receipt.changed) - set(target.changed_once))
            target = target.model_copy(update={"revision": receipt.revision, "native_fingerprint": receipt.native_fingerprint,
                                               "saved_revision": None,
                                               "changed_once": tuple(sorted(set(target.changed_once) | set(receipt.changed)))})
            ids = {r.requirement_id for r in snapshot.spec.requirements if r.target_id == plan.target_id}
            coverages = [Coverage(requirement_id=c.requirement_id, revision=target.revision)
                         if c.requirement_id in ids else c for c in coverages]
        if success and plan.kind in {"inspect", "verify"}:
            requirements = {r.requirement_id: r for r in snapshot.spec.requirements}
            for index, coverage in enumerate(coverages):
                if coverage.requirement_id not in plan.requirement_ids:
                    continue
                items = set(receipt.covered) & set(requirements[coverage.requirement_id].items)
                old = set(coverage.verified if plan.kind == "verify" else coverage.observed)
                novel |= bool(items - old)
                coverages[index] = coverage.model_copy(update={
                    "observed": tuple(sorted(set(coverage.observed) | items)),
                    "verified": tuple(sorted(set(coverage.verified) | items)) if plan.kind == "verify" else coverage.verified})
        if success and plan.kind == "save":
            assessment = evaluate(snapshot)
            ids = {r.requirement_id for r in snapshot.spec.requirements if r.target_id == plan.target_id}
            verified = not any(identity in ids for identity, _ in assessment.missing)
            novel = verified and target.saved_revision != target.revision
            target = target.model_copy(update={"saved_revision": target.revision})
        record = record.model_copy(update={"status": "settled", "receipt": receipt})
        snapshot = self._replace_record(snapshot, record).model_copy(update={
            "targets": tuple(target if t.target_id == target.target_id else t for t in snapshot.targets),
            "coverage": tuple(coverages)})
        if not terminal_before:
            if conflict:
                count = snapshot.conflict_refreshes + 1
                if count > snapshot.budget.max_conflict_refreshes:
                    snapshot = self._stop(snapshot, "blocked", "conflict_limit")
                else:
                    snapshot = snapshot.model_copy(update={"conflict_refreshes": count, "state": "scoped"})
            elif not success:
                state, reason = {"uncertain": ("uncertain", "uncertain_write"), "cancelled": ("cancelled", "cancelled"),
                                 "denied": ("blocked", "denied"), "unsupported": ("blocked", "unsupported"),
                                 "failed": ("failed", "operation_failed")}[receipt.outcome]
                if receipt.outcome == "uncertain" and not plan.mutating:
                    reason = "uncertain_operation"
                if receipt.outcome == "cancelled" and plan.mutating:
                    state = "uncertain"
                snapshot = self._stop(snapshot, state, reason)
            if snapshot.state not in TERMINAL:
                count = (snapshot.no_progress_count + 1 if snapshot.last_no_progress_intent == plan.canonical_intent else 1)
                snapshot = snapshot.model_copy(update={"last_no_progress_intent": None if novel else plan.canonical_intent,
                                                       "no_progress_count": 0 if novel else count})
                if not novel and count >= snapshot.budget.max_no_progress:
                    snapshot = self._stop(snapshot, "failed", "stalled")
        return self._save(snapshot, "settled")

    @_serialized
    def finish(self):
        snapshot = self._current()
        if not self._active(snapshot):
            return evaluate(self.snapshot)
        result = evaluate(snapshot)
        if result.ready:
            self._save(snapshot.model_copy(update={"state": "complete", "reason": "none"}), "complete")
        else:
            self._save(snapshot, "checkpoint")
        return result

    @_serialized
    def cancel(self):
        snapshot = self._current()
        if self._active(snapshot):
            return self._save(self._stop(snapshot, "cancelled", "cancelled"), "stopped")
        return self.snapshot

    @_serialized
    def stop(self, *, reason="needs_input"):
        if reason not in {"needs_input", "unsupported", "operation_failed"}:
            raise TransitionError("Use an explicit supported stop reason.")
        snapshot = self._current()
        if self._active(snapshot):
            state = {"needs_input": "needs_input", "unsupported": "blocked", "operation_failed": "failed"}[reason]
            return self._save(self._stop(snapshot, state, reason), "stopped")
        return self.snapshot

    @_serialized
    def stage_source(self, source):
        snapshot = self._current()
        if not self._active(snapshot) or any(r.status != "settled" for r in snapshot.operations):
            raise TransitionError("Source staging requires an active settled task.")
        from app.task_engine.contracts import StagedSource
        if not isinstance(source, StagedSource) or snapshot.spec.domain_scope is None or source.name not in snapshot.spec.domain_scope.files:
            raise TransitionError("Source staging exceeds the frozen file scope.")
        sources = tuple(s for s in snapshot.staged_sources if s.name != source.name) + (source,)
        if sum(len(s.text.encode("utf-8")) for s in sources) > 512 * 1024:
            raise TransitionError("Private source staging exceeds its acquisition bound.")
        return self._save(snapshot.model_copy(update={"staged_sources":sources}), "source_segment")

    @_serialized
    def clear_source(self, name):
        snapshot = self._current()
        if not any(s.name == name for s in snapshot.staged_sources):
            return snapshot
        return self._save(snapshot.model_copy(update={"staged_sources":tuple(s for s in snapshot.staged_sources if s.name != name)}), "source_committed")
