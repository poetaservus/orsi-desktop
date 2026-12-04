"""Essential rebuilt-engine traces. No model, native Office or subprocess calls."""
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from pydantic import ValidationError

from app.task_engine import Authorization, Binding, Budget, OperationPlan, Receipt, Requirement, SQLiteLedger, TaskController, TaskSpec
from app.task_engine.completion import evaluate
from app.task_engine.contracts import fingerprint
from app.task_engine.controller import TransitionError
from app.task_engine.ledger import LedgerConflict, LedgerUnavailable


@dataclass
class Clock:
    mono: float = 0.0
    utc: float = 1000.0

    def advance(self, seconds):
        self.mono += seconds
        self.utc += seconds


def spec(*, task_id="task-1", items=("card", "monthly", "chart"), save=True):
    return TaskSpec(task_id=task_id,
                    request="please round the numbers to one decimal on the KPI dashboard sheet in dataset.xlsx",
                    bindings=(Binding(target_id="dashboard", identity_digest="a" * 64,
                                      native_fingerprint="b" * 64, generation=1),),
                    requirements=(Requirement(requirement_id="precision", target_id="dashboard", items=items,
                                              save_required=save, allowed_kinds=("inspect", "mutate", "verify", "save")),))


@pytest.fixture
def engine():
    ledger, clock = SQLiteLedger.memory(), Clock()
    controller = TaskController.create(ledger, spec(), Budget(timeout_seconds=300.0),
                                       clock=lambda: clock.mono, wall=lambda: clock.utc)
    controller.scope()
    yield controller, clock
    controller.close()
    ledger.close()


def plan(controller, kind, *, operation_id=None, items=None, **updates):
    snapshot = controller.snapshot
    target, binding = snapshot.targets[0], snapshot.spec.bindings[0]
    value = dict(operation_id=operation_id or f"op-{len(snapshot.operations) + 1}",
                 task_id=snapshot.spec.task_id, target_id=target.target_id, requirement_ids=("precision",), kind=kind,
                 items=items or snapshot.spec.requirements[0].items, intent_digest=fingerprint({"kind": kind}),
                 expected_revision=target.revision, expected_fingerprint=target.native_fingerprint,
                 binding_digest=binding.identity_digest, generation=binding.generation)
    value.update(updates)
    return OperationPlan(**value)


def prepare(controller, operation):
    controller.propose(operation)
    if operation.mutating:
        controller.authorize(operation.operation_id, Authorization(authorization_id="auth-" + operation.operation_id,
                             plan_digest=operation.digest, decision="granted"))
    assert controller.begin(operation.operation_id, timeout_seconds=30.0) is not None


def settle(controller, operation, *, outcome="succeeded", covered=(), changed=(), native=None, revision=None, preserved=True):
    target = controller.snapshot.targets[0]
    receipt = Receipt(operation_id=operation.operation_id, plan_digest=operation.digest, outcome=outcome,
                      revision=target.revision + bool(changed) if revision is None else revision,
                      native_fingerprint=native or ("c" * 64 if changed else target.native_fingerprint),
                      covered=covered, changed=changed, preservation_passed=preserved)
    controller.settle(receipt)
    return receipt


def run(controller, kind, **options):
    operation = plan(controller, kind, items=options.pop("items", None))
    prepare(controller, operation)
    return settle(controller, operation, **options)


def test_whole_task_requires_monthly_chart_verification_and_current_save(engine):
    controller, _ = engine
    assert controller.request_model() == 300
    run(controller, "mutate", changed=("card",))
    run(controller, "verify", covered=("card",))
    run(controller, "save")
    result = controller.finish()
    assert not result.ready and result.missing == (("precision", 2),)
    assert result.unsaved_targets == ()  # A saved partial result is still partial.
    run(controller, "mutate", items=("monthly", "chart"), changed=("monthly", "chart"), native="d" * 64)
    assert controller.finish().missing == (("precision", 3),)  # Earlier verification became stale.
    run(controller, "verify", covered=("card", "monthly", "chart"))
    assert not controller.finish().ready
    assert controller.finish().unsaved_targets == ("dashboard",)
    run(controller, "save")
    assert controller.finish().ready and controller.snapshot.state == "complete"
    assert controller.snapshot.model_requests == 1  # Mechanical work made no provider requests.


def test_read_only_task_rejects_mutation_and_finishes_without_save():
    ledger = SQLiteLedger.memory()
    original = spec(save=False)
    requirement = Requirement(requirement_id="precision", target_id="dashboard", items=("card",),
                              evidence="observed", allowed_kinds=("inspect",))
    original = original.model_copy(update={"requirements": (requirement,)})
    controller = TaskController.create(ledger, original, Budget(timeout_seconds=20.0))
    try:
        controller.scope()
        with pytest.raises(TransitionError):
            controller.propose(plan(controller, "mutate"))
        run(controller, "inspect", covered=("card",))
        assert controller.finish().ready
    finally:
        controller.close()
        ledger.close()


def test_observation_and_applied_receipts_do_not_prove_verification(engine):
    controller, _ = engine
    run(controller, "inspect", covered=("card", "monthly", "chart"))
    run(controller, "mutate", changed=("card", "monthly", "chart"))
    assert controller.finish().missing == (("precision", 3),)


@pytest.mark.parametrize("updates", [
    {"target_id": "other"}, {"task_id": "other"}, {"requirement_ids": ("other",)},
    {"items": ("unrequested",)}, {"generation": 2}, {"binding_digest": "c" * 64},
    {"expected_revision": 1}, {"expected_fingerprint": "c" * 64},
])
def test_out_of_scope_or_stale_plans_cannot_dispatch(engine, updates):
    controller, _ = engine
    with pytest.raises(TransitionError):
        controller.propose(plan(controller, "mutate", **updates))
    assert not controller.snapshot.operations


def test_exact_approval_binding_denial_and_single_dispatch(engine):
    controller, _ = engine
    operation = plan(controller, "mutate")
    controller.propose(operation)
    with pytest.raises(TransitionError):
        controller.begin(operation.operation_id, timeout_seconds=10.0)
    with pytest.raises(TransitionError):
        controller.authorize(operation.operation_id, Authorization(authorization_id="auth", plan_digest="0" * 64, decision="granted"))
    controller.authorize(operation.operation_id, Authorization(authorization_id="auth", plan_digest=operation.digest, decision="denied"))
    assert controller.snapshot.state == "blocked" and controller.begin(operation.operation_id, timeout_seconds=10.0) is None


def test_duplicate_plan_dispatch_and_receipt_never_replay(engine):
    controller, _ = engine
    operation = plan(controller, "mutate")
    prepare(controller, operation)
    assert controller.begin(operation.operation_id, timeout_seconds=10.0) is None
    receipt = settle(controller, operation, changed=("card",))
    before = controller.snapshot
    controller.propose(operation)
    controller.settle(receipt)
    assert controller.snapshot == before
    with pytest.raises(TransitionError):
        controller.settle(receipt.model_copy(update={"covered": ("monthly",)}))
    with pytest.raises(TransitionError):
        controller.propose(plan(controller, "mutate"))  # New ID/revision cannot replay settled intent.


def test_competing_dispatch_attempts_receive_only_one_acknowledgement(engine):
    controller, _ = engine
    operation = plan(controller, "mutate")
    controller.propose(operation)
    controller.authorize(operation.operation_id, Authorization(authorization_id="auth",
                         plan_digest=operation.digest, decision="granted"))
    barrier = Barrier(2)

    def begin(_):
        barrier.wait(timeout=2)
        return controller.begin(operation.operation_id, timeout_seconds=10.0)

    with ThreadPoolExecutor(max_workers=2) as pool:
        acknowledgements = list(pool.map(begin, range(2)))
    assert sum(value is not None for value in acknowledgements) == 1
    assert controller.snapshot.operations[0].status == "dispatched"


def test_approval_reference_cannot_be_reused_for_another_plan(engine):
    controller, _ = engine
    first = plan(controller, "save")
    prepare(controller, first)
    settle(controller, first)
    second = plan(controller, "mutate")
    controller.propose(second)
    with pytest.raises(TransitionError):
        controller.authorize(second.operation_id, Authorization(authorization_id="auth-" + first.operation_id,
                             plan_digest=second.digest, decision="granted"))


def test_pending_approval_is_not_reported_as_native_execution(engine):
    controller, _ = engine
    operation = plan(controller, "save")
    controller.propose(operation)
    status = evaluate(controller.snapshot)
    assert status.pending_operations == 1 and not status.in_flight and not status.ready


def test_storage_rejects_complete_marker_without_current_evidence(engine):
    controller, _ = engine
    snapshot = controller.snapshot
    with pytest.raises(LedgerConflict):
        controller.ledger.write(snapshot.model_copy(update={"state": "complete", "version": snapshot.version + 1}),
                                expected_version=snapshot.version, kind="complete")
    assert controller.snapshot == snapshot


@pytest.mark.parametrize("kind", ["inspect", "save"])
def test_fresh_ids_and_repeated_noops_do_not_renew_progress(engine, kind):
    controller, _ = engine
    if kind == "inspect":
        run(controller, kind, covered=("card",))
    run(controller, kind, covered=("card",) if kind == "inspect" else ())
    assert controller.snapshot.state not in {"failed", "complete"}
    run(controller, kind, covered=("card",) if kind == "inspect" else ())
    assert controller.snapshot.state == "failed" and controller.snapshot.reason == "stalled"


def test_semantic_review_must_name_real_missing_work_and_cannot_ping_pong(engine):
    controller, _ = engine
    with pytest.raises(TransitionError):
        controller.request_model(review_requirements=("invented",))
    assert controller.request_model(review_requirements=("precision",)) == 300
    assert controller.request_model(review_requirements=("precision",)) is None
    assert controller.snapshot.reason == "stalled" and controller.snapshot.model_requests == 1


def test_request_cap_survives_handle_reopen(engine):
    controller, clock = engine
    for _ in range(6):
        assert controller.request_model() is not None
    controller.close()
    reopened = TaskController.open(controller.ledger, "task-1", clock=lambda: clock.mono, wall=lambda: clock.utc)
    try:
        assert reopened.request_model() is None
        assert reopened.snapshot.reason == "request_limit"
    finally:
        reopened.close()


def test_stage_timeout_is_capped_by_remaining_task_budget(engine):
    controller, clock = engine
    clock.advance(290)
    operation = plan(controller, "inspect")
    controller.propose(operation)
    dispatch = controller.begin(operation.operation_id, timeout_seconds=240.0)
    assert dispatch.timeout_seconds == 10.0
    clock.advance(11)
    assert controller.checkpoint().reason == "deadline"
    assert controller.request_model() is None


def test_approval_wait_is_excluded_without_resetting_used_budget(engine):
    controller, clock = engine
    clock.advance(120)
    operation = plan(controller, "save")
    controller.propose(operation)
    clock.advance(1000)
    controller.authorize(operation.operation_id, Authorization(authorization_id="approval", plan_digest=operation.digest, decision="granted"))
    assert controller.begin(operation.operation_id, timeout_seconds=240.0).timeout_seconds == 180.0
    assert controller.snapshot.elapsed_seconds == 120


def test_reopen_counts_offline_time(engine):
    controller, clock = engine
    controller.close()
    clock.advance(301)
    reopened = TaskController.open(controller.ledger, "task-1", clock=lambda: clock.mono, wall=lambda: clock.utc)
    assert reopened.snapshot.reason == "deadline"
    reopened.close()


@pytest.mark.parametrize("in_flight", [False, True])
def test_operation_deadline_does_not_wait_for_whole_task_budget(engine, in_flight):
    controller, clock = engine
    operation = plan(controller, "mutate" if in_flight else "inspect")
    prepare(controller, operation)
    clock.advance(31)
    result = controller.checkpoint()
    assert result.reason == "operation_deadline"
    assert result.state == ("uncertain" if in_flight else "failed")
    assert controller.begin(operation.operation_id, timeout_seconds=10.0) is None


@pytest.mark.parametrize("reopen", [False, True])
def test_backward_clocks_cannot_renew_budget(engine, reopen):
    controller, clock = engine
    clock.utc -= 1
    if reopen:
        controller.close()
        reopened = TaskController.open(controller.ledger, "task-1", clock=lambda: clock.mono, wall=lambda: clock.utc)
        assert reopened.snapshot.reason == "clock_invalid"
        reopened.close()
    else:
        assert controller.checkpoint().reason == "clock_invalid"


def test_operation_count_budget_is_not_reset_by_success():
    ledger, clock = SQLiteLedger.memory(), Clock()
    controller = TaskController.create(ledger, spec(), Budget(timeout_seconds=300.0, max_operations=1),
                                       clock=lambda: clock.mono, wall=lambda: clock.utc)
    try:
        controller.scope()
        run(controller, "inspect", covered=("card",))
        assert controller.propose(plan(controller, "verify")) is None
        assert controller.snapshot.reason == "operation_limit"
    finally:
        controller.close()
        ledger.close()


@pytest.mark.parametrize("mutating", [True, False])
def test_restart_after_dispatch_never_silently_replays(engine, mutating):
    controller, clock = engine
    operation = plan(controller, "mutate" if mutating else "inspect")
    prepare(controller, operation)
    controller.close()
    reopened = TaskController.open(controller.ledger, "task-1", clock=lambda: clock.mono, wall=lambda: clock.utc)
    try:
        assert reopened.snapshot.state == ("uncertain" if mutating else "failed")
        assert reopened.snapshot.reason == "interrupted"
        assert reopened.begin(operation.operation_id, timeout_seconds=1.0) is None
        assert len(reopened.snapshot.operations) == 1
    finally:
        reopened.close()


@pytest.mark.parametrize("kind,expected", [("mutate", "uncertain"), ("save", "uncertain"), ("inspect", "cancelled")])
def test_cancellation_and_late_receipt_retain_actual_results_without_resuming(engine, kind, expected):
    controller, _ = engine
    operation = plan(controller, kind)
    prepare(controller, operation)
    controller.cancel()
    assert controller.snapshot.state == expected
    settle(controller, operation, changed=("card",) if kind == "mutate" else ())
    assert controller.snapshot.state == expected
    assert controller.snapshot.operations[0].receipt is not None
    assert not controller.finish().ready


def test_one_genuine_conflict_refresh_then_stop(engine):
    controller, _ = engine
    for native in ("c" * 64, "d" * 64):
        operation = plan(controller, "mutate")
        prepare(controller, operation)
        settle(controller, operation, outcome="conflict", revision=controller.snapshot.targets[0].revision + 1, native=native)
    assert controller.snapshot.state == "blocked" and controller.snapshot.reason == "conflict_limit"


@pytest.mark.parametrize("kind,options", [
    ("verify", {"preserved": False}),
    ("inspect", {"covered": ("unrequested",)}),
    ("inspect", {"native": "f" * 64}),
    ("mutate", {"changed": ("card",), "revision": 0}),
    ("mutate", {"changed": ("card",), "native": "b" * 64}),
])
def test_inconsistent_receipts_cannot_establish_completion(engine, kind, options):
    controller, _ = engine
    operation = plan(controller, kind)
    prepare(controller, operation)
    with pytest.raises(TransitionError):
        settle(controller, operation, **options)
    assert controller.snapshot.operations[0].status == "dispatched"
    assert not controller.finish().ready


@pytest.mark.parametrize("kind", ["mutate", "inspect"])
def test_uncertain_outcome_blocks_all_further_dispatch(engine, kind):
    controller, _ = engine
    operation = plan(controller, kind)
    prepare(controller, operation)
    settle(controller, operation, outcome="uncertain")
    assert controller.snapshot.state == "uncertain"
    assert controller.snapshot.reason == ("uncertain_write" if kind == "mutate" else "uncertain_operation")
    assert controller.propose(plan(controller, "inspect")) is None
    assert not evaluate(controller.snapshot).ready


@pytest.mark.parametrize("state_reason", [("needs_input", "needs_input"), ("unsupported", "blocked"), ("operation_failed", "failed")])
def test_explicit_terminal_outcomes_are_not_complete(engine, state_reason):
    controller, _ = engine
    reason, state = state_reason
    assert controller.stop(reason=reason).state == state
    assert not controller.finish().ready


def test_contracts_are_strict_bounded_and_private_reprs_hide_request():
    with pytest.raises(ValidationError):
        Budget(timeout_seconds=300.0, max_model_requests="6")
    with pytest.raises(ValidationError):
        Requirement(requirement_id="req", target_id="target", items=("same", "same"))
    with pytest.raises(ValidationError):
        Budget(timeout_seconds=float("inf"))
    with pytest.raises(ValidationError):
        Requirement(requirement_id="req", target_id="target", items=("one",), save_required=True)
    assert "dataset.xlsx" not in repr(spec())


def test_ledger_scope_budget_cas_owner_and_transaction_rollback(engine):
    controller, clock = engine
    with pytest.raises(LedgerConflict):
        TaskController.open(controller.ledger, "task-1", clock=lambda: clock.mono, wall=lambda: clock.utc)
    old = controller.snapshot
    with pytest.raises(LedgerConflict):
        controller.ledger.write(old.model_copy(update={"version": old.version + 1,
            "budget": Budget(timeout_seconds=600.0)}), expected_version=old.version, kind="checkpoint")
    assert controller.snapshot == old
    controller.request_model()
    with pytest.raises(LedgerConflict):
        controller.ledger.write(old.model_copy(update={"version": old.version + 1}), expected_version=old.version, kind="checkpoint")
    assert "dataset.xlsx" not in repr(controller.snapshot)


def test_durable_ack_failure_poison_closes_ledger_before_dispatch(engine):
    controller, _ = engine
    operation = plan(controller, "inspect")
    controller.propose(operation)

    def fail(_):
        raise OSError("synthetic private failure data must not escape")

    controller.ledger._persist = fail
    with pytest.raises(LedgerUnavailable) as error:
        controller.begin(operation.operation_id, timeout_seconds=30.0)
    assert "private failure" not in str(error.value)
    with pytest.raises(LedgerUnavailable):
        controller.begin(operation.operation_id, timeout_seconds=30.0)
