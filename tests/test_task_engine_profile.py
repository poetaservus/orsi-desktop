"""Essential persistence/privacy gates with an owned synthetic encrypted profile."""
import sqlite3

import pytest

from app.task_engine import Authorization, Binding, Budget, OperationPlan, Receipt, Requirement, SQLiteLedger, TaskController, TaskSpec
from app.task_engine.ledger import LedgerConflict, LedgerUnavailable
from app.vault.engine import Vault
from app.vault.session import ProfileSession
from app.vault.types import VaultLocked


MARKER = "SYNTHETIC-REBUILD-PRIVATE-REQUEST-NEVER-PLAINTEXT"


@pytest.fixture
def profile(tmp_path):
    vault = Vault.create(tmp_path / "owned-profile", b"synthetic-rebuild-test-password")
    session = ProfileSession(vault)
    yield session
    session.lock()


def create(ledger, *, formatting=False):
    task = TaskSpec(task_id="owned-task", request=MARKER,
        bindings=(Binding(target_id="owned-doc", identity_digest="a" * 64, native_fingerprint="b" * 64, generation=1),),
        requirements=(Requirement(requirement_id="owned-req", target_id="owned-doc", items=("owned-cell",),
                                  save_required=formatting,
                                  allowed_kinds=("inspect", "mutate", "verify", "save") if formatting else ("inspect", "verify")),))
    controller = TaskController.create(ledger, task, Budget(timeout_seconds=300.0))
    controller.scope()
    return controller


def inspect_plan():
    return OperationPlan(operation_id="owned-operation", task_id="owned-task", target_id="owned-doc",
        requirement_ids=("owned-req",), kind="inspect", items=("owned-cell",), intent_digest="c" * 64,
        expected_revision=0, expected_fingerprint="b" * 64, binding_digest="a" * 64, generation=1)


def test_encrypted_sqlite_checkpoint_reopens_with_same_scope_and_budget(profile, tmp_path):
    ledger = SQLiteLedger.profile(profile)
    controller = create(ledger)
    controller.request_model()
    operation = inspect_plan()
    controller.propose(operation)
    controller.begin(operation.operation_id, timeout_seconds=10.0)
    controller.settle(Receipt(operation_id=operation.operation_id, plan_digest=operation.digest, outcome="succeeded",
                              revision=0, native_fingerprint="b" * 64, covered=("owned-cell",)))
    controller.close()
    ledger.close()

    reopened = SQLiteLedger.profile(profile)
    resumed = TaskController.open(reopened, "owned-task")
    try:
        assert resumed.snapshot.spec.request == MARKER
        assert resumed.snapshot.model_requests == 1
        assert resumed.snapshot.operations[0].receipt.covered == ("owned-cell",)
        assert [event[0] for event in reopened.events("owned-task")] == list(range(resumed.snapshot.version + 1))
    finally:
        resumed.close()
        reopened.close()
    # Release the intentionally exclusive native profile lease before inspecting
    # all physical files; the privacy check must not skip a locked file.
    profile.lock()
    for path in tmp_path.rglob("*"):
        if path.is_file():
            content = path.read_bytes()
            assert MARKER.encode() not in content
            assert b"SQLite format 3" not in content
    assert not list(tmp_path.rglob("*-wal")) and not list(tmp_path.rglob("*-journal"))


def test_profile_lock_revokes_task_reads_and_releases_ledger_owner(profile):
    ledger = SQLiteLedger.profile(profile)
    controller = create(ledger)
    profile.lock()
    with pytest.raises((VaultLocked, LedgerUnavailable)):
        controller.snapshot
    controller.close()
    ledger.close()


def test_one_profile_snapshot_writer_and_one_live_task_controller(profile):
    ledger = SQLiteLedger.profile(profile)
    controller = create(ledger)
    with pytest.raises(LedgerConflict):
        SQLiteLedger.profile(profile)
    with pytest.raises(LedgerConflict):
        TaskController.open(ledger, "owned-task")
    controller.close()
    ledger.close()
    replacement = SQLiteLedger.profile(profile)
    replacement.close()


@pytest.mark.parametrize("write_before_failure", [False, True])
@pytest.mark.parametrize("kind", ["inspect", "mutate"])
def test_storage_ack_fault_reopens_only_durable_state_and_never_replays_unknown_dispatch(profile, write_before_failure, kind):
    ledger = SQLiteLedger.profile(profile)
    controller = create(ledger, formatting=kind == "mutate")
    operation = inspect_plan().model_copy(update={"kind": kind})
    controller.propose(operation)
    if operation.mutating:
        controller.authorize(operation.operation_id, Authorization(authorization_id="owned-approval",
                             plan_digest=operation.digest, decision="granted"))
    persist = ledger._persist

    def fault(data):
        if write_before_failure:
            persist(data)
        raise OSError(MARKER)

    ledger._persist = fault
    with pytest.raises(LedgerUnavailable) as error:
        controller.begin(operation.operation_id, timeout_seconds=10.0)
    assert MARKER not in str(error.value)
    controller.close()

    restored = SQLiteLedger.profile(profile)
    resumed = TaskController.open(restored, "owned-task")
    try:
        if write_before_failure:
            assert resumed.snapshot.state == ("uncertain" if kind == "mutate" else "failed")
            assert resumed.snapshot.reason == "interrupted"
            assert resumed.begin(operation.operation_id, timeout_seconds=10.0) is None
        else:
            assert resumed.snapshot.operations[0].status == "planned"
            assert resumed.begin(operation.operation_id, timeout_seconds=10.0) is not None
    finally:
        resumed.close()
        restored.close()


def test_entire_approved_workflow_remains_complete_after_encrypted_reopen(profile):
    ledger = SQLiteLedger.profile(profile)
    controller = create(ledger, formatting=True)
    controller.request_model()
    for kind in ("mutate", "verify", "save"):
        target = controller.snapshot.targets[0]
        operation = inspect_plan().model_copy(update={"kind": kind, "operation_id": "owned-" + kind,
            "expected_revision": target.revision, "expected_fingerprint": target.native_fingerprint})
        controller.propose(operation)
        if operation.mutating:
            controller.authorize(operation.operation_id, Authorization(authorization_id="auth-" + kind,
                                 plan_digest=operation.digest, decision="granted"))
        controller.begin(operation.operation_id, timeout_seconds=10.0)
        controller.settle(Receipt(operation_id=operation.operation_id, plan_digest=operation.digest, outcome="succeeded",
            revision=1, native_fingerprint="d" * 64, changed=("owned-cell",) if kind == "mutate" else (),
            covered=("owned-cell",) if kind == "verify" else (), preservation_passed=kind == "verify"))
        if kind == "verify":
            assert not controller.finish().ready
    assert controller.finish().ready
    controller.close()
    ledger.close()
    reopened = SQLiteLedger.profile(profile)
    resumed = TaskController.open(reopened, "owned-task")
    try:
        assert resumed.snapshot.state == "complete" and resumed.finish().ready
        assert resumed.snapshot.model_requests == 1
        assert resumed.snapshot.targets[0].saved_revision == resumed.snapshot.targets[0].revision == 1
    finally:
        resumed.close()
        reopened.close()


def test_foreign_snapshot_fails_closed_and_releases_profile_owner(profile):
    database = sqlite3.connect(":memory:")
    database.execute("CREATE TABLE metadata(engine_schema TEXT)")
    database.execute("INSERT INTO metadata VALUES ('foreign-engine')")
    database.commit()
    profile.path("state/task_engine_v1.sqlite").write_bytes(database.serialize())
    database.close()
    with pytest.raises(LedgerUnavailable):
        SQLiteLedger.profile(profile)
    profile.path("state/task_engine_v1.sqlite").unlink()
    fresh = SQLiteLedger.profile(profile)
    fresh.close()
