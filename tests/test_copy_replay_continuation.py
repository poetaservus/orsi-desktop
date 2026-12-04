"""Verify prior copy effects against current files through the production turn loop."""
import json
import os

import pytest

from app.agent.bootstrap import build_agent_runtime
from app.agent.contracts import AgentRunStatus
from app.capabilities.contracts import CapabilityErrorCode, CapabilityExecutionError
from app.execution.windows_filesystem import file_identity
from app.inference.protocol import ModelResponse
from app.orchestration.store import RunStore
from app.runtime.cancellation import CancellationSource
from app.security.host_access import HostAccessPolicy
from app.security.permissions import PermissionDecision, PermissionGate, PermissionRule
from app.settings.agent import AgentFeatureConfig
from app.settings.compaction import CompactionConfig
from tests.test_auto_compaction import Crash, Script, call, summary_value
from tests.test_command_repetition import cut


pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows host-copy adapter.")
MESSAGES = [{"role": "user", "content": "Complete the requested disposable file operations."}]


@pytest.fixture
def copy_task(tmp_path):
    app, project = tmp_path / "application", tmp_path / "project"
    app.mkdir()
    project.mkdir()
    policy = HostAccessPolicy.full_local(application_root=app, user_home=tmp_path, acknowledged=True)
    source, destination = project / "source.bin", project / "destination.bin"
    source.write_bytes(b"original")
    opened = []

    def make(replies=(), *, compaction=False, model=None, allow=True):
        model = model or Script(replies)
        flags = AgentFeatureConfig(filesystem_stat_enabled=True, filesystem_copy_enabled=True,
            filesystem_read_text_enabled=True, filesystem_write_text_enabled=True,
            full_local_read_enabled=True, auto_compaction=CompactionConfig(enabled=compaction))
        runtime = build_agent_runtime(model, config=flags, portable_root=app, state_directory=app / "state",
                                      host_access_policy=policy)
        opened.append(runtime)
        approvals = []

        def approve(record):
            approvals.append(record)
            runtime.resolve_approval(record.approval_id, allow if isinstance(allow, bool) else allow(record))

        runtime.set_approval_requester(approve)
        args = dict(session_id="copy-replay", turn_id="turn-1", portable_root=app,
                    allowed_read_roots=(project,), host_access_policy=policy)
        return runtime, model, args, approvals

    yield make, source, destination
    for runtime in opened:
        runtime.shutdown()


def copy(source, destination, identity, **options):
    return call("filesystem.copy", {"source_path": str(source), "destination_path": str(destination),
                                    **options}, identity)


def write(path, text, identity):
    return call("filesystem.write_text", {"path": str(path), "text": text}, identity)


def assert_collision(result):
    assert not result.success and not result.is_undispatched_refusal
    assert result.error.code == CapabilityErrorCode.INVALID_ARGUMENTS
    assert "already exists" in result.error.message and result.output is None


@pytest.mark.parametrize("collision", ["fail", "replace"])
def test_new_identical_copy_and_sibling_observe_collision_policy(copy_task, collision):
    make, source, destination = copy_task
    first = copy(source, destination, "first", **({} if collision == "fail" else {"on_collision": collision}))
    alias = str(source).upper().replace("\\", "/")
    repeats = [copy(alias, destination, f"repeat-{index}", on_collision=collision) for index in range(3)]
    sibling = destination.with_name("next.txt")
    batch = ModelResponse.calls(repeats[-1].capability_calls + write(sibling, "continued", "sibling").capability_calls)

    def finish(messages):
        outputs = [message["result"] for message in messages if message.get("role") == "capability"]
        assert len(outputs) == 5 and outputs[0]["success"] and outputs[-1]["success"]
        if collision == "fail":
            assert all(result["error"]["code"] == "invalid_arguments" for result in outputs[1:-1])
        else:
            assert all(result["output"]["operation"] == "replaced" for result in outputs[1:-1])
        return ModelResponse.text("The copy is current and the remaining file is saved.")

    runtime, model, args, approvals = make([first, *repeats[:2], batch, finish])
    result = runtime.run(MESSAGES, **args)
    assert result.status == AgentRunStatus.COMPLETED, result.message
    copy_count = 1 if collision == "fail" else 4
    assert [record.capability for record in approvals] == ["filesystem.copy"] * copy_count + ["filesystem.write_text"]
    copied = [item.result for item in result.settled_calls[:-1] if item.result.success]
    assert len(copied) == copy_count and file_identity(destination) == copied[-1].output["identity"]
    if collision == "fail":
        for item in result.settled_calls[1:-1]:
            assert_collision(item.result)
    assert len(runtime.executor.journal.records) == copy_count + 1
    assert destination.read_bytes() == b"original" and sibling.read_text() == "continued"
    runtime._cached_results.clear()
    assert runtime.run(MESSAGES, **args) == result and len(model.requests) == 5


@pytest.mark.parametrize("changed", ["source", "destination", "removed", "same_bytes_replaced"])
def test_changed_copy_input_gets_fresh_approval(copy_task, changed):
    make, source, destination = copy_task
    collision = "fail" if changed == "removed" else "replace"
    expected = b"updated!" if changed == "source" else b"original"

    def change(_messages):
        if changed == "source":
            source.write_bytes(expected)
        elif changed == "destination":
            destination.write_bytes(b"external")
        elif changed == "removed":
            destination.unlink()
        else:
            replacement = destination.with_name("replacement.bin")
            replacement.write_bytes(expected)
            replacement.replace(destination)
        return copy(source, destination, "repeat", on_collision=collision)

    runtime, _, args, approvals = make([copy(source, destination, "first", on_collision=collision),
        change, ModelResponse.text("The requested copy completed.")])
    result = runtime.run(MESSAGES, **args)
    assert result.status == AgentRunStatus.COMPLETED, result.message
    assert all(item.result.success for item in result.settled_calls) and len(result.settled_calls) == 2
    assert len(approvals) == 2 and all(record.resource == str(destination) for record in approvals)
    assert approvals[0].approval_id != approvals[1].approval_id
    assert destination.read_bytes() == expected


def test_changed_copy_preserves_fail_on_collision(copy_task):
    make, source, destination = copy_task

    def change(_messages):
        source.write_bytes(b"new data")
        return copy(source, destination, "collision")

    runtime, _, args, approvals = make([copy(source, destination, "first"), change,
        ModelResponse.text("The destination still contains the original copy.")])
    result = runtime.run(MESSAGES, **args)
    assert result.status == AgentRunStatus.COMPLETED, result.message
    error = result.settled_calls[1].result.error
    assert error.code == CapabilityErrorCode.INVALID_ARGUMENTS and "already exists" in error.message
    assert len(approvals) == 1 and destination.read_bytes() == b"original"


def test_changed_copy_can_be_denied_at_new_approval(copy_task):
    make, source, destination = copy_task
    presented = []

    def allow(record):
        presented.append(record)
        return len(presented) == 1

    def change(_messages):
        source.write_bytes(b"new data")
        return copy(source, destination, "deny", on_collision="replace")

    runtime, _, args, approvals = make([copy(source, destination, "first", on_collision="replace"), change,
        ModelResponse.text("The update was denied.")], allow=allow)
    result = runtime.run(MESSAGES, **args)
    assert result.status == AgentRunStatus.COMPLETED, result.message
    denied = result.settled_calls[1].result
    assert denied.error.code == CapabilityErrorCode.PERMISSION_DENIED and denied.metadata["authorization_denied"]
    assert len(approvals) == 2 and destination.read_bytes() == b"original"


@pytest.mark.parametrize("changed_path", ["source", "destination"])
def test_new_copy_approval_rejects_a_later_change(copy_task, changed_path):
    make, source, destination = copy_task
    presented = []

    def approve(record):
        presented.append(record)
        if len(presented) == 2:
            if changed_path == "source":
                source.write_bytes(b"changed after preview")
            else:
                replacement = destination.with_name("replacement.bin")
                replacement.write_bytes(b"external")
                replacement.replace(destination)
        return True

    def propose_update(_messages):
        source.write_bytes(b"updated!")
        return copy(source, destination, "repeat", on_collision="replace")

    runtime, _, args, approvals = make([copy(source, destination, "first", on_collision="replace"),
        propose_update, ModelResponse.text("The copy was refused after a file changed.")], allow=approve)
    result = runtime.run(MESSAGES, **args)
    assert result.status == AgentRunStatus.COMPLETED, result.message
    error = result.settled_calls[-1].result.error
    assert error.code == CapabilityErrorCode.PERMISSION_DENIED and "changed after the preview" in error.message
    assert len(approvals) == 2
    assert destination.read_bytes() == (b"original" if changed_path == "source" else b"external")


@pytest.mark.parametrize("scope", ["deny", "outside_read_scope"])
def test_copy_verification_respects_current_authority(copy_task, monkeypatch, scope):
    make, source, destination = copy_task

    def forbidden_snapshot(*_):
        pytest.fail("Copy receipt verification read an unauthorized file.")

    def change(_messages):
        if scope == "deny":
            runtime.permission_gate = PermissionGate((PermissionRule("deny-copy", PermissionDecision.DENY,
                capability_pattern="filesystem.copy"),))
        return copy(source, destination, "repeat", on_collision=collision)

    monkeypatch.setattr("app.capabilities.filesystem_copy.open_file_snapshot", forbidden_snapshot)
    collision = "replace" if scope == "deny" else "fail"
    runtime, _, args, approvals = make([copy(source, destination, "first", on_collision=collision), change,
        ModelResponse.text("The follow-up could not proceed.")])
    if scope == "outside_read_scope":
        args["host_access_policy"] = HostAccessPolicy.portable_root(args["portable_root"])
    result = runtime.run(MESSAGES, **args)
    assert result.status == AgentRunStatus.COMPLETED, result.message
    error = result.settled_calls[1].result.error
    assert error.code == (CapabilityErrorCode.PERMISSION_DENIED if scope == "deny"
                          else CapabilityErrorCode.INVALID_ARGUMENTS)
    assert len(approvals) == 1 and destination.read_bytes() == b"original"


def test_copy_in_batch_checks_source_after_earlier_sibling_writes_it(copy_task):
    make, source, destination = copy_task
    batch = ModelResponse.calls(write(source, "changed", "new-source").capability_calls
        + copy(source, destination, "repeat", on_collision="replace").capability_calls)
    runtime, _, args, approvals = make([copy(source, destination, "first", on_collision="replace"),
        batch, ModelResponse.text("The copy contains the updated source.")])
    result = runtime.run(MESSAGES, **args)
    assert result.status == AgentRunStatus.COMPLETED, result.message
    assert len(result.settled_calls) == 3 and all(item.result.success for item in result.settled_calls)
    assert [record.capability for record in approvals] == ["filesystem.copy", "filesystem.write_text", "filesystem.copy"]
    assert destination.read_bytes() == b"changed"


def test_copy_duplicate_after_reply_repair_leaves_turn_running(copy_task):
    make, source, destination = copy_task
    runtime, _, args, approvals = make([copy(source, destination, "first"), cut(),
        copy(source, destination, "repeat"), ModelResponse.text("The previous copy is current.")])
    result = runtime.run(MESSAGES, **args)
    assert result.status == AgentRunStatus.COMPLETED and result.output_repairs == 1
    first, repeat = result.settled_calls
    assert first.result.success
    assert_collision(repeat.result)
    assert len(approvals) == 1 and destination.read_bytes() == b"original"


def test_new_copy_proposal_checks_collision_after_checkpoint_restart(copy_task, monkeypatch):
    make, source, destination = copy_task
    initial = copy(source, destination, "first").model_copy(update={"assistant_text": "Progress notes. " * 1_400})
    invalid_summary = json.dumps(summary_value(completed_actions=[
        {"text": "Missing receipt", "call_ids": ["unknown-receipt"]},
    ]))
    model = Script([initial], summary=invalid_summary)
    model.context_length = 60_000
    runtime, _, args, approvals = make(model=model, compaction=True)
    runtime.limits = runtime.limits.model_copy(update={"max_transcript_bytes": 12_000})
    save = RunStore.save_continuation

    def crash(store, value, **options):
        save(store, value, **options)
        if value.checkpoints:
            raise Crash()

    with monkeypatch.context() as patch:
        patch.setattr(RunStore, "save_continuation", crash)
        with pytest.raises(Crash):
            runtime.run(MESSAGES, **args)
    assert len(approvals) == 1 and destination.read_bytes() == b"original"
    runtime.shutdown()
    resumed_model = Script([copy(source, destination, "repeat"), ModelResponse.text("The copy is current.")])
    resumed_model.context_length = model.context_length
    resumed, _, _, resumed_approvals = make(model=resumed_model, compaction=True)
    resumed.limits = runtime.limits
    result = resumed.run(MESSAGES, **args)
    assert result.status == AgentRunStatus.COMPLETED and result.context_compactions == 1
    first, repeat = result.settled_calls
    assert first.result.success
    assert_collision(repeat.result)
    assert not resumed_approvals and len(resumed.executor.journal.records) == 1
    assert destination.read_bytes() == b"original"


def test_cancellation_during_new_copy_preparation_stops_without_another_copy(copy_task, monkeypatch):
    make, source, destination = copy_task
    control = CancellationSource()
    runtime, model, args, approvals = make([copy(source, destination, "first"), copy(source, destination, "repeat")])
    capability = runtime.registry.resolve("filesystem.copy")
    resource = capability.permission_resource

    def cancel(*args):
        if approvals:
            control.cancel()
        return resource(*args)

    monkeypatch.setattr(capability, "permission_resource", cancel)
    result = runtime.run(MESSAGES, **args, cancellation=control.token)
    assert result.status == AgentRunStatus.CANCELLED and len(model.requests) == 2
    assert len(approvals) == 1 and destination.read_bytes() == b"original"


def test_uncertain_copy_still_stops_before_remaining_work(copy_task, monkeypatch):
    make, source, destination = copy_task
    pending = destination.with_name("pending.txt")

    def change(_messages):
        source.write_bytes(b"changed")
        return ModelResponse.calls(copy(source, destination, "uncertain", on_collision="replace").capability_calls
            + write(pending, "must remain pending", "pending").capability_calls)

    runtime, _, args, approvals = make([copy(source, destination, "first", on_collision="replace"), change])
    capability = runtime.registry.resolve("filesystem.copy")
    execute = capability.execute

    def report_uncertainty(arguments, context):
        output = execute(arguments, context)
        if output["operation"] == "replaced":
            raise CapabilityExecutionError(CapabilityErrorCode.OUTCOME_UNKNOWN, "Synthetic unsettled verification.")
        return output

    monkeypatch.setattr(capability, "execute", report_uncertainty)
    result = runtime.run(MESSAGES, **args)
    assert result.status == AgentRunStatus.INTERNAL_FAILURE and len(approvals) == 2
    assert result.settled_calls[-1].result.error.code == CapabilityErrorCode.OUTCOME_UNKNOWN
    assert destination.read_bytes() == b"changed" and not pending.exists()
