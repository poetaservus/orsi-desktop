"""Execution-loop parity checks using disposable files and scripted replies."""
from hashlib import sha256
from math import ceil

import pytest

from app.agent.contracts import AgentRunStatus
from app.capabilities.contracts import CapabilityErrorCode
from app.inference.cloud_errors import CloudErrorCode, CloudInferenceError
from app.inference.protocol import ModelCapabilityCall, ModelResponse
from app.orchestration.store import RunStore
from app.runtime.cancellation import CancellationSource
from app.settings.agent import AgentRuntimeLimits
from tests.test_t3_orchestration import call, harness, run_arguments


OBJECTIVE = [{"role": "user", "content": "Apply the requested ordered changes to these disposable files."}]


def digest(text):
    return sha256(text.encode()).hexdigest()


def patch(identity, path, old, new, **arguments):
    return call("filesystem.edit_text", {
        "path": str(path), "old_text": old, "new_text": new, **arguments,
    }, identity)


def read(identity, path):
    return call("filesystem.read_text", {"path": str(path)}, identity)


def revision_sequence(path):
    # Reuse the LTR-01 rollback, changed basis and old text-operation signature.
    # The stale SHA on the penultimate edit keeps the final candidate novel even
    # when the obsolete cycle warning is absent.
    initial = "slot=old\nbasis=base"
    current = "slot=new\nbasis=revised"
    restored = "slot=old\nbasis=revised"
    return [
        read("initial-read", path),
        patch("initial-change", path, "slot=old", "slot=new"),
        patch("first-return", path, "slot=new", "slot=old"),
        read("rollback-read", path),
        ModelResponse.calls(patch("explained-return", path, "slot=new", "slot=old",
            reversal_reason="Restore the original slot before making a separate improvement.").capability_calls
            + read("after-explained-return", path).capability_calls),
        patch("new-basis", path, initial, "slot=intermediate\nbasis=revised"),
        patch("new-slot", path, "slot=intermediate", "slot=new",
              expected_sha256=digest("slot=intermediate\nbasis=revised")),
        patch("stale-return", path, "slot=new", "slot=old", expected_sha256=digest(initial)),
        read("current-read", path),
    ], patch("novel-return", path, "slot=new", "slot=old", expected_sha256=digest(current)), restored


def test_reused_edit_signature_reaches_novel_revision_and_dispatches_batch_sibling(harness):
    """LTR-01 scenario 3, with the old stop proposal still present in the same turn."""
    make, app, project, _, policy = harness
    path, sibling = project / "main.py", project / "pending.txt"
    path.write_bytes(b"slot=old\nbasis=base")
    replies, novel, restored = revision_sequence(path)
    sibling_write = call("filesystem.write_text", {"path": str(sibling), "text": "independent"}, "sibling")
    batch = ModelResponse.calls(novel.capability_calls + sibling_write.capability_calls)
    _, runtime, model = make([*replies, batch, ModelResponse.text("Finished the requested changes.")])
    approvals = []

    def approve(record):
        approvals.append(record)
        runtime.resolve_approval(record.approval_id, True)

    runtime.set_approval_requester(approve)
    args = run_arguments(app, project, policy)
    result = runtime.run(OBJECTIVE, **args)
    assert result.status == AgentRunStatus.COMPLETED, result.message
    assert result.completion.local_stop_reason is None
    assert result.model_requests == len(model.requests) == 11
    earlier = result.settled_calls[:-2]
    assert digest(restored) not in {item.result.output.get("sha256") for item in earlier if item.result.success}
    receipts = {item.call.provider_call_id: item.result for item in result.settled_calls}
    assert receipts["first-return"].output["sha256"] == digest("slot=old\nbasis=base")
    assert receipts["stale-return"].error.code == CapabilityErrorCode.INVALID_ARGUMENTS
    assert "source digest does not match" in receipts["stale-return"].error.message
    assert receipts["novel-return"].success and receipts["novel-return"].output["sha256"] == digest(restored)
    assert receipts["sibling"].success and [record.resource for record in approvals[-2:]] == [str(path), str(sibling)]
    assert len(approvals) == 6 and path.read_bytes() == restored.encode()
    assert sibling.read_text() == "independent"
    runtime._cached_results.clear()
    assert runtime.run(OBJECTIVE, **args) == result and len(model.requests) == 11


def stat_batches(project, count):
    calls = []
    for index in range(count):
        path = project / f"file-{index:04}.txt"
        path.write_text("fixture")
        calls.append(ModelCapabilityCall(provider_call_id=f"stat-{index}", capability="filesystem.stat",
                                         arguments={"path": str(path)}))
    return [ModelResponse.calls(tuple(calls[start:start + 8])) for start in range(0, count, 8)]


def test_identical_invalid_edits_remain_model_visible_and_can_take_an_alternative(harness):
    make, app, project, _, policy = harness
    path = project / "answer.txt"
    attempts = [patch(f"invalid-{index}", path, "missing", "changed", expected_sha256="invalid")
                for index in range(5)]

    def alternative(messages):
        results = [message["result"] for message in messages if message["role"] == "capability"]
        assert len(results) == 5 and all(result["error"]["code"] == "invalid_arguments" for result in results)
        assert all("edit_recovery" not in result["metadata"] for result in results)
        assert path.read_text() == "before"
        return call("filesystem.write_text", {"path": str(path), "text": "corrected"}, "alternative")

    _, runtime, model = make([*attempts, alternative, ModelResponse.text("Applied the alternative.")])
    result = runtime.run(OBJECTIVE, **run_arguments(app, project, policy))
    assert result.status == AgentRunStatus.COMPLETED, result.message
    assert len(model.requests) == 7 and result.semantic_corrections == 5
    assert result.settled_calls[-1].result.success and path.read_text() == "corrected"


@pytest.mark.parametrize("count", [1000, 2000])
def test_productive_turn_completes_past_former_tool_and_request_counts(harness, count):
    make, app, project, _, policy = harness
    batches = stat_batches(project, count)

    def complete(messages):
        results = [message["result"] for message in messages if message["role"] == "capability"]
        assert len(results) == count and all(result["success"] for result in results)
        return ModelResponse.text("Inspected the requested files.")

    _, runtime, model = make([*batches, complete])
    runtime.limits = AgentRuntimeLimits(cloud_max_steps=2, cloud_max_model_requests=2,
                                        cloud_max_capability_calls=2)
    # Endurance measures the actual execution loop and stat capability. The
    # incident test separately covers the durable run store and reopen.
    runtime._run_store_factory = lambda _: RunStore()
    result = runtime.run(OBJECTIVE, **run_arguments(app, project, policy))
    assert result.status == AgentRunStatus.COMPLETED, result.message
    assert result.model_requests == len(model.requests) == ceil(count / 8) + 1
    assert result.capability_calls == len(result.settled_calls) == count
    assert len({item.result.output["path"] for item in result.settled_calls}) == count


@pytest.mark.parametrize("stop", ["cancelled", "provider_failure"])
def test_extended_edit_turn_preserves_settled_work_on_terminal_event(harness, stop):
    make, app, project, _, policy = harness
    batches = stat_batches(project, 136)
    path = project / "answer.txt"
    edit = patch("approved-edit", path, "before", "after")
    control = CancellationSource()

    def fail(_messages):
        raise CloudInferenceError("Scripted provider quota failure.", code=CloudErrorCode.QUOTA)

    def observe(item):
        if stop == "cancelled" and item.call.provider_call_id == "approved-edit":
            control.cancel()

    _, runtime, model = make([*batches, edit, fail])
    runtime._run_store_factory = lambda _: RunStore()
    result = runtime.run(OBJECTIVE, **run_arguments(app, project, policy),
                         cancellation=control.token, settled_observer=observe)
    expected = AgentRunStatus.CANCELLED if stop == "cancelled" else AgentRunStatus.MODEL_UNAVAILABLE
    assert result.status == expected
    assert result.capability_calls == len(result.settled_calls) == 137
    assert all(item.result.success for item in result.settled_calls)
    assert len(model.requests) == len(batches) + (1 if stop == "cancelled" else 2)
    assert path.read_text() == "after"
