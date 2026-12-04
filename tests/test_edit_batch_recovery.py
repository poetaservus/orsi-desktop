"""Recover rejected edit batches with model-visible failure and deferral."""
import json
from pathlib import Path

import pytest

from app.agent.contracts import AgentRunStatus
from app.inference.completion import CompletionMetadata
from app.inference.openai_replay import OpenAIReplay
from app.inference.openai_tools import normalize_responses_calls, responses_input
from app.inference.protocol import ModelCapabilityCall, ModelResponse, native_chat_messages
from app.settings.compaction import CompactionConfig
from tests.test_auto_compaction import pressured_messages
from tests.test_command_repetition import command_task
from tests.test_openai_tools import function
from tests.test_t3_orchestration import call, harness, run_arguments


def edits(paths, *, noop=None, suffix="first"):
    return tuple(ModelCapabilityCall(provider_call_id=f"{suffix}-{index}", capability="filesystem.edit_text",
        arguments={"path": str(path), "old_text": "before", "new_text": "before" if index == noop else "after"})
        for index, path in enumerate(paths))


@pytest.mark.parametrize("mismatch", ["missing_text", "stale_digest"])
@pytest.mark.parametrize("position", [0, 1, 2])
def test_batch_source_mismatch_recovers_after_a_fresh_read(harness, mismatch, position):
    make, _, project, _, _ = harness
    paths = [project / f"source-{i}.txt" for i in range(3)]
    target = paths[position]
    for path in paths:
        path.write_text("current" if path == target else "before", encoding="utf-8")
    batch = list(edits(paths))
    if mismatch == "stale_digest":
        batch[position].arguments.update(old_text="current", expected_sha256="0" * 64)
    approved = []

    def propose(_messages):
        definition = next(item for item in model.requests[-1][1] if item.name == "filesystem.edit_text")
        wire_calls = [function(definition, {
            "replace_all": None, "expected_sha256": None, "reversal_reason": None, "repair_diagnosis": None,
            **item.arguments,
        }, call_id=item.provider_call_id) for item in batch]
        replay = OpenAIReplay.from_payload({"id": "resp_batch", "output": wire_calls}, "gpt-6-luna")
        response = normalize_responses_calls(wire_calls, (definition,), CompletionMetadata())
        return response.model_copy(update={"openai_response": replay})

    def reread(messages):
        assert approved == paths[:position]
        expected = ["after"] * position + ["current"] + ["before"] * (len(paths) - position - 1)
        assert [path.read_text() for path in paths] == expected
        assert "read the current" in messages[-1]["content"].lower()
        definitions = model.requests[-1][1]
        native_chat_messages(messages, definitions)
        wire = responses_input(messages, definitions)
        assert any(item.get("id") == "fc_first-0" for item in wire)
        outputs = [item for item in wire if item.get("type") == "function_call_output"]
        assert [item["call_id"] for item in outputs] == [call.provider_call_id for call in batch]
        results = [json.loads(item["output"]) for item in outputs]
        assert all(result["success"] for result in results[:position])
        assert results[position]["error"]["code"] == "invalid_arguments"
        assert all(not result["success"] and result["error"]["code"] == "not_dispatched"
                   for result in results[position + 1:])
        return call("filesystem.read_text", {"path": str(target)}, "reread")

    def correct(messages):
        source = messages[-1]["result"]["output"]
        assert source["text"] == "current" and source["source_complete"]
        corrected = list(edits(paths[position:], suffix="corrected"))
        corrected[0].arguments.update(old_text=source["text"], expected_sha256=source["sha256"])
        return ModelResponse.calls(tuple(corrected))

    service, runtime, model = make([propose, reread, correct, ModelResponse.text("Done")])
    runtime.auto_compaction = CompactionConfig(enabled=True)

    def approve(record):
        approved.append(Path(record.resource))
        runtime.resolve_approval(record.approval_id, True)

    service.set_approval_requester(approve)
    assert service.run("Update these three existing files.") == "Done"
    result = service._turn_result
    assert result.status == AgentRunStatus.COMPLETED, result.message
    assert approved == paths and [p.read_text() for p in paths] == ["after"] * 3
    assert result.capability_calls == len(result.settled_calls) == 5
    assert [item.call.provider_call_id for item in result.settled_calls[:position + 1]] == [
        call.provider_call_id for call in batch[:position + 1]]
    turn = service.store.turns()[0]
    assert len(turn.settled_calls) == 5
    history = responses_input(service.store.agent_messages(openai_replay=True), model.requests[-1][1])
    assert [item["call_id"] for item in history if item.get("type") == "function_call_output"] == [
        item.call.provider_call_id for item in turn.settled_calls]


def test_repeated_batch_source_mismatch_can_be_corrected(harness):
    make, app, project, _, policy = harness
    paths = [project / f"source-{i}.txt" for i in range(2)]
    for path in paths:
        path.write_text("current")
    batches = [ModelResponse.calls(edits(paths, suffix=suffix)) for suffix in ("first", "second")]

    def correct(messages):
        failed = [m["result"] for m in messages if m.get("role") == "capability"]
        assert [item["error"]["code"] for item in failed[:-1]] == [
            "invalid_arguments", "not_dispatched", "invalid_arguments", "not_dispatched"]
        assert failed[-1]["output"]["text"] == "current"
        return ModelResponse.calls(tuple(item.model_copy(
            update={"arguments": {**item.arguments, "old_text": "current"}})
            for item in edits(paths, suffix="corrected")))

    _, runtime, model = make([*batches, call("filesystem.read_text", {"path": str(paths[0])}, "read"),
                             correct, ModelResponse.text("Done")])
    result = runtime.run([{"role": "user", "content": "Update the two files."}],
                         **run_arguments(app, project, policy))
    assert result.status == AgentRunStatus.COMPLETED and len(model.requests) == 5
    assert result.capability_calls == len(result.settled_calls) == 5
    assert all(item.result.error.code.value == "invalid_arguments" for item in result.settled_calls[:2])
    assert all(path.read_text() == "after" for path in paths)


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("position", [0, 1, 2])
def test_no_change_batch_is_corrected_before_any_approval_or_edit(harness, enabled, position):
    make, app, project, _, policy = harness
    paths = [project / f"source-{i}.txt" for i in range(3)]
    for path in paths:
        path.write_text("before", encoding="utf-8")
    approved = []
    def correct(messages):
        assert not approved and all(path.read_text() == "before" for path in paths)
        native_chat_messages(messages, model.requests[-1][1])
        assert "no_change" in messages[-1]["content"]
        assert "None of its calls executed" in messages[-1]["content"]
        return ModelResponse.calls(tuple(c for i, c in enumerate(edits(paths, suffix="corrected")) if i != position))
    _, runtime, model = make([ModelResponse.calls(edits(paths, noop=position)), correct, ModelResponse.text("Done")])
    runtime.auto_compaction = CompactionConfig(enabled=enabled)
    def approve(record):
        approved.append(Path(record.resource))
        runtime.resolve_approval(record.approval_id, True)
    runtime.set_approval_requester(approve)
    result = runtime.run([{"role": "user", "content": "Update only files that need the requested text change."}],
        **run_arguments(app, project, policy))
    assert result.status == AgentRunStatus.COMPLETED, result.message
    assert len(model.requests) == 3 and result.capability_calls == len(result.settled_calls) == 2
    assert approved == [path for i, path in enumerate(paths) if i != position]
    assert [path.read_text() for path in paths] == ["before" if i == position else "after" for i in range(3)]
    assert all(item.result.success for item in result.settled_calls)


def test_batch_correction_preserves_prior_settled_write_without_replay(harness):
    make, app, project, _, policy = harness
    prior, target = project / "prior.txt", project / "target.txt"
    prior.write_text("before")
    target.write_text("before")
    batch = (ModelCapabilityCall(provider_call_id="noop", capability="filesystem.edit_text",
                arguments={"path": str(prior), "old_text": "settled", "new_text": "settled"}),
             edits([target])[0])
    _, runtime, model = make([call("filesystem.write_text", {"path": str(prior), "text": "settled"}, "write"),
        ModelResponse.calls(batch), ModelResponse.calls(edits([target], suffix="corrected")), ModelResponse.text("Done")])
    runtime.auto_compaction = CompactionConfig(enabled=True)
    result = runtime.run([{"role": "user", "content": "Keep the settled first change and finish the remaining file."}],
        **run_arguments(app, project, policy))
    assert result.status == AgentRunStatus.COMPLETED, result.message
    assert len(model.requests) == 4 and result.capability_calls == 2
    assert [item.call.capability for item in result.settled_calls] == ["filesystem.write_text", "filesystem.edit_text"]
    assert prior.read_text() == "settled" and target.read_text() == "after"


def test_correction_after_committed_compaction_uses_complete_tool_pairs(command_task):
    make, project, prior = command_task
    target = project / "remaining.txt"
    target.write_text("before")
    noop = ModelCapabilityCall(provider_call_id="noop", capability="filesystem.edit_text",
        arguments={"path": str(prior), "old_text": "settled", "new_text": "settled"})
    runtime, model, args = make([call("filesystem.write_text", {"path": str(prior), "text": "settled"}, "write"),
        ModelResponse.calls((noop, edits([target])[0])),
        ModelResponse.calls(edits([target], suffix="corrected")), ModelResponse.text("Done")])
    result = runtime.run(pressured_messages(100000), **args)
    assert result.status == AgentRunStatus.COMPLETED, result.message
    assert result.context_compactions >= 1 and model.summaries
    assert len(model.requests) == 4 and result.capability_calls == len(result.settled_calls) == 2
    assert prior.read_text() == "settled" and target.read_text() == "after"


@pytest.mark.parametrize("invalid_first", [False, True])
def test_no_change_batch_remains_correctable_and_dispatches_no_mutation(harness, invalid_first):
    make, app, project, _, policy = harness
    paths = [project / f"source-{i}.txt" for i in range(2)]
    for path in paths:
        path.write_text("before")
    proposed = edits(paths, noop=0)
    first = (proposed[0], ModelCapabilityCall(provider_call_id="mixed", capability="filesystem.stat",
        arguments={"path": str(paths[1])}), proposed[1]) if invalid_first else proposed
    _, runtime, model = make([ModelResponse.calls(first), ModelResponse.calls(proposed), ModelResponse.text("The files remain unchanged.")])
    approved = []
    runtime.set_approval_requester(lambda record: approved.append(record.approval_id))
    result = runtime.run([{"role": "user", "content": "Update the two files."}], **run_arguments(app, project, policy))
    assert result.status == AgentRunStatus.COMPLETED and len(model.requests) == 3
    assert result.capability_calls == 0 and not result.settled_calls and not approved
    assert "no_change" in model.requests[-1][0][-1]["content"]
    assert all(path.read_text() == "before" for path in paths)


def test_no_change_proposal_is_not_a_source_verification_receipt(harness):
    make, app, project, _, policy = harness
    paths = [project / f"source-{i}.txt" for i in range(2)]
    for path in paths:
        path.write_text("before")
    noops = tuple(c.model_copy(update={"arguments": {**c.arguments, "new_text": "before"}}) for c in edits(paths))
    reads = tuple(ModelCapabilityCall(provider_call_id=f"read-{i}", capability="filesystem.read_text",
        arguments={"path": str(path)}) for i, path in enumerate(paths))
    def inspect(messages):
        assert "does not verify" in messages[-1]["content"]
        native_chat_messages(messages, model.requests[-1][1])
        return ModelResponse.calls(reads)
    _, runtime, model = make([ModelResponse.calls(noops), inspect, ModelResponse.text("Read both current sources.")])
    result = runtime.run([{"role": "user", "content": "Check whether these files already contain the requested text."}],
        **run_arguments(app, project, policy))
    assert result.status == AgentRunStatus.COMPLETED, result.message
    assert result.capability_calls == 2 and len(model.requests) == 3
    assert all(item.call.capability == "filesystem.read_text" for item in result.settled_calls)
    assert all(path.read_text() == "before" for path in paths)
