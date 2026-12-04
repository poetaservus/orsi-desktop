"""Output cutoff recovery through the replacement runtime and real file tools."""
import json

import pytest

from app.agent.contracts import AgentRunResult, AgentRunStatus
from app.inference.completion import CompletionMetadata
from app.inference.protocol import ModelResponse, ModelProtocolFailureCode
from app.runtime.cancellation import CancellationSource
from tests.test_t3_orchestration import harness, call, run_arguments


def cut(**changes):
    fields = dict(finish_reason="length", failure_reason="output_limit", interrupted=True,
                  observed_function_call=True, request_phase="reply")
    fields.update(changes)
    return ModelResponse.failure(ModelProtocolFailureCode.OUTPUT_TRUNCATED, "Cut off.").model_copy(
        update={"completion": CompletionMetadata(**fields), "partial_text": "DISCARDED PRIVATE PARTIAL"})


def provider_cut(**changes):
    return cut(**({"finish_reason": "error", "failure_reason": "provider_unavailable"} | changes))


def execute(runtime, app, project, policy, **options):
    return runtime.run([{"role": "user", "content": "finish the project"}],
                       **run_arguments(app, project, policy), **options)


@pytest.mark.parametrize("interrupt", [cut, provider_cut])
def test_cutoff_recovers_preserving_receipts_approvals_and_durable_result(harness, interrupt):
    make, app, project, state, policy = harness
    first, second = project/"answer.txt", project/"second.txt"
    def repaired(messages):
        assert first.read_text() == "saved"
        assert "DISCARDED PRIVATE PARTIAL" not in json.dumps(messages)
        assert "one smaller complete operation" in messages[-1]["content"]
        assert sum(m["role"] == "capability" for m in messages) == 1
        return call("filesystem.write_text", {"path": str(second), "text": "small"}, "small")
    service, runtime, model = make([
        call("filesystem.write_text", {"path": str(first), "text": "saved"}), interrupt(), repaired,
        ModelResponse.text("done")])
    approvals = []
    def approve(record):
        approvals.append(record)
        runtime.resolve_approval(record.approval_id, True)
    runtime.set_approval_requester(approve)
    assert service.run("finish the project") == "done"
    result = service._turn_result
    assert result.status == AgentRunStatus.COMPLETED and result.output_repairs == 1
    assert result.model_requests == result.steps == 4 and result.protocol_failures == 0
    assert len(approvals) == len(result.settled_calls) == 2 and second.read_text() == "small"
    assert result.completion_history[1].failure_reason == interrupt().completion.failure_reason
    assert AgentRunResult.model_validate_json(result.model_dump_json()) == result
    from app.conversation.store import ConversationStore
    assert ConversationStore(service.store.path).turns()[0].outcome.output_repairs == 1
    runtime._cached_results.clear()
    restored = runtime.run([], session_id=service.store.session_id, turn_id=service.store.turns()[0].turn_id,
                           portable_root=app, allowed_read_roots=(project,), host_access_policy=policy)
    assert restored == result and len(model.requests) == 4 and len(approvals) == 2


@pytest.mark.parametrize("interrupt", [cut, provider_cut])
def test_allowance_is_per_turn_even_with_success_between_cutoffs(harness, interrupt):
    make, app, project, state, policy = harness
    read = call("filesystem.read_text", {"path": str(project/"answer.txt")})
    service, runtime, model = make([cut(), read, interrupt(), read, interrupt(), ModelResponse.text("unused")])
    result = execute(runtime, app, project, policy)
    assert result.status == AgentRunStatus.INCOMPLETE and result.output_repairs == 2
    assert result.model_requests == 5 and len(result.settled_calls) == 2
    assert result.completion.failure_reason == interrupt().completion.failure_reason
    assert "allowance was exhausted" in result.message
    if interrupt is provider_cut:
        assert "Tool results recorded: 2" in result.partial_text
        assert "DISCARDED PRIVATE PARTIAL" not in result.partial_text
    assert len(result.completion_history) == 5


@pytest.mark.parametrize("changes", [
    {"observed_function_call": False}, {"observed_function_call": None},
    {"request_phase": None}, {"request_phase": "completion_review"}, {"request_phase": "image_generation"},
    {"finish_reason": "error", "failure_reason": "stream_connection", "request_phase": "completion_review"},
    {"finish_reason": "error", "failure_reason": "provider_unavailable", "observed_function_call": False},
    {"finish_reason": "error", "failure_reason": "provider_unavailable", "request_phase": "completion_review"},
    {"finish_reason": "content_filter", "failure_reason": "content_filter"},
    {"finish_reason": "cancelled", "failure_reason": "cancelled"},
    {"failure_reason": None},
])
def test_other_incomplete_responses_are_terminal(harness, changes):
    make, app, project, state, policy = harness
    service, runtime, model = make([cut(**changes), ModelResponse.text("unused")])
    result = execute(runtime, app, project, policy)
    assert result.status == AgentRunStatus.INCOMPLETE and result.output_repairs == 0
    assert len(model.requests) == 1 and not result.settled_calls


def test_local_model_does_not_use_cloud_recovery(harness):
    make, app, project, state, policy = harness
    service, runtime, model = make([cut(), ModelResponse.text("unused")])
    model.mode = "local"
    result = execute(runtime, app, project, policy)
    assert result.status == AgentRunStatus.INCOMPLETE and result.output_repairs == 0
    assert len(model.requests) == 1


@pytest.mark.parametrize("limit", ["cloud_max_model_requests", "cloud_max_steps"])
def test_recovery_continues_past_former_request_and_step_limits(harness, limit):
    make, app, project, state, policy = harness
    service, runtime, model = make([cut(), ModelResponse.text("Recovered")])
    runtime.limits = runtime.limits.model_copy(update={limit: 1})
    result = execute(runtime, app, project, policy)
    assert result.status == AgentRunStatus.COMPLETED and result.model_requests == 2 and not result.settled_calls
    assert result.output_repairs == 1 and len(model.requests) == 2


@pytest.mark.parametrize("stop", ["cancel", "deadline", "guard", "transcript"])
@pytest.mark.parametrize("interrupt", [cut, provider_cut])
def test_scheduled_recovery_honors_all_stop_boundaries(harness, stop, interrupt):
    make, app, project, state, policy = harness
    control, moment, blocked = CancellationSource(), [0.0], [False]
    service, runtime, model = make([interrupt(), ModelResponse.text("unused")])
    runtime._clock = lambda: moment[0]
    runtime.limits = runtime.limits.model_copy(update={"overall_timeout_seconds": 1.0})
    def activity(text):
        if text != "Continuing with a smaller operation…":
            return
        if stop == "cancel": control.cancel()
        elif stop == "deadline": moment[0] = 2.0
        elif stop == "guard": blocked[0] = True
        else: runtime.limits = runtime.limits.model_copy(update={"max_transcript_bytes": 1})
    result = execute(runtime, app, project, policy, cancellation=control.token, activity_observer=activity,
                     continuation_guard=lambda: "Profile locked." if blocked[0] else None)
    expected = {"cancel": AgentRunStatus.CANCELLED, "deadline": AgentRunStatus.TIMED_OUT,
                "guard": AgentRunStatus.INCOMPLETE, "transcript": AgentRunStatus.TRANSCRIPT_LIMIT}
    assert result.status == expected[stop] and len(model.requests) == 1
    assert not result.settled_calls


@pytest.mark.parametrize("interrupt", [cut, provider_cut])
def test_incomplete_response_with_parseable_call_never_dispatches(harness, interrupt):
    make, app, project, state, policy = harness
    path = project/"answer.txt"
    incomplete = call("filesystem.write_text", {"path": str(path), "text": "NEVER"}).model_copy(
        update={"completion": interrupt().completion})
    service, runtime, model = make([incomplete, ModelResponse.text("stopped proposing changes")])
    result = execute(runtime, app, project, policy)
    assert result.status == AgentRunStatus.COMPLETED and result.output_repairs == 1
    assert not result.settled_calls and path.read_text() == "before"
    assert "NEVER" not in json.dumps(model.requests[1][0])


def test_replacement_write_can_be_denied(harness):
    make, app, project, state, policy = harness
    service, runtime, model = make([cut(), call("filesystem.write_text",
        {"path": str(project/"answer.txt"), "text": "denied"}), ModelResponse.text("denied")])
    approvals = []
    def deny(record):
        approvals.append(record)
        runtime.resolve_approval(record.approval_id, False)
    runtime.set_approval_requester(deny)
    result = execute(runtime, app, project, policy)
    assert result.status == AgentRunStatus.COMPLETED and result.output_repairs == 1
    assert len(approvals) == 1 and result.settled_calls[0].result.error.code.value == "permission_denied"
    assert (project/"answer.txt").read_text() == "before"


@pytest.mark.parametrize("after_bounds_rejection", [False, True])
def test_complete_repaired_batch_can_repeat_a_settled_text_write(harness, after_bounds_rejection):
    make, app, project, state, policy = harness
    path = project/"answer.txt"
    write = call("filesystem.write_text", {"path": str(path), "text": "once"})
    repeat = call("filesystem.write_text", {"path": str(path), "text": "once"}, "new-provider-id")
    fresh = call("filesystem.write_text", {"path": str(project/"fresh.txt"), "text": "unused"}, "fresh")
    recovery = [ModelResponse.failure(ModelProtocolFailureCode.RECOVERY_BOUNDS_EXCEEDED,
                                      "This proposal exceeded the temporary recovery bounds.")] if after_bounds_rejection else []
    batch = ModelResponse.calls(fresh.capability_calls + repeat.capability_calls)

    def retry_after_bounds(messages):
        assert not (project/"fresh.txt").exists()
        assert "recover" in messages[-1]["content"].lower()
        return batch

    service, runtime, model = make([write, cut(), *(recovery or [batch]), retry_after_bounds,
                                    ModelResponse.text("Finished the writes.")])
    result = execute(runtime, app, project, policy)
    assert result.status == AgentRunStatus.COMPLETED and result.output_repairs == 1
    assert result.capability_calls == len(result.settled_calls) == 3 and path.read_text() == "once"
    assert result.model_requests == len(model.requests) == 5
    assert (project/"fresh.txt").read_text() == "unused"


def test_uncertain_prior_write_prevents_recovery(harness):
    from tests.test_operation_review import uncertain
    make, app, project, state, policy = harness
    service, runtime, model = make([cut(), ModelResponse.text("unused")])
    uncertain(runtime.executor.journal, app)
    result = execute(runtime, app, project, policy)
    assert result.status == AgentRunStatus.INCOMPLETE and result.output_repairs == 0
    assert len(model.requests) == 1 and "uncertain outcome" in result.message


def test_valid_proposal_exceeding_temporary_bounds_gets_a_fresh_normal_request(harness):
    make, app, project, _, policy = harness
    first = call("filesystem.stat", {"path": str(project/"answer.txt")}, "first")
    second = call("filesystem.stat", {"path": str(project)}, "second")
    oversized = ModelResponse.calls(first.capability_calls + second.capability_calls)
    def reconsider(messages):
        assert not any(message["role"] == "capability" for message in messages)
        assert "recovery_bounds_exceeded" in json.dumps(messages)
        assert "one smaller complete operation" not in json.dumps(messages)
        return oversized
    _, runtime, model = make([provider_cut(), oversized, reconsider, ModelResponse.text("Done.")])

    result = execute(runtime, app, project, policy)

    assert result.status == AgentRunStatus.COMPLETED
    assert result.protocol_failures == 1 and result.consecutive_format_failures == 0
    assert len(model.requests) == 4
    assert [item.call.provider_call_id for item in result.settled_calls] == ["first", "second"]


@pytest.mark.parametrize("batch", ["reads", "write", "duplicate_id"])
def test_completed_batch_recovers_only_independent_reads(tmp_path, monkeypatch, batch):
    from app.agent.bootstrap import build_agent_runtime
    from app.security.host_access import HostAccessPolicy
    from app.settings.agent import AgentFeatureConfig
    from tests.test_openai_phase1 import response
    from tests.test_openai_tools import function, scripted_sdk

    app, project = tmp_path/"application", tmp_path/"project"
    app.mkdir()
    project.mkdir()
    existing = project/"sample.txt"
    existing.write_text("fixture")
    target = project/"must-not-write.txt"
    payloads = []
    engine, _, requests, _ = scripted_sdk(monkeypatch, payloads)
    policy = HostAccessPolicy.full_local(application_root=app, user_home=tmp_path, acknowledged=True)
    runtime = build_agent_runtime(engine, config=AgentFeatureConfig(filesystem_stat_enabled=True,
        filesystem_read_text_enabled=True, filesystem_write_text_enabled=True, full_local_read_enabled=True),
        portable_root=app, state_directory=app/"state", host_access_policy=policy)
    definitions = {item.name: item for item in runtime.registry.model_definitions()}
    stat = definitions["filesystem.stat"]
    valid = function(stat, {"path": str(existing)}, call_id="valid")
    invalid = function(definitions["filesystem.read_text"], call_id="invalid", arguments='{"PRIVATE MALFORMED')
    if batch == "write":
        valid = function(definitions["filesystem.write_text"],
            {"path": str(target), "text": "never written", "reversal_reason": None, "repair_diagnosis": None},
            call_id="valid")
    proposals = [invalid, valid]
    if batch == "duplicate_id":
        proposals.append(function(stat, {"path": str(project)}, call_id="invalid", id="fc_other"))
    payloads.extend([response(output=proposals), response("Done.", id="resp_done")])
    approvals = []
    runtime.set_approval_requester(approvals.append)
    try:
        result = execute(runtime, app, project, policy)
        assert result.status == AgentRunStatus.COMPLETED and result.protocol_failures == 1
        assert len(requests) == 2 and not approvals and not target.exists()
        feedback = requests[1]["input"]
        assert "PRIVATE MALFORMED" not in json.dumps(feedback)
        outputs = [item for item in feedback if item.get("type") == "function_call_output"]
        if batch == "reads":
            assert [item["call_id"] for item in outputs] == ["valid"]
            assert json.loads(outputs[0]["output"])["success"]
            assert [item.call.provider_call_id for item in result.settled_calls] == ["valid"]
            assert "Affected tools: filesystem.read_text" in json.dumps(feedback)
        else:
            assert not outputs and not result.settled_calls
            reason = "duplicate_call_id" if batch == "duplicate_id" else "malformed_arguments"
            assert reason in json.dumps(feedback)
    finally:
        runtime.shutdown()


@pytest.mark.parametrize("partial_arguments", [False, True])
def test_real_sdk_cutoff_then_complete_writes_once(tmp_path, monkeypatch, partial_arguments):
    from app.agent.bootstrap import build_agent_runtime
    from app.conversation.orchestrator import ConversationService
    from app.conversation.store import ConversationStore
    from app.security.host_access import HostAccessPolicy
    from app.settings.agent import AgentFeatureConfig
    from tests.test_openai_phase1 import response
    from tests.test_openai_tools import scripted_sdk, function
    app, project = tmp_path/"application", tmp_path/"site"
    app.mkdir(); project.mkdir()
    policy = HostAccessPolicy.full_local(application_root=app, user_home=tmp_path, acknowledged=True)
    payloads = []
    engine, client, bodies, _ = scripted_sdk(monkeypatch, payloads)
    runtime = build_agent_runtime(engine, config=AgentFeatureConfig(filesystem_stat_enabled=True, filesystem_read_text_enabled=True,
        filesystem_write_text_enabled=True, full_local_read_enabled=True),
        portable_root=app, state_directory=app/"state", host_access_policy=policy)
    definitions = {d.name: d for d in runtime.registry.model_definitions()}
    def write(name, text, identity, **extra):
        return response(id="resp_"+identity, output=[function(definitions["filesystem.write_text"],
            {"path": str(project/name), "text": text, "reversal_reason": None, "repair_diagnosis": None},
            call_id=identity)], **extra)
    contents = {"index.html": '<link rel="stylesheet" href="style.css"><script src="app.js"></script>',
                "style.css": "body { color: white; background: black; }",
                "app.js": "// " + "longer than the temporary recovery limit " * 35 + "\nconsole.log('ready');"}
    payloads.extend([write("index.html", contents["index.html"], "html"),
        write("style.css", "DISCARDED CSS", "cutoff", status="incomplete",
              incomplete_details={"reason": "max_output_tokens"}),
        write("style.css", contents["style.css"], "css"), write("app.js", contents["app.js"], "js"),
        response("All three files were saved.", id="resp_done")])
    payloads[1]["usage"] = {"input_tokens": 10694, "output_tokens": 4210, "total_tokens": 14904}
    if partial_arguments:
        payloads[1]["output"][0].update(arguments='{"path": "DISCARDED CSS', status="in_progress")
    service = ConversationService(engine, ConversationStore(app/"state"/"history.json"),
        agent_runtime=runtime, portable_root=app, allowed_read_roots=(project,), host_access_policy=policy)
    approvals = []
    def approve(record):
        approvals.append(record)
        if record.resource.endswith("style.css"):
            assert not (project/"style.css").exists()
            assert record.approval_preview == contents["style.css"]
        runtime.resolve_approval(record.approval_id, True)
    service.set_approval_requester(approve)
    try:
        assert service.run("Create the HTML, CSS and script files for the requested website.") == "All three files were saved."
        result = service._turn_result
        assert result.output_repairs == 1 and len(approvals) == len(result.settled_calls) == 3
        assert {name: (project/name).read_text() for name in contents} == contents
        assert "DISCARDED CSS" not in json.dumps(bodies[2]["input"])
        assert len(bodies) == 5 and len([i for i in bodies[2]["input"] if i.get("type") == "function_call_output"]) == 1
        assert not bodies[2]["parallel_tool_calls"] and bodies[3]["parallel_tool_calls"]
        assert "one smaller complete operation" not in json.dumps(bodies[3]["input"])
        assert [m.request_metrics.terminal_reason for m in result.completion_history] == ["none", "output_limit", "none", "none", "none"]
        assert result.completion_history[1].usage.total_tokens == 14904
        assert len({b["max_output_tokens"] for b in bodies}) == 1
        restored = ConversationStore(service.store.path).turns()[0]
        # History derives its own goal evidence and stores receipts beside the outcome.
        assert restored.outcome.model_dump(exclude={"goal", "settled_calls"}) == result.model_dump(exclude={"goal", "settled_calls"})
        assert tuple(restored.settled_calls) == result.settled_calls
    finally:
        service.shutdown()
    assert client.is_closed()
