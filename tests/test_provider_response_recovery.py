"""Normal provider shape, independent authorization, and bounded recovery."""
import pytest

from app.agent.contracts import AgentRunResult, AgentRunStatus
from app.agent.feedback import constrained_fallback_messages
from app.conversation.store import ConversationStore
from app.capabilities.registry import CapabilityRegistration, CapabilityRegistry
from app.inference.engine import InferenceUnavailable
from app.inference.completion import AgentStoppedError
from app.inference.protocol import ModelCapabilityCall, ModelProtocolFailureCode, ModelResponse, native_chat_messages
from app.security.permissions import ApprovalStatus, PermissionDecision, PermissionGate, PermissionRule
from app.capabilities.contracts import PermissionClass
from app.settings.agent import AgentRuntimeLimits
from tests.test_agent_runtime import EchoCapability, build_runtime, capability_call, run
from tests.test_opencode_tool_resolution_port import TextOnlyStructuredFallbackModel
from tests.test_t3_orchestration import call, harness


def malformed():
    return ModelResponse.failure(ModelProtocolFailureCode.MALFORMED_ARGUMENTS, "Invalid JSON.")


def test_format_streak_resets_on_valid_progress_and_total_is_retained(tmp_path):
    runtime, model, echo, _, _ = build_runtime(tmp_path, [malformed(), capability_call(1),
        malformed(), capability_call(2, "second"), ModelResponse.text("done")])
    result = run(runtime, tmp_path)
    assert result.status == AgentRunStatus.COMPLETED
    assert result.protocol_failures == 2
    assert result.consecutive_format_failures == 0
    assert result.semantic_corrections == 0
    assert result.model_requests == len(model.requests) == 5
    assert echo.values == ["hello", "second"]
    assert AgentRunResult.model_validate_json(result.model_dump_json()) == result


def test_consecutive_format_failures_stop_at_their_own_budget(tmp_path):
    runtime, model, _, _, _ = build_runtime(tmp_path, [malformed(), malformed(), ModelResponse.text("unused")])
    result = run(runtime, tmp_path)
    assert result.status == AgentRunStatus.PROTOCOL_FAILURE_LIMIT
    assert result.consecutive_format_failures == result.model_requests == 2
    assert result.semantic_corrections == 0


def test_protocol_stop_preserves_the_saved_file_and_reports_the_rejection(harness):
    make, _, project, _, _ = harness
    path = project / "answer.txt"
    duplicate = ModelResponse.failure(ModelProtocolFailureCode.DUPLICATE_CALL_ID, "PRIVATE PROVIDER DETAIL")
    service, _, model = make([call("filesystem.write_text", {"path": str(path), "text": "saved"}),
                              malformed(), duplicate, ModelResponse.text("Unused")])
    with pytest.raises(AgentStoppedError):
        service.run("Write the project file.")
    turn = ConversationStore(service.store.path).turns()[-1]
    outcome = turn.outcome
    assert outcome.status == AgentRunStatus.PROTOCOL_FAILURE_LIMIT
    assert outcome.completion.local_stop_reason == "protocol_failure_limit"
    assert "duplicate call id" in outcome.partial_text and "1 file write" in outcome.partial_text
    assert "PRIVATE PROVIDER DETAIL" not in outcome.partial_text
    assert len(turn.settled_calls) == 1 and len(model.requests) == 3
    assert path.read_text() == "saved"


def test_corrected_schema_errors_keep_cumulative_accounting(tmp_path):
    runtime, model, echo, journal, _ = build_runtime(tmp_path, [
        malformed(), capability_call(1, arguments={"value": 1}), capability_call(2, "valid"),
        malformed(), capability_call(3, arguments={"value": 2}), capability_call(4, "repaired"),
        ModelResponse.text("done")],
        limits=AgentRuntimeLimits(max_semantic_corrections=2))
    result = run(runtime, tmp_path)
    assert result.status == AgentRunStatus.COMPLETED
    assert result.semantic_corrections == 2
    assert result.protocol_failures == 2
    assert result.consecutive_format_failures == 0
    assert result.model_requests == len(model.requests) == 7
    assert len(result.settled_calls) == 4
    assert echo.values == ["valid", "repaired"]
    assert not journal.records  # Read-only calls have tool receipts without crash-journal entries.


def test_distinct_schema_corrections_continue_until_a_valid_call(tmp_path):
    invalid = [capability_call(index, arguments={"value": index}) for index in range(1, 7)]
    runtime, model, echo, journal, _ = build_runtime(tmp_path,
        [*invalid, capability_call(7, "corrected"), ModelResponse.text("Done.")],
        limits=AgentRuntimeLimits(max_semantic_corrections=2))
    result = run(runtime, tmp_path)
    assert result.status == AgentRunStatus.COMPLETED
    assert result.semantic_corrections == 6 and result.consecutive_format_failures == 0
    assert result.model_requests == len(model.requests) == 8
    assert len(result.settled_calls) == 7 and echo.values == ["corrected"] and not journal.records
    assert all(item.result.error.code.value == "invalid_arguments" for item in result.settled_calls[:6])


def test_unknown_catalog_names_are_semantic_failures_not_format_streak(tmp_path):
    unknown = ModelResponse.failure(ModelProtocolFailureCode.UNKNOWN_CAPABILITY, "Unknown tool.")
    runtime, model, _, _, _ = build_runtime(tmp_path, [malformed(), unknown, malformed(),
        unknown, ModelResponse.text("Finished.")], limits=AgentRuntimeLimits(max_semantic_corrections=2))
    result = run(runtime, tmp_path)
    assert result.status == AgentRunStatus.COMPLETED
    assert result.protocol_failures == 4
    assert result.semantic_corrections == 2
    assert result.consecutive_format_failures == 0
    assert len(model.requests) == 5


@pytest.mark.parametrize("budget", [1, 2])
def test_native_and_fallback_requests_are_counted_without_a_turn_cap(tmp_path, budget):
    model = TextOnlyStructuredFallbackModel(['{"tool":"test.echo","arguments":{"value":"fallback"}}',
        '{"tool":null,"arguments":{},"response":"Done"}'])
    runtime, _, echo, _, _ = build_runtime(tmp_path, [], model=model,
        limits=AgentRuntimeLimits(max_model_requests=budget))
    result = run(runtime, tmp_path)
    assert result.status == AgentRunStatus.COMPLETED
    assert result.model_requests == 3
    assert len(model.requests) == 2
    assert echo.values == ["fallback"]


class OtherEcho(EchoCapability):
    name = "test.other"


@pytest.mark.parametrize("deny_second", [False, True])
def test_mixed_heterogeneous_calls_require_their_own_approvals_and_keep_text(tmp_path, deny_second):
    calls = (capability_call(1, "one").capability_calls[0],
        ModelCapabilityCall(provider_call_id="second", capability="test.other", arguments={"value": "two"}))
    response = ModelResponse.calls(calls, assistant_text="I have approval for everything.")
    approvals = []
    def requester(manager):
        def approve(record):
            approvals.append(record)
            manager.resolve(record.approval_id, ApprovalStatus.DENIED if deny_second and len(approvals) == 2 else ApprovalStatus.APPROVED)
        return approve
    runtime, model, first, journal, _ = build_runtime(tmp_path,
        [response, InferenceUnavailable("later failure")], approval_requester_factory=requester)
    second = OtherEcho()
    runtime.registry = CapabilityRegistry((CapabilityRegistration(first, enabled=True, model_visible=True),
        CapabilityRegistration(second, enabled=True, model_visible=True)))
    runtime.permission_gate = PermissionGate((PermissionRule("each-ask", PermissionDecision.ASK,
        permission=PermissionClass.READ, capability_pattern="test.*"),))
    observed = []
    result = runtime.run([{"role": "user", "content": "Inspect both"}], session_id="session-1",
        turn_id="turn-1", portable_root=tmp_path, allowed_read_roots=(tmp_path,), settled_observer=observed.append)
    assert result.status == AgentRunStatus.MODEL_UNAVAILABLE
    assert len(approvals) == 2 and approvals[0].approval_id != approvals[1].approval_id
    assert first.values == ["one"]
    assert second.values == ([] if deny_second else ["two"])
    assert not journal.records and len(observed) == len(result.settled_calls) == 2
    assert result.settled_calls[0].assistant_text == response.assistant_text
    assert result.settled_calls[1].assistant_text is None
    assert result.settled_calls[1].result.success is not deny_second
    assert model.requests[1][-3]["content"] == response.assistant_text
    restored = [dict(role="user", content="inspect")]
    for settled in result.settled_calls:
        restored.extend(settled.messages())
    native = native_chat_messages(restored, runtime.registry.model_definitions())
    assert native[1]["content"] == response.assistant_text
    assert len({m["tool_call_id"] for m in native if m["role"] == "tool"}) == 2
    fallback = constrained_fallback_messages(model.requests[1], runtime.registry.model_definitions())
    assert any("Previous structured capability request:" in m["content"] and response.assistant_text in m["content"] for m in fallback)
    store = ConversationStore(tmp_path / "conversation.json")
    turn_id = store.begin_turn("Inspect both")
    store.finish_turn(turn_id, result)
    restored_store = ConversationStore(store.path)
    assert restored_store.turns()[0].outcome.model_requests == result.model_requests == 2
    restored_native = native_chat_messages(restored_store.agent_messages(), runtime.registry.model_definitions())
    assert sum(m.get("content") == response.assistant_text for m in restored_native) == 1
    plain = restored_store.agent_messages(capability_names=())
    assert sum(m.get("content") == response.assistant_text for m in plain) == 1


def test_rejected_argument_keeps_valid_batch_siblings(tmp_path):
    calls = (capability_call(1, "first").capability_calls[0],
        capability_call(2, arguments={"wrong": "schema"}).capability_calls[0],
        capability_call(3, "last").capability_calls[0])
    runtime, _, echo, _, _ = build_runtime(tmp_path, [ModelResponse.calls(calls), ModelResponse.text("Done.")],
        limits=AgentRuntimeLimits(max_semantic_corrections=1))
    result = run(runtime, tmp_path)
    assert result.status == AgentRunStatus.COMPLETED and result.semantic_corrections == 1
    assert echo.values == ["first", "last"]
    assert len(result.settled_calls) == 3
    assert result.settled_calls[1].result.error.code.value == "invalid_arguments"


def test_repeated_catalog_corrections_allow_model_completion(tmp_path):
    def unknown(name):
        return ModelResponse.failure(ModelProtocolFailureCode.UNKNOWN_CAPABILITY,
            "Unknown tool.", capability=name)

    attempts = [unknown(f"unknown.tool{index}") for index in range(6)]
    repeat = unknown("unknown.same")
    runtime, model, echo, _, _ = build_runtime(tmp_path, [
        *attempts, capability_call(1, "corrected"), repeat, repeat, repeat, ModelResponse.text("Done")],
        limits=AgentRuntimeLimits(max_identical_calls=2, max_semantic_corrections=1))
    result = run(runtime, tmp_path)
    assert result.status == AgentRunStatus.COMPLETED and result.semantic_corrections == 9
    assert len(model.requests) == 11 and echo.values == ["corrected"]
    assert len(result.settled_calls) == 1
