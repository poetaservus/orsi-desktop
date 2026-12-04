from __future__ import annotations

from copy import deepcopy
import json
from itertools import count
from pathlib import Path
from threading import Event, Timer

import pytest
from pydantic import BaseModel, ConfigDict

from app.agent.runtime import (
    AgentRunStatus,
    AgentRuntime,
    AgentRuntimeLimits,
)
from app.capabilities.contracts import (
    Capability,
    ExecutionIsolation,
    PermissionClass,
)
from app.execution.audit import (
    CallLifecycleState,
    CapabilityCrashJournal,
    JournaledCapabilityExecutor,
)
from app.execution.executor import CapabilityExecutor
from app.security.permissions import (
    ApprovalManager,
    ApprovalStatus,
    PermissionDecision,
    PermissionGate,
    PermissionRule,
)
from app.capabilities.registry import CapabilityRegistration, CapabilityRegistry
from app.inference.engine import InferenceEngine, InferenceUnavailable
from app.inference.protocol import (
    ModelCapabilityCall,
    ModelProtocolFailureCode,
    ModelResponse,
)
from app.runtime.cancellation import CancellationSource


class EchoArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    value: str


class EchoCapability(Capability[EchoArguments]):
    name = "test.echo"
    description = "Echo one bounded test value."
    arguments_model = EchoArguments
    permission = PermissionClass.READ
    timeout_seconds = 1.0
    execution_isolation = ExecutionIsolation.IN_PROCESS_COOPERATIVE

    def __init__(self):
        self.values: list[str] = []

    def execute(self, arguments, context):
        context.cancellation.raise_if_cancelled()
        self.values.append(arguments.value)
        return {"echo": arguments.value}


class BatchEchoCapability(EchoCapability):
    max_calls_per_batch = 3


class CancellingBatchEchoCapability(BatchEchoCapability):
    def __init__(self, source: CancellationSource):
        super().__init__()
        self.source = source

    def execute(self, arguments, context):
        result = super().execute(arguments, context)
        self.source.cancel("stop batch")
        return result


class BlockingCapability(EchoCapability):
    def __init__(self):
        super().__init__()
        self.started = Event()

    def execute(self, arguments, context):
        self.started.set()
        while True:
            context.cancellation.raise_if_cancelled()
            context.cancellation.wait(0.005)


class LargeOutputCapability(EchoCapability):
    def execute(self, arguments, context):
        context.cancellation.raise_if_cancelled()
        self.values.append(arguments.value)
        return {"content": "x" * 2_000}


class ScriptedModel(InferenceEngine):
    def __init__(self, responses, *, auto_review=True):
        self.responses = list(responses)
        self.auto_review = auto_review
        self.requests: list[list[dict]] = []
        self.definitions = []
        self.before_request = {}

    def respond(self, messages):
        raise AssertionError("AgentRuntime must use the structured model boundary.")

    def set_request_cancellation(self, token=None):
        self.cancellation = token

    def cancel_current_request(self):
        pass

    def respond_with_capabilities(self, messages, capabilities):
        index = len(self.requests)
        callback = self.before_request.get(index)
        if callback is not None:
            callback(messages, capabilities)
        self.requests.append(deepcopy(messages))
        self.definitions.append(tuple(capabilities))
        if self.auto_review:
            from tests.fixtures.completion_reviews import ready_review_for
            review = ready_review_for(messages)
            if review is not None:
                return review
        if not self.responses:
            raise AssertionError("The fake model response script was exhausted.")
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


class TinyContextScriptedModel(ScriptedModel):
    context_length = 512
    max_response_tokens = 64

    @staticmethod
    def count_message_tokens(messages):
        return sum(len(message["content"]) for message in messages)


class BlockingModel(InferenceEngine):
    def __init__(self):
        self.started = Event()
        self.release = Event()
        self.cancelled = Event()

    def respond(self, messages):
        raise AssertionError("AgentRuntime must use the structured model boundary.")

    def respond_with_capabilities(self, messages, capabilities):
        self.started.set()
        self.release.wait(2.0)
        return ModelResponse.text("late model response")

    def cancel_current_request(self):
        self.cancelled.set()


class ConversationUnavailableModel(InferenceEngine):
    def respond(self, messages):
        raise InferenceUnavailable("Cloud inference could not connect.")

    def respond_with_capabilities(self, messages, capabilities):
        raise AssertionError("Conversation runs must not use the structured model boundary.")


def capability_call(index: int, value: str = "hello", *, arguments=None):
    return ModelResponse.calls(
        (
            ModelCapabilityCall(
                provider_call_id=f"provider-call-{index}",
                capability="test.echo",
                arguments={"value": value} if arguments is None else arguments,
            ),
        )
    )


def build_runtime(
    tmp_path: Path,
    responses,
    *,
    capability=None,
    decision: PermissionDecision = PermissionDecision.ALLOW,
    limits: AgentRuntimeLimits | None = None,
    approval_requester_factory=None,
    model=None,
):
    implementation = capability or EchoCapability()
    scripted = model or ScriptedModel(responses)
    registry = CapabilityRegistry(
        (
            CapabilityRegistration(
                implementation,
                enabled=True,
                model_visible=True,
            ),
        )
    )
    gate = PermissionGate(
        (
            PermissionRule(
                "runtime-test-rule",
                decision,
                permission=PermissionClass.READ,
                capability_pattern="test.echo",
            ),
        )
    )
    manager_ids = count(1)
    manager = ApprovalManager(
        id_factory=lambda: f"approval-{next(manager_ids)}"
    )
    journal = CapabilityCrashJournal(tmp_path / "agent-journal.json")
    executor = JournaledCapabilityExecutor(CapabilityExecutor(), journal)
    requester = (
        approval_requester_factory(manager)
        if approval_requester_factory is not None
        else None
    )
    call_ids = count(1)
    runtime = AgentRuntime(
        model=scripted,
        registry=registry,
        permission_gate=gate,
        approval_manager=manager,
        executor=executor,
        limits=limits,
        call_id_factory=lambda: f"internal-call-{next(call_ids)}",
        approval_requester=requester,
    )
    return runtime, scripted, implementation, journal, manager


def run(runtime, tmp_path: Path, *, cancellation=None):
    return runtime.run(
        [{"role": "user", "content": "Run the bounded scenario."}],
        session_id="session-1",
        turn_id="turn-1",
        portable_root=tmp_path,
        allowed_read_roots=(tmp_path,),
        cancellation=cancellation,
    )


@pytest.mark.parametrize("call_count", [0, 1, 2, 5])
def test_zero_one_two_and_five_call_scenarios_complete_sequentially(
    tmp_path: Path,
    call_count: int,
):
    responses = [
        capability_call(index + 1, f"value-{index + 1}")
        for index in range(call_count)
    ]
    responses.append(ModelResponse.text(f"completed {call_count}"))
    runtime, model, capability, journal, _ = build_runtime(tmp_path, responses)

    result = run(runtime, tmp_path)

    assert result.status == AgentRunStatus.COMPLETED
    assert result.assistant_text == f"completed {call_count}"
    assert result.steps == call_count + 1
    assert result.capability_calls == call_count
    assert capability.values == [f"value-{index + 1}" for index in range(call_count)]
    assert len(model.requests) == call_count + 1
    assert len(journal.records) == call_count
    assert all(record.state == CallLifecycleState.COMPLETED for record in journal.records)


def test_structured_result_is_persisted_and_appended_before_model_continuation(
    tmp_path: Path,
):
    runtime, model, _, journal, _ = build_runtime(
        tmp_path,
        [capability_call(1), ModelResponse.text("done")],
    )

    def verify_before_second_request(messages, definitions):
        del definitions
        assert journal.get("internal-call-1").state == CallLifecycleState.COMPLETED
        assert messages[-2]["role"] == "assistant"
        assert messages[-2]["capability_calls"][0]["provider_call_id"] == (
            "provider-call-1"
        )
        assert messages[-1]["role"] == "capability"
        assert messages[-1]["provider_call_id"] == "provider-call-1"
        assert messages[-1]["result"]["call_id"] == "internal-call-1"
        assert messages[-1]["result"]["output"] == {"echo": "hello"}

    model.before_request[1] = verify_before_second_request

    result = run(runtime, tmp_path)

    assert result.status == AgentRunStatus.COMPLETED


def test_required_calls_default_to_one_shot_without_model_continuation(tmp_path: Path):
    call = ModelCapabilityCall(
        provider_call_id="required-provider-1",
        capability="test.echo",
        arguments={"value": "seeded"},
    )
    runtime, model, capability, journal, _ = build_runtime(tmp_path, [])

    result = runtime.run(
        [{"role": "user", "content": "Run the required call."}],
        session_id="session-1",
        turn_id="turn-1",
        portable_root=tmp_path,
        allowed_read_roots=(tmp_path,),
        required_calls=(call,),
    )

    assert result.status == AgentRunStatus.COMPLETED
    assert result.assistant_text == "The requested capability calls completed."
    assert model.requests == []
    assert capability.values == ["seeded"]
    assert journal.get("internal-call-1").state == CallLifecycleState.COMPLETED


def test_required_calls_can_seed_model_continuation(tmp_path: Path):
    call = ModelCapabilityCall(
        provider_call_id="required-provider-1",
        capability="test.echo",
        arguments={"value": "seeded"},
    )
    runtime, model, capability, journal, _ = build_runtime(
        tmp_path,
        [ModelResponse.text("continued from seeded result")],
    )

    result = runtime.run(
        [{"role": "user", "content": "Run the required call, then answer."}],
        session_id="session-1",
        turn_id="turn-1",
        portable_root=tmp_path,
        allowed_read_roots=(tmp_path,),
        required_calls=(call,),
        continue_after_required_calls=True,
    )

    assert result.status == AgentRunStatus.COMPLETED
    assert result.assistant_text == "continued from seeded result"
    assert result.steps == 2
    assert capability.values == ["seeded"]
    assert len(model.requests) == 1
    assert model.requests[0][-2]["role"] == "assistant"
    assert model.requests[0][-2]["capability_calls"][0]["provider_call_id"] == (
        "required-provider-1"
    )
    assert model.requests[0][-1]["role"] == "capability"
    assert model.requests[0][-1]["result"]["output"] == {"echo": "seeded"}
    assert journal.get("internal-call-1").state == CallLifecycleState.COMPLETED


def test_model_unavailable_preserves_provider_detail(tmp_path: Path):
    runtime, _model, _capability, journal, _ = build_runtime(
        tmp_path,
        [InferenceUnavailable("Cloud inference could not connect.")],
    )

    result = run(runtime, tmp_path)

    assert result.status == AgentRunStatus.MODEL_UNAVAILABLE
    assert result.message == (
        "The selected model provider is unavailable: "
        "Cloud inference could not connect."
    )
    assert journal.records == ()


def test_conversation_model_unavailable_preserves_provider_detail(tmp_path: Path):
    runtime, _model, _capability, _journal, _ = build_runtime(
        tmp_path,
        [],
        model=ConversationUnavailableModel(),
    )

    result = runtime.run_conversation(
        [{"role": "user", "content": "hello"}],
    )

    assert result.status == AgentRunStatus.MODEL_UNAVAILABLE
    assert result.message == (
        "The selected model provider is unavailable: "
        "Cloud inference could not connect."
    )


def test_invalid_arguments_return_to_model_without_execution_or_journaling(
    tmp_path: Path,
):
    runtime, model, capability, journal, _ = build_runtime(
        tmp_path,
        [
            capability_call(1, arguments={"wrong": "private-marker"}),
            ModelResponse.text("The arguments were invalid."),
        ],
    )

    result = run(runtime, tmp_path)

    assert result.status == AgentRunStatus.COMPLETED
    assert capability.values == []
    assert journal.records == ()
    failure = model.requests[1][-1]["result"]
    assert failure["error"]["code"] == "invalid_arguments"
    assert "private-marker" not in json_text(failure)


def test_denied_call_is_journaled_and_returned_to_model_without_execution(
    tmp_path: Path,
):
    runtime, model, capability, journal, _ = build_runtime(
        tmp_path,
        [capability_call(1), ModelResponse.text("Permission was denied.")],
        decision=PermissionDecision.DENY,
    )

    result = run(runtime, tmp_path)

    assert result.status == AgentRunStatus.COMPLETED
    assert capability.values == []
    assert journal.records[0].state == CallLifecycleState.DENIED
    assert model.requests[1][-1]["result"]["error"]["code"] == "permission_denied"


def test_ask_without_an_approval_surface_stops_in_durable_waiting_state(
    tmp_path: Path,
):
    runtime, _, capability, journal, _ = build_runtime(
        tmp_path,
        [capability_call(1)],
        decision=PermissionDecision.ASK,
    )

    result = run(runtime, tmp_path)

    assert result.status == AgentRunStatus.APPROVAL_REQUIRED
    assert capability.values == []
    assert journal.records[0].state == CallLifecycleState.AWAITING_APPROVAL


def test_approved_ask_call_executes_once_and_completes(tmp_path: Path):
    def requester(manager):
        return lambda record: manager.resolve(
            record.approval_id,
            ApprovalStatus.APPROVED,
        )

    runtime, _, capability, journal, _ = build_runtime(
        tmp_path,
        [capability_call(1), ModelResponse.text("Approved and complete.")],
        decision=PermissionDecision.ASK,
        approval_requester_factory=requester,
    )

    result = run(runtime, tmp_path)

    assert result.status == AgentRunStatus.COMPLETED
    assert capability.values == ["hello"]
    assert journal.records[0].state == CallLifecycleState.COMPLETED


def test_cancellation_covers_approval_waiting_and_persists_terminal_state(
    tmp_path: Path,
):
    runtime, _, capability, journal, _ = build_runtime(
        tmp_path,
        [capability_call(1)],
        decision=PermissionDecision.ASK,
        approval_requester_factory=lambda manager: lambda record: None,
    )
    cancellation = CancellationSource()
    timer = Timer(0.03, cancellation.cancel)
    timer.daemon = True
    timer.start()

    result = run(runtime, tmp_path, cancellation=cancellation.token)
    timer.cancel()

    assert result.status == AgentRunStatus.CANCELLED
    assert capability.values == []
    assert journal.records[0].state == CallLifecycleState.CANCELLED


def test_fresh_identical_calls_each_execute(tmp_path: Path):
    runtime, model, capability, journal, _ = build_runtime(
        tmp_path,
        [
            capability_call(1),
            capability_call(2),
            capability_call(3),
            ModelResponse.text("Done"),
        ],
    )

    result = run(runtime, tmp_path)

    assert result.status == AgentRunStatus.COMPLETED
    assert result.steps == 4
    assert result.capability_calls == 3
    assert capability.values == ["hello", "hello", "hello"]
    assert len(model.requests) == 4
    assert not journal.records


def test_provider_call_id_reuse_in_a_later_message_has_a_distinct_identity(tmp_path: Path):
    duplicate = ModelResponse.calls(
        (
            ModelCapabilityCall(
                provider_call_id="provider-call-1",
                capability="test.echo",
                arguments={"value": "changed"},
            ),
        )
    )
    runtime, model, capability, _, _ = build_runtime(
        tmp_path,
        [capability_call(1), duplicate, ModelResponse.text("recovered")],
    )

    result = run(runtime, tmp_path)

    assert result.status == AgentRunStatus.COMPLETED
    assert result.protocol_failures == 0
    assert capability.values == ["hello", "changed"]
    assert len(result.settled_calls) == 2
    assert result.settled_calls[0].provider_message_id != result.settled_calls[1].provider_message_id
    from app.inference.protocol import native_chat_messages
    native = native_chat_messages(model.requests[2], model.definitions[2])
    ids = [message["tool_call_id"] for message in native if message["role"] == "tool"]
    assert len(ids) == len(set(ids)) == 2


def test_protocol_failure_can_recover_but_repeated_failures_stop(tmp_path: Path):
    malformed = ModelResponse.failure(
        ModelProtocolFailureCode.MALFORMED_ARGUMENTS,
        "Malformed arguments.",
    )
    recovered, recovered_model, _, _, _ = build_runtime(
        tmp_path / "recovered",
        [malformed, ModelResponse.text("recovered")],
    )

    recovered_result = run(recovered, tmp_path / "recovered")

    assert recovered_result.status == AgentRunStatus.COMPLETED
    assert recovered_result.protocol_failures == 1
    assert "malformed_arguments" in recovered_model.requests[1][-1]["content"]

    stopped, _, _, _, _ = build_runtime(
        tmp_path / "stopped",
        [malformed, malformed],
    )
    stopped_result = run(stopped, tmp_path / "stopped")

    assert stopped_result.status == AgentRunStatus.PROTOCOL_FAILURE_LIMIT
    assert stopped_result.steps == 2


def test_truncated_structured_output_stops_without_a_pointless_retry(tmp_path: Path):
    truncated = ModelResponse.failure(
        ModelProtocolFailureCode.OUTPUT_TRUNCATED,
        "The structured response was cut off.",
    )
    runtime, model, capability, journal, _ = build_runtime(
        tmp_path,
        [truncated, capability_call(1)],
    )

    result = run(runtime, tmp_path)

    assert result.status == AgentRunStatus.INCOMPLETE
    assert result.steps == 1
    assert result.protocol_failures == 1
    assert "cut off" in result.message
    assert "No tool call was dispatched from this response" in result.message
    assert len(model.requests) == 1
    assert capability.values == []
    assert journal.records == ()


def test_mixed_response_feedback_preserves_strict_sequential_continuation(
    tmp_path: Path,
):
    mixed = ModelResponse.failure(
        ModelProtocolFailureCode.MIXED_RESPONSE,
        "Mixed assistant text and capability calls.",
    )
    runtime, model, capability, journal, _ = build_runtime(
        tmp_path,
        [mixed, capability_call(1), ModelResponse.text("finished")],
    )

    result = run(runtime, tmp_path)

    assert result.status == AgentRunStatus.COMPLETED
    feedback = model.requests[1][-1]["content"]
    assert "No call from it was executed" in feedback
    assert "complete calls and optional assistant text" in feedback
    assert capability.values == ["hello"]
    assert len(journal.records) == 1


def test_multi_call_response_executes_sequentially_without_capability_opt_in(
    tmp_path: Path,
):
    multi_call = ModelResponse.calls(
        (
            ModelCapabilityCall(
                provider_call_id="provider-call-1",
                capability="test.echo",
                arguments={"value": "one"},
            ),
            ModelCapabilityCall(
                provider_call_id="provider-call-2",
                capability="test.echo",
                arguments={"value": "two"},
            ),
        )
    )
    runtime, model, capability, journal, _ = build_runtime(
        tmp_path,
        [multi_call, ModelResponse.text("recovered")],
    )

    result = run(runtime, tmp_path)

    assert result.status == AgentRunStatus.COMPLETED
    assert result.protocol_failures == 0
    assert capability.values == ["one", "two"]
    assert len(journal.records) == 2
    assert [item["role"] for item in model.requests[1][-3:]] == ["assistant", "capability", "capability"]


def test_opted_in_call_batch_executes_and_journals_each_call_sequentially(
    tmp_path: Path,
):
    calls = tuple(
        ModelCapabilityCall(
            provider_call_id=f"provider-batch-{index}",
            capability="test.echo",
            arguments={"value": value},
        )
        for index, value in enumerate(("one", "two", "three"), start=1)
    )
    runtime, model, capability, journal, _ = build_runtime(
        tmp_path,
        [ModelResponse.calls(calls), ModelResponse.text("finished")],
        capability=BatchEchoCapability(),
    )

    result = run(runtime, tmp_path)

    assert result.status == AgentRunStatus.COMPLETED
    assert result.capability_calls == 3
    assert capability.values == ["one", "two", "three"]
    assert len(journal.records) == 3
    assert all(record.state == CallLifecycleState.COMPLETED for record in journal.records)
    continuation = model.requests[1]
    assert continuation[-4]["role"] == "assistant"
    assert len(continuation[-4]["capability_calls"]) == 3
    assert [message["role"] for message in continuation[-3:]] == [
        "capability",
        "capability",
        "capability",
    ]


def test_valid_batch_can_exceed_former_total_call_limit(tmp_path: Path):
    calls = tuple(
        ModelCapabilityCall(
            provider_call_id=f"provider-bounded-{index}",
            capability="test.echo",
            arguments={"value": str(index)},
        )
        for index in range(3)
    )
    runtime, model, capability, journal, _ = build_runtime(
        tmp_path,
        [ModelResponse.calls(calls), ModelResponse.text("recovered")],
        capability=BatchEchoCapability(),
        limits=AgentRuntimeLimits(max_capability_calls=2),
    )

    result = run(runtime, tmp_path)

    assert result.status == AgentRunStatus.COMPLETED
    assert result.capability_calls == 3
    assert len(model.requests) == 2
    assert capability.values == ["0", "1", "2"]
    assert journal.records == ()


def test_equal_arguments_with_distinct_call_ids_execute_in_one_batch(tmp_path: Path):
    calls = tuple(
        ModelCapabilityCall(
            provider_call_id=f"provider-duplicate-{index}",
            capability="test.echo",
            arguments={"value": "same"},
        )
        for index in range(2)
    )
    runtime, _model, capability, journal, _ = build_runtime(
        tmp_path,
        [ModelResponse.calls(calls), ModelResponse.text("Done")],
        capability=BatchEchoCapability(),
    )

    result = run(runtime, tmp_path)

    assert result.status == AgentRunStatus.COMPLETED
    assert result.capability_calls == 2
    assert capability.values == ["same", "same"]
    assert journal.records == ()


def test_call_batch_stops_sequentially_when_cancelled_after_first_call(tmp_path: Path):
    source = CancellationSource()
    calls = tuple(
        ModelCapabilityCall(
            provider_call_id=f"provider-cancel-{index}",
            capability="test.echo",
            arguments={"value": value},
        )
        for index, value in enumerate(("one", "two", "three"), start=1)
    )
    runtime, _model, capability, journal, _ = build_runtime(
        tmp_path,
        [ModelResponse.calls(calls)],
        capability=CancellingBatchEchoCapability(source),
    )

    result = runtime.run(
        [{"role": "user", "content": "Run the bounded batch."}],
        session_id="session-1",
        turn_id="turn-1",
        portable_root=tmp_path,
        allowed_read_roots=(tmp_path,),
        cancellation=source.token,
    )

    assert result.status == AgentRunStatus.CANCELLED
    assert capability.values == ["one"]
    assert len(journal.records) == 1
    assert journal.records[0].state == CallLifecycleState.CANCELLED


def test_former_step_limit_does_not_prevent_model_completion(tmp_path: Path):
    limits = AgentRuntimeLimits(max_steps=1)
    runtime, model, capability, _, _ = build_runtime(
        tmp_path,
        [capability_call(1), ModelResponse.text("Done")],
        limits=limits,
    )

    result = run(runtime, tmp_path)

    assert result.status == AgentRunStatus.COMPLETED
    assert capability.values == ["hello"]
    assert len(model.requests) == 2


def test_default_runtime_limits_do_not_put_a_short_deadline_over_the_session():
    limits = AgentRuntimeLimits()

    assert limits.overall_timeout_seconds is None
    assert limits.max_steps == 24
    assert limits.max_capability_calls == 32


def test_accumulated_structured_transcript_has_a_hard_size_limit(tmp_path: Path):
    capability = LargeOutputCapability()
    limits = AgentRuntimeLimits(max_transcript_bytes=1_024)
    runtime, _, _, journal, _ = build_runtime(
        tmp_path,
        [capability_call(1)],
        capability=capability,
        limits=limits,
    )

    result = run(runtime, tmp_path)

    assert result.status == AgentRunStatus.TRANSCRIPT_LIMIT
    assert capability.values == ["hello"]
    assert journal.records[0].state == CallLifecycleState.COMPLETED


def test_agent_refuses_a_continuation_that_exceeds_the_context_budget(tmp_path: Path):
    model = TinyContextScriptedModel(
        [capability_call(1), ModelResponse.text("must not be requested")]
    )
    runtime, _, capability, journal, _ = build_runtime(
        tmp_path,
        [],
        model=model,
        capability=LargeOutputCapability(),
    )

    result = run(runtime, tmp_path)

    assert result.status == AgentRunStatus.CONTEXT_LIMIT
    assert result.steps == 1
    assert len(model.requests) == 1
    assert capability.values == ["hello"]
    assert journal.records[0].state == CallLifecycleState.COMPLETED


def test_overall_timeout_stops_a_blocked_model_generation(tmp_path: Path):
    model = BlockingModel()
    limits = AgentRuntimeLimits(
        overall_timeout_seconds=0.03,
        poll_interval_seconds=0.005,
    )
    runtime, _, _, journal, _ = build_runtime(
        tmp_path,
        [],
        model=model,
        limits=limits,
    )

    result = run(runtime, tmp_path)
    model.release.set()

    assert result.status == AgentRunStatus.TIMED_OUT
    assert model.cancelled.is_set()
    assert journal.records == ()


def test_overall_timeout_cancels_blocked_capability_execution(tmp_path: Path):
    blocking = BlockingCapability()
    limits = AgentRuntimeLimits(
        overall_timeout_seconds=0.03,
        poll_interval_seconds=0.005,
    )
    runtime, _, _, journal, _ = build_runtime(
        tmp_path,
        [capability_call(1)],
        capability=blocking,
        limits=limits,
    )

    result = run(runtime, tmp_path)

    assert result.status == AgentRunStatus.TIMED_OUT
    assert blocking.started.is_set()
    assert journal.records[0].state == CallLifecycleState.CANCELLED


def test_cancellation_stops_blocked_generation_and_capability_execution(
    tmp_path: Path,
):
    model = BlockingModel()
    generation_runtime, _, _, _, _ = build_runtime(
        tmp_path / "generation",
        [],
        model=model,
    )
    generation_cancel = CancellationSource()
    generation_timer = Timer(0.03, generation_cancel.cancel)
    generation_timer.daemon = True
    generation_timer.start()

    generation_result = run(
        generation_runtime,
        tmp_path / "generation",
        cancellation=generation_cancel.token,
    )
    model.release.set()
    generation_timer.cancel()

    assert generation_result.status == AgentRunStatus.CANCELLED
    assert model.cancelled.is_set()

    capability_cancel = CancellationSource()
    blocking = BlockingCapability()
    capability_runtime, _, _, journal, _ = build_runtime(
        tmp_path / "capability",
        [capability_call(1)],
        capability=blocking,
    )
    capability_timer = Timer(0.03, capability_cancel.cancel)
    capability_timer.daemon = True
    capability_timer.start()

    capability_result = run(
        capability_runtime,
        tmp_path / "capability",
        cancellation=capability_cancel.token,
    )
    capability_timer.cancel()

    assert capability_result.status == AgentRunStatus.CANCELLED
    assert blocking.started.is_set()
    assert journal.records[0].state == CallLifecycleState.CANCELLED


def test_agent_runtime_is_connected_only_through_the_startup_feature_gate():
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "config" / "agent.json").read_text(encoding="utf-8"))
    startup = (root / "app" / "startup.py").read_text(encoding="utf-8")
    service = (root / "app" / "conversation" / "orchestrator.py").read_text(
        encoding="utf-8"
    )

    assert config == {
        "filesystem_stat_enabled": True,
        "filesystem_find_enabled": True,
        "filesystem_list_enabled": True,
        "filesystem_read_text_enabled": True,
        "filesystem_search_enabled": True,
        "filesystem_mkdir_enabled": True,
        "filesystem_write_text_enabled": True,
        "filesystem_edit_text_enabled": True,
        "filesystem_copy_enabled": True,
        "filesystem_move_enabled": True,
        "filesystem_trash_enabled": True,
        "application_launch_enabled": True,
        "project_verify_enabled": True,
        "project_inspect_enabled": True,
        "shell_run_enabled": True,
        "conversation_context_enabled": True,
        "context_recovery_enabled": True,
        "full_local_read_enabled": True,
        "runtime_limits": {
            "max_steps": 24,
            "cloud_max_steps": 128,
            "cloud_max_model_requests": 128,
            "cloud_max_capability_calls": 256,
            "max_capability_calls": 32,
            "max_identical_calls": 2,
            "max_protocol_failures": 2,
            "overall_timeout_seconds": None,
            "poll_interval_seconds": 0.01,
            "max_transcript_bytes": 4_194_304,
        },
    }
    assert "load_agent_feature_config" in startup
    assert "agent_config.filesystem_stat_enabled" in startup
    assert "build_agent_runtime" in startup
    assert "agent_runtime: AgentRuntime | None = None" in service


def json_text(value) -> str:
    import json

    return json.dumps(value, sort_keys=True)
