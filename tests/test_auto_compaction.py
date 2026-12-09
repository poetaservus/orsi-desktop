"""Opt-in task compaction through the real runtime, tools and durable stores."""
from copy import deepcopy
from dataclasses import replace
import json
from time import perf_counter

import pytest

from app.conversation.compaction import TaskCompactor, CompactionFailure, exchange_groups, trigger_reason
from app.conversation.context import calculate_context_budget
from app.conversation.orchestrator import ConversationService
from app.conversation.personality import get_personality
from app.conversation.store import ConversationStore
from app.agent.bootstrap import build_agent_runtime
from app.agent.contracts import AgentRunStatus
from app.inference.engine import InferenceEngine
from app.inference.completion import CompletionText, CompletionMetadata, TokenUsage
from app.inference.protocol import ModelResponse, ModelCapabilityCall, ModelProtocolFailureCode, native_chat_messages
from app.orchestration.provider_turn import ProviderTurn
from app.orchestration.store import RunStore, RunStateUnavailable, command_identity
from app.runtime.cancellation import CancellationSource
from app.security.host_access import HostAccessPolicy
from app.settings.agent import AgentFeatureConfig
from app.settings.compaction import CompactionConfig
from app.settings.personality import PersonalitySettings
from app.state.storage import JsonStore


def summary_value(**changes):
    value = dict(plan=["Continue the original ordered task."], completed_actions=[], verified_results=[],
        pending_actions=["Finish the remaining operations using the original objective and durable receipts."],
        decisions=["Preserve the requested order and original source files."], assumptions=[], errors=[],
        unresolved_questions=[], dependencies=["Read each source before writing its receipt."],
        resume_notes=["Do not repeat settled writes. Reread original evidence through conversation.read_turn when needed."])
    value.update(changes)
    return value


class Script(InferenceEngine):
    mode = "cloud"
    context_length = 5000
    max_response_tokens = 256
    active_model = "synthetic-a"

    def __init__(self, responses=(), *, summary=None):
        self.responses = iter(responses)
        self.requests, self.summaries = [], []
        self.summary = summary
        self.token = None

    def set_request_cancellation(self, token=None):
        self.token = token

    def cancel_current_request(self):
        pass

    def count_capability_schema_tokens(self, definitions):
        return 200

    def respond(self, messages):
        self.summaries.append(deepcopy(messages))
        if callable(self.summary):
            return self.summary(messages)
        if isinstance(self.summary, Exception):
            raise self.summary
        return CompletionText(self.summary if self.summary is not None else json.dumps(summary_value()),
            CompletionMetadata(usage=TokenUsage(input_tokens=250, output_tokens=150, cached_input_tokens=0)))

    def respond_with_capabilities(self, messages, definitions):
        native_chat_messages(messages, definitions, allow_attachments=True)
        assert calculate_context_budget(self, messages, reserved_tokens=200).fits
        self.requests.append(deepcopy(messages))
        value = next(self.responses)
        return value(messages) if callable(value) else value


def call(name, arguments, identity):
    return ModelResponse.calls((ModelCapabilityCall(provider_call_id=identity, capability=name, arguments=arguments),))


@pytest.fixture
def setup(tmp_path):
    application = tmp_path / "application"
    application.mkdir()
    project = tmp_path / "project"
    project.mkdir()
    policy = HostAccessPolicy.full_local(application_root=application, user_home=tmp_path, acknowledged=True)
    opened = []

    def make(responses=(), *, enabled=True, model=None, config=None, private_state=None):
        model = model or Script(responses)
        flags = AgentFeatureConfig(filesystem_stat_enabled=True, filesystem_read_text_enabled=True,
            filesystem_write_text_enabled=True, full_local_read_enabled=True,
            auto_compaction=config or CompactionConfig(enabled=enabled, soft_threshold=0.65,
                target_fraction=0.45, recent_tokens=200, summary_tokens=768))
        runtime = build_agent_runtime(model, config=flags, portable_root=application,
            state_directory=application / "state", host_access_policy=policy,
            **({"journal_path": private_state / "journal.json"} if private_state is not None else {}))
        runtime.set_tool_approval_required(False)
        opened.append(runtime)
        args = dict(session_id="synthetic-conversation", turn_id="turn-1", portable_root=application,
            allowed_read_roots=(project,), host_access_policy=policy)
        return runtime, model, args

    yield make, application, project, policy
    for runtime in opened:
        runtime.shutdown()


def pressured_messages(size=15000):
    return [{"role": "system", "content": "Preserve all constraints and exact authorization."},
        {"role": "user", "content": "Original objective: finish all ordered steps; preserve source files; never publish."},
        {"role": "assistant", "content": "Historical planning notes: " + "x" * size}]


@pytest.mark.parametrize("delta,expected", [(-1, None), (0, "soft_threshold"), (1, "soft_threshold")])
def test_usable_input_threshold_boundaries(delta, expected):
    model = Script()
    budget = calculate_context_budget(model, pressured_messages(10), reserved_tokens=200)
    usable = budget.model_context_limit - budget.requested_output_reserve - budget.safety_buffer
    used = int(usable * 0.5) + delta
    adjusted = replace(budget, conversation_tokens=budget.conversation_tokens + used - budget.request_input_tokens,
        total_estimated_request_tokens=used + budget.requested_output_reserve + budget.safety_buffer,
        remaining_tokens=max(0, usable - used))
    assert trigger_reason(adjusted, CompactionConfig(soft_threshold=0.5, target_fraction=0.3)) == expected


@pytest.mark.parametrize("enabled", [False, True])
def test_short_task_has_no_extra_provider_calls_or_checkpoint_writes(setup, enabled):
    make, _, _, _ = setup
    runtime, model, args = make([ModelResponse.text("Finished the short task.")], enabled=enabled)
    result = runtime.run([{"role": "user", "content": "A short synthetic task."}], **args)
    assert result.status == AgentRunStatus.COMPLETED
    assert len(model.requests) == result.inference_requests == 1 and not model.summaries
    store = runtime._run_store_factory(command_identity(args["session_id"], args["turn_id"]))
    store.begin(command_identity(args["session_id"], args["turn_id"]))
    assert store.record.continuation is None
    assert "continuation" not in store.store.load()


def test_pre_turn_checkpoint_preserves_incoming_input_and_chains_source(setup):
    make, _, _, _ = setup
    runtime, model, args = make([ModelResponse.text("Finished.")])
    original = pressured_messages()
    result = runtime.run(original, **args)
    assert result.status == AgentRunStatus.COMPLETED and result.context_compactions == 1
    assert len(model.summaries) == 1 and result.inference_requests == 2
    assert result.completion_history[0].request_phase == "context_compaction"
    assert original == pressured_messages()
    assert [m for m in model.requests[0] if m["role"] in {"system", "user"}][1:] == original[:2]
    store = runtime._run_store_factory(command_identity(args["session_id"], args["turn_id"]))
    store.begin(command_identity(args["session_id"], args["turn_id"]))
    checkpoint = store.record.continuation.checkpoints[0]
    assert checkpoint.phase == "pre_turn" and checkpoint.after_tokens < checkpoint.before_tokens
    assert result.last_compaction.created_at == checkpoint.created_at
    assert result.last_compaction.before_tokens == checkpoint.before_tokens
    assert result.last_compaction.after_tokens == checkpoint.after_tokens
    assert result.compaction_failures == 0
    assert store.record.result.last_compaction == result.last_compaction
    assert checkpoint.original_objective == original[1]["content"]



def test_inspection_pixels_never_enter_durable_compaction_or_recovery(setup):
    import base64
    from hashlib import sha256
    from types import SimpleNamespace

    from app.agent.inspection_images import inspection_image_message
    from app.capabilities.project_verification import ProjectInspectCapability
    from tests.test_attachment_processing import image_data

    make, application, _, _ = setup
    runtime, model, args = make([ModelResponse.text("Finished.")])
    model.count_image_message_tokens = lambda messages: sum(
        len(message["content"]) // 4 + 4 if isinstance(message.get("content"), str) else 160
        for message in messages)
    model.supports_local_image_inputs = True
    tool = ProjectInspectCapability(application / "state")
    pixels = image_data()
    image_id = "inspection:synthetic/screenshot.png"
    tool._inspection_images["synthetic"] = {image_id: pixels}
    screenshot = inspection_image_message(tool, SimpleNamespace(call_id="synthetic", output={
        "screenshot_path": image_id, "screenshot_sha256": sha256(pixels).hexdigest()}), model)
    assert screenshot["role"] == "user"
    result = runtime.run([*pressured_messages(), screenshot], **args)
    assert result.status == AgentRunStatus.COMPLETED and result.context_compactions == 1
    identity = command_identity(args["session_id"], args["turn_id"])
    store = runtime._run_store_factory(identity)
    store.begin(identity)
    persisted = store.record.continuation.model_dump_json()
    assert base64.b64encode(pixels).decode("ascii") not in persisted
    assert "data:image/png;base64" not in persisted
    assert "Inspection pixels were omitted" in persisted


@pytest.mark.parametrize("summary,category", [
    ("", "empty_summary"), ("{}", "malformed_summary"), ("not JSON", "malformed_summary"),
    (json.dumps(summary_value())[:-1] + ',"plan":[]}', "malformed_summary"),
    ("x" * 20000, "summary_limit"), (RuntimeError("PRIVATE provider body"), "provider_provider"),
    (json.dumps(summary_value(completed_actions=[{"text": "Invented success", "call_ids": ["not-real"]}])), "unanchored_claim"),
])
def test_failed_candidate_keeps_original_history_and_hard_limit_is_controlled(setup, caplog, summary, category):
    make, _, _, _ = setup
    model = Script([ModelResponse.text("Should not be called")], summary=summary)
    runtime, _, args = make(model=model)
    original = pressured_messages(30000)
    with caplog.at_level("INFO"):
        result = runtime.run(original, **args)
    assert result.status == AgentRunStatus.CONTEXT_LIMIT and not model.requests
    assert result.compaction_failures == 1
    assert len(model.summaries) == 1 and original == pressured_messages(30000)
    events = [item.orsi_compaction for item in caplog.records if hasattr(item, "orsi_compaction")]
    assert events[-1]["failure_category"] == category
    assert "PRIVATE" not in json.dumps(events) and "Original objective" not in json.dumps(events)


def operations(project, count=16):
    responses = []
    for index in range(count):
        source = project / f"source-{index}.txt"
        source.write_text(f"Synthetic evidence {index}.\n" + "e" * 3400, encoding="utf-8")
        reading = call("filesystem.read_text", {"path": str(source)}, f"read-{index}")
        # Realistic long-task commentary is attached to its tool exchange and
        # cannot be removed by deterministic result projection. The stress gate
        # therefore exercises semantic windows after the first-line projection.
        reading = reading.model_copy(update={"assistant_text": f"Reading ordered step {index}. " + "Task progress notes. " * 90})
        responses.extend((reading,
            call("filesystem.write_text", {"path": str(project / f"receipt-{index}.txt"), "text": f"verified step {index}"}, f"write-{index}")))
    responses.append(ModelResponse.text("Finished every ordered step and preserved all sources."))
    return responses


OBJECTIVE = "Read each numbered source and write its numbered receipt, in order. Preserve every source. Never publish or replay completed writes."


def assert_contexts(model, objective=OBJECTIVE):
    for messages in model.requests:
        assert any(m.get("role") == "user" and m.get("content") == objective for m in messages)
        exchange_groups(messages)
        assert calculate_context_budget(model, messages, reserved_tokens=200).fits
        for message in messages:
            if message.get("role") == "assistant" and isinstance(message.get("content"), str):
                if '"task_context_checkpoint":' in message["content"]:
                    value = json.loads(message["content"])
                    from hashlib import sha256
                    assert value["original_objective_sha256"] == sha256(objective.encode()).hexdigest()
                    assert value["summary"]["pending_actions"]


def test_multi_window_real_tools_finish_without_replaying_writes(setup):
    make, _, project, _ = setup
    responses = operations(project)
    runtime, model, args = make(responses)
    result = runtime.run([{"role": "user", "content": OBJECTIVE}], **args)
    assert result.status == AgentRunStatus.COMPLETED, result
    assert result.context_compactions >= 3, result.context_compactions
    assert len(model.summaries) == result.context_compactions
    assert result.capability_calls == 32 and len(result.settled_calls) == 32
    assert len({item.result.call_id for item in result.settled_calls}) == 32
    for index in range(16):
        assert (project / f"receipt-{index}.txt").read_text() == f"verified step {index}"
        assert (project / f"source-{index}.txt").read_text().endswith("e" * 3400)
    assert_contexts(model)


class Crash(BaseException):
    pass


def test_restart_preserves_the_consecutive_format_failure_streak(setup, monkeypatch):
    make, _, _, _ = setup
    malformed = ModelResponse.failure(ModelProtocolFailureCode.MALFORMED_ARGUMENTS, "Invalid JSON.")
    pressured_failure = malformed.model_copy(update={"completion": CompletionMetadata(
        usage=TokenUsage(input_tokens=3900, output_tokens=50))})
    runtime, _, args = make([pressured_failure])
    messages = pressured_messages(7000)
    save = RunStore.save_continuation

    def crash_after_commit(store, value, **options):
        assert value.progress["consecutive_format_failures"] == 1
        save(store, value, **options)
        raise Crash()

    with monkeypatch.context() as patch:
        patch.setattr(RunStore, "save_continuation", crash_after_commit)
        with pytest.raises(Crash):
            runtime.run(messages, **args)

    restarted, model, _ = make([malformed, ModelResponse.text("Unused.")])
    result = restarted.run(messages, **args)
    assert result.status == AgentRunStatus.PROTOCOL_FAILURE_LIMIT
    assert result.protocol_failures == result.consecutive_format_failures == 2
    assert len(model.requests) == 1


@pytest.mark.parametrize("windows,new_limit", [(1, 5000), (3, 4200), (3, 9000)])
def test_restart_after_committed_windows_continues_and_finishes(setup, monkeypatch, windows, new_limit):
    make, _, project, _ = setup
    responses = operations(project, 18)
    runtime, first, args = make(responses)
    save = RunStore.save_continuation
    committed = []

    def crash_after_commit(store, value, **options):
        save(store, value, **options)
        if len(value.checkpoints) == windows:
            committed.append((store.record, value))
            raise Crash()

    monkeypatch.setattr(RunStore, "save_continuation", crash_after_commit)
    with pytest.raises(Crash):
        runtime.run([{"role": "user", "content": OBJECTIVE}], **args)
    monkeypatch.setattr(RunStore, "save_continuation", save)
    record, boundary = committed[-1]
    count = len(record.nodes)
    assert count > 0 and len(boundary.checkpoints) == windows
    model = Script(responses[count:])
    model.context_length = new_limit
    model.active_model = "synthetic-smaller" if new_limit < 5000 else "synthetic-larger" if new_limit > 5000 else "synthetic-a"
    restarted, _, _ = make(model=model)
    outcome = restarted.run([{"role": "user", "content": OBJECTIVE}], **args)
    assert outcome.status == AgentRunStatus.COMPLETED, outcome
    assert outcome.context_compactions >= windows and outcome.capability_calls == 36
    assert len(outcome.settled_calls) == 36
    assert len({item.result.call_id for item in outcome.settled_calls}) == 36
    assert [item.result.call_id for item in outcome.settled_calls[:count]] == [node.node_id for node in record.nodes]
    assert_contexts(first)
    assert_contexts(model)
    for index in range(18):
        assert (project / f"receipt-{index}.txt").read_text() == f"verified step {index}"


@pytest.mark.parametrize("stage", ["before_summary", "before_commit", "running", "uncertain", "settled_after_boundary"])
def test_uncommitted_or_uncovered_work_never_replays(setup, monkeypatch, stage):
    make, _, project, _ = setup
    runtime, model, args = make([ModelResponse.text("never")])
    identity = command_identity(args["session_id"], args["turn_id"])
    if stage == "before_summary":
        monkeypatch.setattr(TaskCompactor, "build", lambda *a, **k: (_ for _ in ()).throw(Crash()))
    else:
        original = RunStore.save_continuation

        def crash(store, value, **options):
            if stage != "before_commit":
                original(store, value, **options)
                node = store.start_tool("filesystem.write_text", "a" * 64)
                if stage == "uncertain":
                    store._set_node_state(node, "uncertain")
                elif stage == "settled_after_boundary":
                    store._set_node_state(node, "completed")
            raise Crash()

        monkeypatch.setattr(RunStore, "save_continuation", crash)
    with pytest.raises(Crash):
        runtime.run(pressured_messages(), **args)
    restarted, provider, _ = make([])
    result = restarted.run(pressured_messages(), **args)
    assert result.status == AgentRunStatus.INCOMPLETE and not provider.requests and not provider.summaries
    store = restarted._run_store_factory(identity)
    store.begin(identity)
    assert store.record.result is None


def test_failed_final_receipt_cannot_regenerate_reply_after_restart(setup, monkeypatch):
    make, _, project, _ = setup
    path = project / "once.txt"
    runtime, provider, args = make([call("filesystem.write_text", {"path": str(path), "text": "once"}, "write"),
                                   ModelResponse.text("The file is ready.")])
    messages = [{"role": "user", "content": "Write a synthetic note."}]

    def fail_final_receipt(*args, **kwargs):
        raise RunStateUnavailable("Synthetic terminal receipt failure.")

    with monkeypatch.context() as patch:
        patch.setattr(RunStore, "finish", fail_final_receipt)
        accepted = runtime.run(messages, **args)
        assert accepted.status == AgentRunStatus.COMPLETED and accepted.run_receipt_unavailable
        assert runtime.run(messages, **args) == accepted
    assert len(provider.requests) == 2 and path.read_text() == "once"
    restarted, later, _ = make([])
    assert restarted.recoverable_context(args["session_id"], args["turn_id"]) is None
    refused = restarted.run(messages, **args)
    assert refused.status == AgentRunStatus.INCOMPLETE and not later.requests
    assert path.read_text() == "once"


def test_persistence_failure_does_not_adopt_candidate(setup, monkeypatch):
    make, _, _, _ = setup
    runtime, model, args = make([ModelResponse.text("never")])
    monkeypatch.setattr(RunStore, "save_continuation", lambda *a, **k: (_ for _ in ()).throw(RunStateUnavailable("Synthetic failed commit.")))
    outcome = runtime.run(pressured_messages(), **args)
    assert outcome.status == AgentRunStatus.INTERNAL_FAILURE and not model.requests
    assert outcome.context_compactions == 0


def test_cancellation_during_summary_preserves_history(setup):
    make, _, _, _ = setup
    source = CancellationSource()
    def cancel(_):
        source.cancel()
        return json.dumps(summary_value())
    model = Script([], summary=cancel)
    runtime, _, args = make(model=model)
    outcome = runtime.run(pressured_messages(), **args, cancellation=source.token)
    assert outcome.status == AgentRunStatus.CANCELLED and outcome.context_compactions == 0
    assert not model.requests


def test_model_change_rejects_stale_candidate(setup, caplog):
    make, _, _, _ = setup
    model = Script([ModelResponse.text("Finished using the changed model.")])
    def change(_):
        model.active_model = "changed-during-summary"
        return json.dumps(summary_value())
    model.summary = change
    runtime, _, args = make(model=model)
    with caplog.at_level("INFO"):
        outcome = runtime.run(pressured_messages(30000), **args)
    assert outcome.status == AgentRunStatus.COMPLETED and outcome.context_compactions == 1
    assert len(model.summaries) == 2  # One stale candidate, one bounded fresh candidate.
    assert any(getattr(item, "orsi_compaction", {}).get("failure_category") == "stale_candidate" for item in caplog.records)


def test_tool_batch_integrity_refuses_unsettled_call():
    response = call("filesystem.read_text", {"path": "synthetic.txt"}, "pending")
    from app.inference.protocol import model_capability_calls_message
    with pytest.raises(CompactionFailure, match="unresolved_tools"):
        exchange_groups([model_capability_calls_message(response.capability_calls)])


def test_nonagent_fallback_remains_disabled_and_thresholds_are_validated():
    assert not AgentFeatureConfig().auto_compaction.enabled
    with pytest.raises(ValueError):
        CompactionConfig(soft_threshold=0.5, target_fraction=0.6)


@pytest.mark.parametrize("override,enabled", [(None, True), ("false", False), ("true", True)])
def test_shipped_compaction_default_and_environment_override(monkeypatch, override, enabled):
    import os
    from pathlib import Path
    from types import SimpleNamespace
    import app.settings.agent as settings
    for name in tuple(os.environ):
        if name.startswith("ORSI_ENABLE_"):
            monkeypatch.delenv(name)
    monkeypatch.setattr(settings, "PATHS", SimpleNamespace(config=Path(__file__).resolve().parents[1] / "config"))
    if override is not None:
        monkeypatch.setenv("ORSI_ENABLE_AUTO_COMPACTION", override)
    config = settings.load_agent_feature_config()
    assert config.auto_compaction.enabled is enabled
    assert config.auto_compaction.soft_threshold == 0.8
    assert config.auto_compaction.target_fraction == 0.5


def test_soft_failure_falls_back_without_changing_original_context(setup):
    make, _, _, _ = setup
    model = Script([ModelResponse.text("Completed from original context.")], summary="{}")
    runtime, _, args = make(model=model)
    original = pressured_messages(11000)
    outcome = runtime.run(original, **args)
    assert outcome.status == AgentRunStatus.COMPLETED and outcome.context_compactions == 0
    assert len(model.summaries) == 1 and model.requests[0][1:] == original


def test_summary_timeout_releases_worker_then_original_request_continues(setup):
    from threading import enumerate as threads
    make, _, _, _ = setup
    model = Script([ModelResponse.text("Completed after bounded summary timeout.")])
    def wait_for_cancel(_):
        model.token.wait(2)
        return json.dumps(summary_value())
    model.summary = wait_for_cancel
    config = CompactionConfig(enabled=True, soft_threshold=0.65, target_fraction=0.45,
        recent_tokens=200, summary_tokens=768, timeout_seconds=0.02)
    runtime, _, args = make(model=model, config=config)
    outcome = runtime.run(pressured_messages(11000), **args)
    assert outcome.status == AgentRunStatus.COMPLETED and not runtime._decision.poisoned
    assert outcome.context_compactions == 0 and len(model.summaries) == 1
    assert outcome.compaction_failures == 1
    assert not any(thread.name == "orsi-task-model-decision" for thread in threads())


def test_protected_input_cannot_be_silently_trimmed_or_sent_over_limit(setup):
    make, _, _, _ = setup
    runtime, model, args = make([])
    original = [{"role": "user", "content": "Exact requirements: " + "R" * 30000}]
    outcome = runtime.run(original, **args)
    assert outcome.status == AgentRunStatus.CONTEXT_LIMIT and not model.requests and not model.summaries
    assert original[0]["content"].endswith("R" * 30000)


def test_reported_usage_triggers_compaction_and_cache_counters_are_preserved(setup, caplog):
    make, _, project, _ = setup
    path = project / "tiny.txt"
    path.write_text("A short tool result")
    response = call("filesystem.read_text", {"path": str(path)}, "read")
    response = response.model_copy(update={"completion": CompletionMetadata(
        usage=TokenUsage(input_tokens=3900, output_tokens=50, cached_input_tokens=1200))})
    runtime, model, args = make([response, ModelResponse.text("Finished.")])
    with caplog.at_level("INFO"):
        result = runtime.run(pressured_messages(7000), **args)
    assert result.status == AgentRunStatus.COMPLETED and result.context_compactions >= 1
    assert len(model.summaries) >= 1
    events = [item.orsi_compaction for item in caplog.records if hasattr(item, "orsi_compaction")]
    assert any(event["provider_input_tokens"] == 3900 for event in events)
    assert any(item.usage.cached_input_tokens == 1200 for item in result.completion_history)
    assert any(item.usage.cached_input_tokens == 0 for item in result.completion_history)


def test_replacement_remeasures_headroom_after_large_calibration(setup, caplog):
    make, _, project, _ = setup
    source = project / "source.txt"
    raw_text = "sample " * 400
    source.write_text(raw_text, encoding="utf-8")
    read = call("filesystem.read_text", {"path": str(source)}, "read").model_copy(update={
        "completion": CompletionMetadata(usage=TokenUsage(input_tokens=2450, output_tokens=180))})
    runtime, model, args = make([read, ModelResponse.text("Finished.")])
    original = pressured_messages(200)

    with caplog.at_level("INFO"):
        result = runtime.run(original, **args)

    assert result.status == AgentRunStatus.COMPLETED
    assert result.context_compactions == 1 and result.compaction_failures == 0
    assert len(model.requests) == 2 and len(model.summaries) == 1
    assert result.settled_calls[0].result.output["text"] == raw_text
    assert original[1] in model.requests[-1]
    events = [item.orsi_compaction for item in caplog.records if hasattr(item, "orsi_compaction")]
    assert [event["outcome"] for event in events] == ["committed"]


@pytest.mark.parametrize("observed_input,expected_triggers",
    [(3500, ["soft_threshold"]), (4600, ["soft_threshold", "hard_limit"])],
    ids=["still-soft", "hard-limit"])
def test_failed_soft_compaction_retries_only_at_hard_limit_without_new_receipts(
        setup, caplog, observed_input, expected_triggers):
    make, _, _, _ = setup
    rejected = ModelResponse.failure(ModelProtocolFailureCode.MALFORMED_ARGUMENTS, "Synthetic rejection.")
    rejected = rejected.model_copy(update={"completion": CompletionMetadata(
        usage=TokenUsage(input_tokens=observed_input, output_tokens=50))})
    model = Script([rejected, ModelResponse.text("Finished.")])
    model.summary = lambda _: "{bad summary" if len(model.summaries) == 1 else json.dumps(summary_value())
    runtime, _, args = make(model=model)

    with caplog.at_level("INFO"):
        result = runtime.run(pressured_messages(12500), **args)

    assert result.status == AgentRunStatus.COMPLETED and not result.settled_calls
    assert result.compaction_failures == 1 and result.context_compactions == len(expected_triggers) - 1
    assert len(model.requests) == 2 and len(model.summaries) == len(expected_triggers)
    events = [item.orsi_compaction for item in caplog.records if hasattr(item, "orsi_compaction")]
    assert [event["trigger"] for event in events] == expected_triggers
    assert events[0]["failure_category"] == "malformed_summary"
    if len(expected_triggers) == 2:
        assert events[-1]["outcome"] == "committed"


def test_literal_summary_failures_and_oversized_replacement_leave_no_checkpoint(setup):
    make, _, _, _ = setup
    # The summary itself is valid, but protected user instructions plus the
    # wrapper cannot fit. The original user request is never replaced by prose.
    runtime, model, args = make([])
    original = pressured_messages(16000)
    original[1]["content"] += "K" * 17000
    result = runtime.run(original, **args)
    assert result.status == AgentRunStatus.CONTEXT_LIMIT and result.context_compactions == 0
    assert not model.requests


def test_durable_original_sources_can_be_reread_after_multiple_compactions(setup):
    make, application, project, policy = setup
    responses = operations(project, 18)
    model = Script(responses)
    model.context_length = 10000
    runtime, _, _ = make(model=model)
    store = ConversationStore(application / "state" / "conversation.json")
    service = ConversationService(model, store, agent_runtime=runtime, portable_root=application,
        allowed_read_roots=(project,), host_access_policy=policy)
    assert service.run(OBJECTIVE) == "Finished every ordered step and preserved all sources."
    assert service._turn_result.context_compactions >= 2
    recalled = store.recall_turn("turn-1")
    assert len(recalled["settled_calls"]) == 36
    first = recalled["settled_calls"][0]
    assert first["result"]["output"]["text"].endswith("e" * 3400)
    assert "context_projection" not in first["result"]["metadata"]
    tool = service.agent_runtime.registry.resolve("conversation.read_turn")
    from app.capabilities.conversation_read_turn import ReadTurnArguments
    from types import SimpleNamespace
    result = tool.execute(ReadTurnArguments(turn_id="turn-1", max_bytes=16384),
        SimpleNamespace(session_id=store.session_id, cancellation=CancellationSource().token))
    assert "Synthetic evidence 0" in result["text"] and result["next_read"]


@pytest.mark.parametrize("selected", [None, "choom"], ids=["default-voice", "explicit-voice"])
def test_service_and_gui_worker_resume_original_turn_after_restart(setup, monkeypatch, selected):
    from app.ui.worker import ConversationWorker
    make, application, project, policy = setup
    responses = operations(project, 18)
    model = Script(responses)
    model.context_length = 10000
    runtime, _, _ = make(model=model)
    path = application / "state" / "conversation.json"
    preference = JsonStore(application / "state" / "personality_selection_v1.json")
    settings = PersonalitySettings(preference)
    if selected is not None:
        settings.select(selected)
    service = ConversationService(model, ConversationStore(path), agent_runtime=runtime,
        portable_root=application, allowed_read_roots=(project,), host_access_policy=policy,
        personality_settings=settings)
    original = RunStore.save_continuation
    crash_state = []
    def crash(store, value, **options):
        original(store, value, **options)
        if len(value.checkpoints) == 2:
            crash_state.append(store.record)
            raise Crash()
    monkeypatch.setattr(RunStore, "save_continuation", crash)
    with pytest.raises(Crash):
        service.run(OBJECTIVE)
    monkeypatch.setattr(RunStore, "save_continuation", original)
    record = crash_state[-1]
    count = len(record.nodes)
    service.shutdown()
    model2 = Script(responses[count:])
    model2.context_length = 10000
    runtime2, _, _ = make(model=model2)
    store2 = ConversationStore(path, preserve_pending=True)
    restarted = ConversationService(model2, store2, agent_runtime=runtime2,
        portable_root=application, allowed_read_roots=(project,), host_access_policy=policy,
        personality_settings=PersonalitySettings(preference))
    assert restarted.pending_task.turn_id == "turn-1"
    worker = ConversationWorker(restarted, "", resume_task=True)
    done, failed = [], []
    worker.finished.connect(done.append)
    worker.failed.connect(failed.append)
    worker.run()
    assert done == ["Finished every ordered step and preserved all sources."] and not failed
    assert restarted.pending_task is None and len(store2.turns()) == 1
    assert len(store2.turns()[0].settled_calls) == 36
    assert restarted._turn_result.capability_calls == 36
    voice = get_personality(selected or "orsi-default").guidance
    assert model.requests and model2.requests and model.summaries
    for request in (*model.requests, *model2.requests):
        assert sum(m["content"].count(voice) for m in request if m["role"] == "system") == 1
    for request in (*model.summaries, *model2.summaries):
        assert all(voice not in message["content"] for message in request)


@pytest.mark.parametrize("with_tools", [False, True])
def test_encrypted_checkpoint_survives_close_unlock_and_has_no_plaintext(setup, tmp_path, monkeypatch, with_tools):
    from app.vault.engine import Vault
    from app.vault.session import ProfileSession
    make, _, project, _ = setup
    root = tmp_path / "private-profile"
    vault = Vault.create(root, b"synthetic-compaction-password")
    session = ProfileSession(vault)
    state = session.storage_path("state")
    responses = operations(project, 5) if with_tools else [ModelResponse.text("Finish after restart.")]
    if with_tools:
        source = project / "source-0.txt"
        source.write_text("Synthetic evidence 0.\n" + "e" * 22000)
        larger = call("filesystem.read_text", {"path": str(source), "max_bytes": 65536, "max_lines": 1000}, "read-0")
        responses[0] = larger.model_copy(update={"assistant_text": responses[0].assistant_text})
    messages = [{"role": "user", "content": OBJECTIVE}] if with_tools else pressured_messages()
    runtime, model, args = make(responses, private_state=state)
    original = RunStore.save_continuation
    saved = []
    def crash(store, value, **options):
        original(store, value, **options)
        saved.append(store.record)
        raise Crash()
    monkeypatch.setattr(RunStore, "save_continuation", crash)
    with pytest.raises(Crash):
        runtime.run(messages, **args)
    session.lock()
    for path in root.rglob("*"):
        if path.is_file():
            assert b"Original objective" not in path.read_bytes() and b"Continue the original" not in path.read_bytes()
    vault = Vault(root)
    vault.unlock(b"synthetic-compaction-password")
    session2 = ProfileSession(vault)
    try:
        monkeypatch.setattr(RunStore, "save_continuation", original)
        runtime2, model2, args = make(responses[len(saved[-1].nodes):], private_state=session2.storage_path("state"))
        result = runtime2.run(messages, **args)
        assert result.status == AgentRunStatus.COMPLETED
        assert result.context_compactions >= 1
        if with_tools:
            assert len(result.settled_calls[0].result.output["text"]) > 22000
            assert result.capability_calls == 10
        else:
            assert not model2.summaries
    finally:
        session2.lock()


def test_compaction_diagnostic_sanitizer_rejects_payloads():
    from app.conversation.compaction import safe_compaction_event
    event = safe_compaction_event({"event": "task_compaction", "phase": "PRIVATE", "summary": "SECRET",
        "duration_ms": "PASSWORD", "checkpoint_revision": "FILE CONTENT", "model_identity": "KEY"})
    assert "PRIVATE" not in json.dumps(event) and "SECRET" not in json.dumps(event)
    assert event["phase"] is None and event["checkpoint_revision"] is None


def test_sdk_summary_is_tool_free_private_bounded_and_measured(monkeypatch):
    from tests.test_openai_phase1 import engine_with_transport, response
    from app.inference.summary_request import summary_token_limit
    from app.runtime.diagnostic_context import begin_turn, end_turn
    from app.inference.request_report import request_evidence
    engine, client, requests, _ = engine_with_transport(monkeypatch, response(json.dumps(summary_value()),
        usage={"input_tokens": 220, "output_tokens": 110, "total_tokens": 330,
               "input_tokens_details": {"cached_tokens": 20}}))
    previews = []
    engine.set_text_observer(previews.append)
    diagnostic = begin_turn()
    try:
        owner = ProviderTurn(engine)
        result = owner.summarize([{"role": "user", "content": "Private synthetic summary request."}],
            timeout_seconds=5, cancellation=CancellationSource().token, max_tokens=768)
        assert not previews and result.completion.request_phase == "context_compaction"
        assert request_evidence(result.completion)["request_phase"] == "context_compaction"
        assert result.completion.usage.cached_input_tokens == 20
        assert summary_token_limit() is None
        assert not owner.poisoned
        engine.respond([{"role": "user", "content": "Normal request."}])
        assert previews
        first, second = [json.loads(request.content) for request in requests]
        assert "tools" not in first and first["max_output_tokens"] == 768
        assert second["max_output_tokens"] == engine.max_response_tokens
        assert first["prompt_cache_key"] == second["prompt_cache_key"]
        assert first["input"] != second["input"]  # Same key does not establish a cache hit.
    finally:
        engine.close()
        end_turn(diagnostic)
    assert client.is_closed()


def test_summary_overflow_retries_once_with_bounded_previews(setup, monkeypatch):
    from app.orchestration.provider_turn import ProviderTurnFailure
    make, _, _, _ = setup
    runtime, model, args = make([ModelResponse.text("Finished after reduced summary input.")])
    original = runtime._decision.summarize
    attempts = []
    def overflow_once(messages, **options):
        attempts.append(deepcopy(messages))
        if len(attempts) == 1:
            raise ProviderTurnFailure("provider", provider_code="context_overflow")
        return original(messages, **options)
    monkeypatch.setattr(runtime._decision, "summarize", overflow_once)
    result = runtime.run(pressured_messages(), **args)
    assert result.status == AgentRunStatus.COMPLETED and len(attempts) == 2
    assert len(json.dumps(attempts[1])) < len(json.dumps(attempts[0]))
    assert result.inference_requests == 3


def capped_summary(*, visible_text):
    from app.inference.completion import IncompleteResponseError

    completion = CompletionMetadata(finish_reason="length", interrupted=True, failure_reason="output_limit",
        request_phase="context_compaction", usage=TokenUsage(output_tokens=768))
    if not visible_text:
        raise IncompleteResponseError("The summary ended before producing visible text.", completion)
    return CompletionText("INCOMPLETE_PRIVATE_SUMMARY", completion)


@pytest.mark.parametrize("visible_text", [False, True])
@pytest.mark.parametrize("retry_succeeds", [False, True])
def test_hard_compaction_retries_one_capped_summary(setup, caplog, visible_text, retry_succeeds):
    from app.inference.summary_request import summary_token_limit

    make, _, _, _ = setup
    model = Script([ModelResponse.text("Finished after compaction.")])
    allowances = []

    def summarize(_):
        allowances.append(summary_token_limit())
        if retry_succeeds and len(model.summaries) > 1:
            return json.dumps(summary_value())
        return capped_summary(visible_text=visible_text)

    model.summary = summarize
    runtime, _, args = make(model=model)
    original = pressured_messages(30000)
    with caplog.at_level("INFO"):
        result = runtime.run(original, **args)
    assert len(model.summaries) == 2 and allowances == [768, 768]
    first, second = [json.loads(messages[-1]["content"]) for messages in model.summaries]
    assert first["original_objective"] == second["original_objective"] == original[1]["content"]
    assert first["recent_observations"] and not second["recent_observations"]
    assert second["summary_token_limit"] < first["summary_token_limit"]
    assert "INCOMPLETE_PRIVATE_SUMMARY" not in json.dumps(model.summaries)
    assert len([item for item in result.completion_history
        if item.failure_reason == "output_limit"]) == (1 if retry_succeeds else 2)
    if retry_succeeds:
        assert result.status == AgentRunStatus.COMPLETED and result.context_compactions == 1
        assert len(model.requests) == 1 and original[1] in model.requests[0]
        assert "INCOMPLETE_PRIVATE_SUMMARY" not in json.dumps(model.requests)
    else:
        assert result.status == AgentRunStatus.CONTEXT_LIMIT and not model.requests
        assert result.context_compactions == 0 and "summary reached its output limit" in result.message
        assert any(getattr(item, "orsi_compaction", {}).get("failure_category") == "summary_output_limit"
            for item in caplog.records)


def test_soft_compaction_output_limit_leaves_fitting_context_usable(setup):
    make, _, _, _ = setup
    model = Script([ModelResponse.text("Finished from existing context.")], summary=lambda _: capped_summary(visible_text=False))
    runtime, _, args = make(model=model)
    original = pressured_messages(11000)
    result = runtime.run(original, **args)
    assert result.status == AgentRunStatus.COMPLETED and result.compaction_failures == 1
    assert len(model.summaries) == 1 and model.requests[0][1:] == original


def test_new_text_write_after_compaction_uses_a_distinct_receipt(setup):
    make, _, project, _ = setup
    responses = operations(project, 5)
    repeated = call("filesystem.write_text", responses[1].capability_calls[0].arguments, "new-after-compaction")
    responses[-1:] = [repeated, ModelResponse.text("Finished the requested work.")]
    runtime, model, args = make(responses)
    result = runtime.run([{"role": "user", "content": OBJECTIVE}], **args)
    assert result.context_compactions >= 1
    assert result.status == AgentRunStatus.COMPLETED and result.capability_calls == 11
    writes = [item for item in result.settled_calls if item.call.capability == "filesystem.write_text"]
    assert len(writes) == 6 and len({item.result.call_id for item in writes}) == 6


def test_cancellation_inside_tool_prevents_compaction_until_batch_is_settled(setup):
    make, _, project, _ = setup
    responses = operations(project, 2)
    runtime, model, args = make(responses)
    source = CancellationSource()
    observed = []
    def settle(item):
        observed.append(item)
        source.cancel()
        assert not model.summaries
    result = runtime.run([{"role": "user", "content": OBJECTIVE}], **args,
        cancellation=source.token, settled_observer=settle)
    assert result.status == AgentRunStatus.CANCELLED and len(observed) == 1 and not model.summaries


@pytest.mark.parametrize("reported_input", [None, 1400], ids=["estimate-only", "provider-calibrated"])
def test_large_result_projection_precedes_semantic_compaction_at_soft_limit(setup, reported_input):
    make, _, project, _ = setup
    path = project / "large.txt"
    path.write_text("Synthetic original source. " + "z" * 50000)
    read = call("filesystem.read_text", {"path": str(path), "max_bytes": 65536, "max_lines": 1000}, "large")
    if reported_input is not None:
        read = read.model_copy(update={"completion": CompletionMetadata(
            usage=TokenUsage(input_tokens=reported_input, output_tokens=150))})
    model = Script([read, ModelResponse.text("Read the source.")])
    model.context_length = 20000
    model.supports_openai_context = True
    model.count_context_message_tokens = lambda messages: max(1, len(json.dumps(messages)) // 4)
    config = CompactionConfig(enabled=True, soft_threshold=0.5, target_fraction=0.3)
    runtime, _, args = make(model=model, config=config)
    result = runtime.run([{"role": "user", "content": "Read this large synthetic source."}], **args)
    assert result.status == AgentRunStatus.COMPLETED and not model.summaries
    assert len(model.requests) == 2 and result.context_compactions == 0 and result.context_projections > 0
    raw_text = result.settled_calls[0].result.output["text"]
    assert len(raw_text) > 40000 and path.read_text().startswith(raw_text)
    projected = model.requests[-1][-1]["result"]
    assert projected["metadata"]["context_projection"]["complete"] is False
    assert "context_projection" not in result.settled_calls[0].result.metadata


@pytest.mark.parametrize("byte_limit, rejection", [
    (None, None),
    (90_000, None),
    (90_000, "malformed_summary"),
    (4 * 1024 * 1024, "unanchored_claim"),
], ids=["measured-prefix", "byte-checkpoint", "malformed-summary", "production-limit-unanchored-claim"])
def test_measured_reply_handles_large_exact_reasoning_and_settles_once(setup, caplog, byte_limit, rejection):
    from app.inference.openai_context import context_input_items, estimate_input_tokens
    from app.inference.openai_replay import REPLAY_KEY
    from app.inference.protocol import _provider_function_name
    from app.conversation.context import transcript_bytes
    from tests.test_openai_replay import evidence, reasoning

    class ReplayScript(Script):
        active_model = "gpt-6-luna"
        context_length = 20_000
        supports_openai_context = True

        def count_context_message_tokens(self, messages):
            return estimate_input_tokens(context_input_items(messages, self.active_model))

        def respond_with_capabilities(self, messages, definitions):
            native_chat_messages(messages, definitions, allow_attachments=True)
            self.requests.append(deepcopy(messages))
            return next(self.responses)

    make, _, project, _ = setup
    path = project / "source.txt"
    path.write_text("Synthetic source.")
    capability, arguments, call_id = "filesystem.stat", {"path": str(path)}, "stat-once"
    first = call(capability, arguments, call_id)
    opaque = {**reasoning(), "encrypted_content": "A" * max(120_000, (byte_limit or 0) + 512)}
    replay = evidence([opaque, {"type": "function_call", "id": "fc_stat", "call_id": call_id,
        "name": _provider_function_name(capability), "arguments": json.dumps(arguments)}])
    first = first.model_copy(update={
        "openai_response": replay, "completion": CompletionMetadata(usage=TokenUsage(input_tokens=900, output_tokens=300)),
    })
    unsupported = "UNSUPPORTED_CLAIM_MUST_NOT_ENTER_THE_NEXT_REQUEST"
    summary = json.dumps(summary_value(plan=[unsupported], verified_results=[
        {"text": unsupported, "call_ids": ["missing-receipt"]}])) if rejection == "unanchored_claim" else None
    if rejection == "malformed_summary":
        summary = "{invalid"
    model = ReplayScript([first, ModelResponse.text("Read the source.")], summary=summary)
    runtime, _, args = make(model=model)
    if byte_limit is not None:
        runtime.limits = runtime.limits.model_copy(update={"max_transcript_bytes": byte_limit})
    seen = []
    objective = {"role": "user", "content": "Inspect the synthetic source."}
    with caplog.at_level("INFO"):
        outcome = runtime.run([objective], **args,
            context_observer=lambda budget: seen.append(budget) if budget is not None else None)

    assert outcome.status == AgentRunStatus.COMPLETED and len(outcome.settled_calls) == 1
    assert outcome.settled_calls[0].result.success
    assert len(model.requests) == 2
    if byte_limit is None:
        assert not model.summaries
        assert not calculate_context_budget(model, model.requests[-1], reserved_tokens=200).fits
        assert seen[-1].fits and 1200 < seen[-1].request_input_tokens < 2000
        assert any(item.get(REPLAY_KEY) == replay.model_dump(mode="json") for item in model.requests[-1])
    else:
        assert all(transcript_bytes(request) <= byte_limit and objective in request for request in model.requests)
        assert len(model.summaries) == 1
        assert outcome.context_compactions == 1 and outcome.compaction_failures == 0
        if rejection:
            events = [record.orsi_compaction for record in caplog.records if hasattr(record, "orsi_compaction")]
            assert [(event["outcome"], event["summary_rejection"]) for event in events] == [("committed", rejection)]
            assert unsupported not in json.dumps(model.requests[-1])
            checkpoint = next(json.loads(item["content"]) for item in model.requests[-1]
                if isinstance(item.get("content"), str) and '"task_context_checkpoint":' in item["content"])
            assert not checkpoint["summary"]["verified_results"]
            assert checkpoint["settled_receipts"][0]["call_id"] == outcome.settled_calls[0].result.call_id
            assert "Receipt-based checkpoint" in checkpoint["notice"]


def test_receipt_fallback_cannot_admit_oversized_original_instructions(setup, caplog):
    make, _, _, _ = setup
    model = Script([], summary="{invalid")
    model.context_length = 50_000
    runtime, _, args = make(model=model)
    runtime.limits = runtime.limits.model_copy(update={"max_transcript_bytes": 8_000})
    objective = {"role": "user", "content": "Preserve this exact requirement. " + "x" * 12_000}
    with caplog.at_level("INFO"):
        outcome = runtime.run([objective], **args)
    assert outcome.status == AgentRunStatus.TRANSCRIPT_LIMIT and outcome.context_compactions == 0
    assert not model.requests and len(model.summaries) == 1
    assert model.summaries[0][-1]["content"].count(objective["content"]) == 1
    events = [record.orsi_compaction for record in caplog.records if hasattr(record, "orsi_compaction")]
    assert [(event["failure_category"], event["summary_rejection"]) for event in events] == [
        ("replacement_limit", "malformed_summary")]


def test_receipt_checkpoint_restart_retains_old_write_and_authorizes_new_proposal(setup, monkeypatch):
    make, _, project, _ = setup
    path = project / "receipt.txt"
    arguments = {"path": str(path), "text": "verified once"}
    first = call("filesystem.write_text", arguments, "first-write").model_copy(update={
        "assistant_text": "Synthetic progress. " * 1_000,
    })
    unanchored = json.dumps(summary_value(completed_actions=[
        {"text": "Unsupported completion", "call_ids": ["missing-receipt"]},
    ]))
    model = Script([first], summary=unanchored)
    model.context_length = 60_000
    runtime, _, args = make(model=model)
    runtime.limits = runtime.limits.model_copy(update={"max_transcript_bytes": 12_000})
    objective = {"role": "user", "content": "Write the requested receipt once and preserve the settled evidence."}
    save = RunStore.save_continuation
    saved = []

    def stop_after_checkpoint(store, value, **options):
        save(store, value, **options)
        if value.checkpoints:
            saved.append(value)
            raise Crash()

    with monkeypatch.context() as patch:
        patch.setattr(RunStore, "save_continuation", stop_after_checkpoint)
        with pytest.raises(Crash):
            runtime.run([objective], **args)
    assert path.read_text() == "verified once" and len(saved) == 1
    first_receipt, = saved[0].checkpoints[0].settled_node_ids
    assert any("Receipt-based checkpoint" in item.get("content", "") for item in saved[0].active_messages)

    repeated = call("filesystem.write_text", arguments, "repeated-write")
    resumed_model = Script([repeated, ModelResponse.text("Finished from settled evidence.")])
    resumed_model.context_length = model.context_length
    resumed, _, _ = make(model=resumed_model)
    resumed.limits = runtime.limits
    outcome = resumed.run([objective], **args)

    assert outcome.status == AgentRunStatus.COMPLETED and outcome.context_compactions == 1
    old, new = outcome.settled_calls
    assert old.result.call_id == first_receipt and new.result.call_id != first_receipt
    assert new.call.provider_call_id == "repeated-write" and new.result.success
    assert path.read_text() == "verified once" and len(resumed_model.requests) == 2


def test_store_failure_at_atomic_candidate_write_retains_last_committed_record(setup, monkeypatch):
    make, _, _, _ = setup
    runtime, model, args = make([])
    save = JsonStore.save
    def fail_candidate(store, value):
        if isinstance(value, dict) and value.get("continuation") is not None:
            raise OSError("Synthetic private checkpoint write failure")
        return save(store, value)
    monkeypatch.setattr(JsonStore, "save", fail_candidate)
    result = runtime.run(pressured_messages(), **args)
    assert result.status == AgentRunStatus.INTERNAL_FAILURE and not model.requests
    record = runtime._run_store_factory(command_identity(args["session_id"], args["turn_id"]))
    record.begin(command_identity(args["session_id"], args["turn_id"]))
    assert record.record.continuation is None and not record.record.nodes


def test_offscreen_gui_automatically_resumes_checkpoint_without_new_user_turn(setup, monkeypatch):
    from time import sleep
    from PySide6.QtWidgets import QApplication
    from app.ui.main_window import MainWindow
    make, application, project, policy = setup
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    qt = QApplication.instance() or QApplication([])
    responses = operations(project, 12)
    model = Script(responses)
    model.context_length = 10000
    runtime, _, _ = make(model=model)
    path = application / "state" / "gui-conversation.json"
    service = ConversationService(model, ConversationStore(path), agent_runtime=runtime,
        portable_root=application, allowed_read_roots=(project,), host_access_policy=policy)
    save = RunStore.save_continuation
    saved = []
    def crash(store, value, **options):
        save(store, value, **options)
        if len(value.checkpoints) == 2:
            saved.append(store.record)
            raise Crash()
    monkeypatch.setattr(RunStore, "save_continuation", crash)
    with pytest.raises(Crash):
        service.run(OBJECTIVE)
    monkeypatch.setattr(RunStore, "save_continuation", save)
    service.shutdown()
    model2 = Script(responses[len(saved[-1].nodes):])
    model2.context_length = 10000
    runtime2, _, _ = make(model=model2)
    restarted = ConversationService(model2, ConversationStore(path, preserve_pending=True), agent_runtime=runtime2,
        portable_root=application, allowed_read_roots=(project,), host_access_policy=policy)
    monkeypatch.setattr(MainWindow, "_load_tool_approval_required", lambda _: False)
    window = MainWindow(restarted, "TEST", preferences_store=JsonStore(application / "state" / "gui-preferences.json"),
        semantic_progress_enabled=False)
    try:
        until = perf_counter() + 8
        while perf_counter() < until and (restarted.pending_task is not None or window.thread is not None):
            qt.processEvents()
            sleep(0.002)
        assert restarted._turn_result.status == AgentRunStatus.COMPLETED, restarted._turn_result.message
        assert window.thread is None and len(restarted.store.turns()) == 1
        assert restarted._turn_result.capability_calls == 24
        assert restarted.store.visible_messages()[-1].content == "Finished every ordered step and preserved all sources."
    finally:
        window.close()
        qt.processEvents()


def test_profile_log_persists_only_allowlisted_compaction_diagnostics(tmp_path):
    import logging
    from types import SimpleNamespace
    from app.vault.logging import ProfileLogHandler
    target = tmp_path / "events.json"
    handler = ProfileLogHandler(SimpleNamespace(storage_path=lambda _: target, register=lambda **_: None))
    record = logging.LogRecord("app.conversation.compaction", logging.INFO, "private-file", 1,
        "SECRET summary", ("PRIVATE args",), None)
    record.orsi_compaction = {"event": "task_compaction", "phase": "mid_turn", "outcome": "committed",
        "summary": "PRIVATE summary", "before_tokens": 5000, "after_tokens": 1200}
    try:
        handler.emit(record)
        saved = json.loads(target.read_text())
        assert saved[-1]["event"] == "task_compaction" and saved[-1]["after_tokens"] == 1200
        assert "PRIVATE" not in target.read_text() and "SECRET" not in target.read_text()
    finally:
        handler.close()


def test_parallel_batch_settles_every_receipt_before_compacting(setup):
    from threading import Lock
    make, _, project, _ = setup
    operations(project, 3)
    batch = tuple(ModelCapabilityCall(provider_call_id=f"read-{index}", capability="filesystem.read_text",
        arguments={"path": str(project / f"source-{index}.txt")}) for index in range(3))
    model = Script([ModelResponse.calls(batch, assistant_text="Detailed task progress. " * 700), ModelResponse.text("Read every source.")])
    model.context_length = 9000
    runtime, _, args = make(model=model, config=CompactionConfig(enabled=True, soft_threshold=0.5,
        target_fraction=0.3, recent_tokens=400, summary_tokens=768))
    settled_batches, active = [], [0]
    lock = Lock()
    process = runtime._process_call
    def tracked(*a, **kw):
        with lock:
            active[0] += 1
        try:
            return process(*a, **kw)
        finally:
            with lock:
                active[0] -= 1
    runtime._process_call = tracked
    def summarize(_):
        assert active[0] == 0 and len(settled_batches[0]) == 3
        return json.dumps(summary_value())
    model.summary = summarize
    result = runtime.run([{"role": "user", "content": "Read these three sources as one independent batch."}],
        **args, settled_batch_observer=settled_batches.append)
    assert result.status == AgentRunStatus.COMPLETED and result.context_compactions == 1
    assert result.capability_calls == 3 and len(model.requests) == 2
    assert all(item.result.success for item in result.settled_calls)


def test_unreleased_summary_cancel_hook_is_quarantined_with_bounded_return(setup):
    from threading import Event, enumerate as threads
    make, _, _, _ = setup
    release = Event()
    model = Script([], summary=lambda _: (release.wait(5), json.dumps(summary_value()))[1])
    model.cancel_current_request = lambda: release.wait(5)
    runtime, _, args = make(model=model, config=CompactionConfig(enabled=True, timeout_seconds=0.02))
    start = perf_counter()
    try:
        result = runtime.run(pressured_messages(), **args)
        assert perf_counter() - start < 3
        assert result.status == AgentRunStatus.MODEL_UNAVAILABLE and runtime._decision.poisoned
        assert not model.requests and result.context_compactions == 0
    finally:
        release.set()
        for thread in threads():
            if thread.name in {"orsi-task-model-decision", "orsi-task-summary-cancel"}:
                thread.join(1)
    assert not any(thread.name in {"orsi-task-model-decision", "orsi-task-summary-cancel"} for thread in threads())


def test_changed_durable_source_receipt_invalidates_recovery(setup, monkeypatch):
    make, _, project, _ = setup
    runtime, _, args = make(operations(project, 5))
    save = RunStore.save_continuation
    paths = []
    def crash(store, value, **options):
        save(store, value, **options)
        if value.checkpoints and value.boundary_node_ids:
            paths.append(store.store.path)
            raise Crash()
    monkeypatch.setattr(RunStore, "save_continuation", crash)
    with pytest.raises(Crash):
        runtime.run([{"role": "user", "content": OBJECTIVE}], **args)
    data = json.loads(paths[-1].read_text())
    data["nodes"][0]["settled"]["result"]["output"]["text"] = "Changed independently after commit."
    JsonStore(paths[-1]).save(data)
    monkeypatch.setattr(RunStore, "save_continuation", save)
    restarted, provider, _ = make([])
    result = restarted.run([{"role": "user", "content": OBJECTIVE}], **args)
    assert result.status == AgentRunStatus.INCOMPLETE and not provider.requests and not provider.summaries


def test_disabled_run_keeps_legacy_receipt_shape(setup):
    make, _, project, _ = setup
    runtime, model, args = make([call("filesystem.write_text", {"path": str(project / "legacy.txt"), "text": "once"}, "write"),
        ModelResponse.text("Wrote the file.")], enabled=False)
    result = runtime.run([{"role": "user", "content": "Write this synthetic file."}], **args)
    assert result.status == AgentRunStatus.COMPLETED and not model.summaries
    store = runtime._run_store_factory(command_identity(args["session_id"], args["turn_id"]))
    saved = store.store.load()
    assert "continuation" not in saved
    assert set(saved["nodes"][0]) == {"node_id", "call_digest", "capability", "state"}


def test_failed_null_output_cannot_anchor_a_completed_operation(setup, caplog):
    make, _, project, _ = setup
    response = call("filesystem.read_text", {"path": str(project / "missing.txt")}, "failed-read")
    response = response.model_copy(update={"assistant_text": "Detailed task progress. " * 500})
    def invalid_claim(messages):
        payload = json.loads(messages[-1]["content"])
        failed = next(item for item in payload["receipts"] if not item["success"])
        return json.dumps(summary_value(completed_actions=[{"text": "Read succeeded", "call_ids": [failed["call_id"]]}]))
    model = Script([response, ModelResponse.text("The file could not be read. No changes were made.")], summary=invalid_claim)
    runtime, _, args = make(model=model)
    with caplog.at_level("INFO"):
        result = runtime.run([{"role": "user", "content": "Read the missing synthetic file."}], **args)
    assert result.status == AgentRunStatus.COMPLETED and result.context_compactions == 0
    assert result.settled_calls[0].result.output is None and not result.settled_calls[0].result.success
    assert any(getattr(record, "orsi_compaction", {}).get("failure_category") == "unanchored_claim" for record in caplog.records)


@pytest.mark.parametrize("backend", ["server", "cpp"])
def test_local_summary_output_bound_does_not_change_selected_profile(backend):
    from types import SimpleNamespace
    from app.inference.summary_request import task_summary_request
    from app.inference.llama_backend import LlamaCppInferenceEngine
    from tests.test_llama_server_inference import scripted_engine, completion
    payload = completion({"role": "assistant", "content": "Synthetic response"})
    if backend == "server":
        engine, captured = scripted_engine([deepcopy(payload), deepcopy(payload)])
        engine.config = engine.config.model_copy(update={"max_tokens": 2048})
    else:
        engine = object.__new__(LlamaCppInferenceEngine)
        engine.config = SimpleNamespace(temperature=0.1, max_tokens=2048)
        captured = []
        engine.model = SimpleNamespace(create_chat_completion=lambda **body: (captured.append(body), deepcopy(payload))[1])
    with task_summary_request(128):
        engine.respond([{"role": "user", "content": "Private summary input."}])
    engine.respond([{"role": "user", "content": "Ordinary reply input."}])
    assert [body["max_tokens"] for body in captured] == [128, 2048]
    assert engine.config.max_tokens == 2048
    assert captured[0]["temperature"] == captured[1]["temperature"] == 0.1


def test_runtime_shutdown_interrupts_owned_summary_and_releases_provider(setup):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    make, _, _, _ = setup
    started = Event()
    model = Script([])
    def waiting(_):
        started.set()
        model.token.wait(5)
        return json.dumps(summary_value())
    model.summary = waiting
    runtime, _, args = make(model=model)
    with ThreadPoolExecutor(max_workers=1) as workers:
        future = workers.submit(runtime.run, pressured_messages(), **args)
        assert started.wait(2)
        runtime.shutdown()
        result = future.result(timeout=3)
    assert result.status == AgentRunStatus.CANCELLED and result.context_compactions == 0
    assert not runtime._decision.poisoned and not model.requests


def test_large_literal_objective_is_retained_once_in_replacement_budget(setup):
    make, _, _, _ = setup
    runtime, model, args = make([ModelResponse.text("Finished while retaining the full objective.")])
    messages = pressured_messages()
    messages[1]["content"] += " Explicit user constraint." * 350
    result = runtime.run(messages, **args)
    assert result.status == AgentRunStatus.COMPLETED and result.context_compactions == 1
    assert any(message == messages[1] for message in model.requests[0])
    assert result.estimated_input_tokens == calculate_context_budget(model, model.requests[0], reserved_tokens=200).request_input_tokens

