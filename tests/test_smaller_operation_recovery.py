"""Recovery changes generation shape while preserving tool authority and history."""
import json
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from app.agent.contracts import AgentRunStatus
from app.inference.protocol import ModelResponse
from app.inference.tool_generation import (argument_limit, bounded_calls_fit, bounded_definitions,
    recovering_tool_generation, recovery_level, text_limit)
from tests.test_t3_orchestration import harness, call, run_arguments
from tests.test_t3_output_recovery import cut, execute


def test_generation_context_is_scoped_and_released_after_failure():
    assert recovery_level() == 0
    with pytest.raises(RuntimeError):
        with recovering_tool_generation(1):
            assert recovery_level() == 1
            with recovering_tool_generation(2):
                assert recovery_level() == 2
            raise RuntimeError("synthetic")
    assert recovery_level() == 0


def test_parallel_sessions_do_not_share_recovery_policy():
    barrier = Barrier(2)
    def task(level):
        with recovering_tool_generation(level):
            barrier.wait(timeout=2)
            return recovery_level()
    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = pool.submit(task, 1), pool.submit(task, 0)
        assert (a.result(timeout=3), b.result(timeout=3)) == (1, 0)
    assert recovery_level() == 0


@pytest.mark.parametrize("level,limit", [(1, 1024), (2, 512)])
def test_generation_schema_is_narrowed_without_mutating_registry(harness, level, limit):
    make, app, project, state, policy = harness
    service, runtime, model = make([])
    definitions = runtime.registry.model_definitions()
    original = deepcopy([d.model_dump() for d in definitions])
    bounded = {d.name: d for d in bounded_definitions(definitions, level)}
    assert bounded["filesystem.write_text"].input_schema["properties"]["text"]["maxLength"] == limit
    assert bounded["filesystem.edit_text"].input_schema["properties"]["old_text"]["maxLength"] == limit
    assert bounded["filesystem.edit_text"].input_schema["properties"]["new_text"]["maxLength"] == limit
    assert [d.model_dump() for d in definitions] == original
    assert [d.model_dump() for d in bounded_definitions(definitions, 0)] == original


@pytest.mark.parametrize("level", [1, 2])
def test_utf8_argument_budget_is_independent_of_character_count(level):
    accepted = call("filesystem.write_text", {"path": "a.txt", "text": "x"*text_limit(level)}).capability_calls
    unicode = call("filesystem.write_text", {"path": "a.txt", "text": "😀"*text_limit(level)}).capability_calls
    assert bounded_calls_fit(accepted, level)
    assert not bounded_calls_fit(unicode, level)
    assert not bounded_calls_fit(accepted+accepted, level)


@pytest.mark.parametrize("violation", ["oversized_field", "oversized_json", "batch"])
def test_custom_adapter_cannot_bypass_recovery_bounds_before_approval(harness, violation):
    make, app, project, state, policy = harness
    path = project/"answer.txt"
    invalid = call("filesystem.write_text", {"path": str(path), "text": "x"*1025})
    if violation == "oversized_json":
        invalid = call("filesystem.write_text", {"path": str(path), "text": "😀"*1024})
    if violation == "batch":
        one = call("filesystem.write_text", {"path": str(path), "text": "wrong"}, "first")
        two = call("filesystem.write_text", {"path": str(project/"extra.txt"), "text": "wrong"}, "second")
        invalid = ModelResponse.calls(one.capability_calls+two.capability_calls)
    service, runtime, model = make([cut(), invalid,
        call("filesystem.write_text", {"path": str(path), "text": "correct"}), ModelResponse.text("done")])
    approvals = []
    def approve(record):
        assert record.approval_preview == "correct"
        approvals.append(record)
        runtime.resolve_approval(record.approval_id, True)
    runtime.set_approval_requester(approve)
    result = execute(runtime, app, project, policy)
    assert result.status == AgentRunStatus.COMPLETED and result.protocol_failures == 1
    assert result.output_repairs == 1 and len(approvals) == len(result.settled_calls) == 1
    assert path.read_text() == "correct" and not (project/"extra.txt").exists()


def test_invalid_complete_recovery_is_bounded_without_dispatch(harness):
    make, app, project, state, policy = harness
    invalid = call("filesystem.write_text", {"path": str(project/"answer.txt"), "text": "x"*1025})
    service, runtime, model = make([cut(), invalid, invalid, ModelResponse.text("unused")])
    result = execute(runtime, app, project, policy)
    assert result.status == AgentRunStatus.PROTOCOL_FAILURE_LIMIT and result.protocol_failures == 2
    assert result.model_requests == 3 and not result.settled_calls
    assert (project/"answer.txt").read_text() == "before"


def test_provider_worker_carries_recovery_level_and_new_turn_resets_it(harness):
    make, app, project, state, policy = harness
    observed = []
    def record(level, response):
        def respond(messages):
            observed.append(recovery_level())
            assert recovery_level() == level
            return response
        return respond
    service, runtime, model = make([record(0, cut()), record(1, cut()), record(2, cut()), record(0, ModelResponse.text("new turn"))])
    first = execute(runtime, app, project, policy)
    assert first.status == AgentRunStatus.INCOMPLETE and first.output_repairs == 2
    second = runtime.run([{"role": "user", "content": "next"}], **run_arguments(app, project, policy, "turn-2"))
    assert second.status == AgentRunStatus.COMPLETED and observed == [0, 1, 2, 0]
    assert recovery_level() == 0


@pytest.mark.parametrize("invalid_kind", [None, "field", "bytes", "batch"])
def test_sdk_keeps_large_settled_write_and_uses_small_generation_schema(tmp_path, monkeypatch, invalid_kind):
    from app.agent.bootstrap import build_agent_runtime
    from app.settings.agent import AgentFeatureConfig
    from app.security.host_access import HostAccessPolicy
    from tests.test_openai_phase1 import response
    from tests.test_openai_tools import scripted_sdk, function
    app, project = tmp_path/"app", tmp_path/"project"
    app.mkdir(); project.mkdir()
    policy = HostAccessPolicy.full_local(application_root=app, user_home=tmp_path, acknowledged=True)
    payloads = []
    engine, client, bodies, _ = scripted_sdk(monkeypatch, payloads)
    runtime = build_agent_runtime(engine, config=AgentFeatureConfig(filesystem_stat_enabled=True,
        filesystem_write_text_enabled=True, full_local_read_enabled=True), portable_root=app,
        state_directory=app/"state", host_access_policy=policy)
    write = next(d for d in runtime.registry.model_definitions() if d.name == "filesystem.write_text")
    def proposal(name, text, identity, **options):
        return response(id="resp_"+identity, output=[function(write, {"path": str(project/name), "text": text,
            "reversal_reason": None, "repair_diagnosis": None}, call_id=identity)], **options)
    payloads.extend([proposal("large.txt", "A"*3000, "large"),
        proposal("never.txt", "B"*3000, "cut", status="incomplete", incomplete_details={"reason": "max_output_tokens"}),
        proposal("small.txt", "small", "small"), response("done", id="resp_done")])
    if invalid_kind is not None:
        invalid = proposal("discarded.txt", "DISCARD-ARGUMENT"+"X"*1024, "invalid")
        if invalid_kind == "bytes":
            invalid = proposal("discarded.txt", "😀"*1024, "invalid")
        if invalid_kind == "batch":
            invalid = proposal("discarded.txt", "DISCARD-ARGUMENT", "invalid")
            invalid["output"].extend(proposal("also-discarded.txt", "discarded", "invalid-second")["output"])
        payloads.insert(2, invalid)
    runtime.set_approval_requester(lambda r: runtime.resolve_approval(r.approval_id, True))
    try:
        result = execute(runtime, app, project, policy)
        assert result.status == AgentRunStatus.COMPLETED and result.output_repairs == 1
        assert (project/"large.txt").read_text() == "A"*3000 and (project/"small.txt").read_text() == "small"
        assert not (project/"never.txt").exists() and len(result.settled_calls) == 2
        assert [b["parallel_tool_calls"] for b in bodies[:2]] == [True, True]
        assert all(b["parallel_tool_calls"] is False for b in bodies[2:])
        assert result.protocol_failures == int(invalid_kind is not None)
        assert not (project/"discarded.txt").exists() and not (project/"also-discarded.txt").exists()
        if invalid_kind is not None:
            assert "DISCARD-ARGUMENT" not in json.dumps(bodies[3]["input"])
        assert next(t for t in bodies[2]["tools"] if "text" in t["parameters"]["properties"])["parameters"]["properties"]["text"]["maxLength"] == 1024
        assert any("A"*3000 in i.get("arguments", "") for i in bodies[2]["input"])
        assert all(b["max_output_tokens"] == bodies[0]["max_output_tokens"] for b in bodies)
    finally:
        runtime.shutdown(); engine.close()
    assert client.is_closed()


def test_repeated_text_writes_continue_across_read_only_checks(harness):
    make, app, project, state, policy = harness
    path = project/"answer.txt"
    write = call("filesystem.write_text", {"path": str(path), "text": "same"})
    read = call("filesystem.read_text", {"path": str(path)})
    service, runtime, model = make([write, read, write, read, write, ModelResponse.text("Finished.")])
    result = execute(runtime, app, project, policy)
    assert result.status == AgentRunStatus.COMPLETED and result.model_requests == 6
    assert len(result.settled_calls) == result.capability_calls == 5
    assert sum(c.call.capability == "filesystem.write_text" for c in result.settled_calls) == 3
    assert all(item.result.success for item in result.settled_calls) and path.read_text() == "same"


def test_different_intervening_change_allows_an_operation_to_repeat(harness):
    make, app, project, state, policy = harness
    path = project/"answer.txt"
    one = call("filesystem.write_text", {"path": str(path), "text": "one"})
    two = call("filesystem.write_text", {"path": str(path), "text": "two"})
    read = call("filesystem.read_text", {"path": str(path)})
    service, runtime, model = make([one, read, two, read, one, read, ModelResponse.text("done")])
    result = execute(runtime, app, project, policy)
    assert result.status == AgentRunStatus.COMPLETED and path.read_text() == "one"
    assert result.capability_calls == 6


def test_a_new_write_can_follow_a_recovery_read(harness):
    make, app, project, state, policy = harness
    path = project/"answer.txt"
    write = call("filesystem.write_text", {"path": str(path), "text": "settled"})
    read = call("filesystem.read_text", {"path": str(path)})
    service, runtime, model = make([write, cut(), read, write, ModelResponse.text("Finished.")])
    result = execute(runtime, app, project, policy)
    assert result.status == AgentRunStatus.COMPLETED and result.output_repairs == 1
    assert result.capability_calls == len(result.settled_calls) == 3
    assert sum(c.call.capability == "filesystem.write_text" for c in result.settled_calls) == 2
    assert path.read_text() == "settled"


def test_repeated_write_can_be_followed_by_a_model_chosen_corrective_edit(harness):
    make, app, project, state, policy = harness
    path = project/"answer.txt"
    large = "prefix\n"+"A"*3000+"\nafter"
    write = call("filesystem.write_text", {"path": str(path), "text": large})
    read = call("filesystem.read_text", {"path": str(path)})
    def correct(messages):
        assert recovery_level() == 0 and messages[-1]["result"]["success"]
        return call("filesystem.edit_text", {"path": str(path), "old_text": "after", "new_text": "correct"})
    service, runtime, model = make([write, read, write, correct, ModelResponse.text("done")])
    result = execute(runtime, app, project, policy)
    assert result.status == AgentRunStatus.COMPLETED and result.output_repairs == 0
    assert path.read_text() == large[:-5]+"correct"
    assert result.capability_calls == 4 and recovery_level() == 0
