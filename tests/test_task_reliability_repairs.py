"""Six audited regressions, using disposable files and stand-in provider replies."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from app.agent.contracts import AgentRunStatus, SettledCall
from app.capabilities.contracts import CapabilityResult
from app.conversation.recovery import recover_context_request
from app.conversation.result_grounding import grounded_text_read_answer
from app.inference.openai_metrics import RequestMeasurement, safe_metrics_event
from app.inference.openai_rate_limits import OpenAIRatePacer
from app.inference.protocol import ModelCapabilityCall, ModelResponse
from app.orchestration.completion_claims import unsupported_claims
from app.orchestration.read_progress import ReadProgress
from app.settings.cloud import load_cloud_config
from tests.test_context_recovery import CharacterModel
from tests.test_file_task_reports import read_result
from tests.test_long_conversation_context import settle
from tests.test_openai_phase1 import response, sse_response
from tests.test_openai_rate_limits import Clock, headers, limits
from tests.test_openai_streaming import MESSAGES, make_engine
from tests.test_t3_orchestration import call, harness


def test_application_imports_in_a_fresh_process_without_test_import_order():
    result = subprocess.run([sys.executable, "-B", "-c", "import app.startup"],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, timeout=20)
    assert result.returncode == 0, result.stderr.decode("utf-8", errors="replace")


def test_roomy_cloud_request_retires_old_source_without_changing_receipts_or_pairs():
    class Roomy(CharacterModel):
        context_length = 1_050_000
        max_response_tokens = 128_000
        supports_openai_context = True
        @staticmethod
        def count_context_message_tokens(messages):
            return len(json.dumps(messages)) // 4
    old = settle(1, text="obsolete source" * 5000)
    write = settle(2, capability="filesystem.write_text", revision="b" * 64)
    current = settle(3, text="current source", revision="b" * 64)
    messages = [{"role": "user", "content": "Keep this exact instruction"},
                *old.messages(), *write.messages(), *current.messages()]
    before = deepcopy(messages)
    recovered = recover_context_request(Roomy(), messages, projection_enabled=False)
    assert recovered.budget.fits and recovered.projected_results == 1
    assert messages == before
    assert recovered.messages[2]["result"]["output"]["source_retired"] is True
    assert recovered.messages[-1]["result"]["output"]["text"] == "current source"
    assert [m for m in recovered.messages if "capability_calls" in m] == [m for m in before if "capability_calls" in m]


def test_active_run_retires_source_after_write_but_keeps_original_durable_receipt(harness):
    make, app, project, state, policy = harness
    path = str(project / "answer.txt")
    def finish(messages):
        reads = [m["result"]["output"] for m in messages if m.get("role") == "capability"
                 and m["result"]["capability"] == "filesystem.read_text"]
        assert len(reads) == 1 and reads[0]["source_retired"] and "text" not in reads[0]
        return ModelResponse.text("Updated the file.")
    service, runtime, model = make([call("filesystem.read_text", {"path": path}, "r"),
        call("filesystem.write_text", {"path": path, "text": "after"}, "w"), finish])
    assert service.run("Update the file at " + path) == "Updated the file."
    assert service._turn_result.settled_calls[0].result.output["text"] == "before"
    reopened = type(service.store)(service.store.path)
    assert reopened.turns()[-1].settled_calls[0].result.output["text"] == "before"


def test_alternating_reads_remain_available_through_model_completion(harness):
    make, app, project, state, policy = harness
    a, b = project / "answer.txt", project / "other.txt"
    b.write_text("other", encoding="utf-8")
    responses = [call("filesystem.read_text", {"path": str([a, b][i % 2])}, f"r-{i}") for i in range(128)]
    service, runtime, model = make([*responses, ModelResponse.text("Done")])
    result = runtime.run([{"role": "user", "content": "Inspect these two files"}], session_id="cycle",
        turn_id="turn-1", portable_root=app, allowed_read_roots=(project,), host_access_policy=policy)
    assert result.status == AgentRunStatus.COMPLETED
    assert result.capability_calls == 128 and result.model_requests == 129
    assert len(result.settled_calls) == 128 and all(item.result.success for item in result.settled_calls)


def observation(path="a", *, revision="a", offset=0, capability="filesystem.read_text", operation=None):
    c = ModelCapabilityCall(provider_call_id="provider", capability=capability, arguments={"path": path, "offset": offset})
    r = CapabilityResult(call_id="receipt", capability=capability, success=True, duration_ms=123,
        output={"path": path, "sha256": revision, "offset": offset, "operation": operation})
    return c, r


def test_read_progress_allows_new_pages_revisions_and_real_edits_but_not_noop_writes():
    tracker = ReadProgress(4)
    for offset in range(20):
        assert not tracker.observe(*observation(offset=offset), is_read=True)
    for revision in ("b", "c", "d"):
        assert not tracker.observe(*observation(revision=revision), is_read=True)
    # An identical successful write cannot renew the allowance.
    for i in range(4):
        assert not tracker.observe(*observation(revision="d", capability="filesystem.write_text"), is_read=False)
        assert tracker.observe(*observation(revision="d"), is_read=True) == (i == 3)
    assert not tracker.observe(*observation(revision="e", capability="filesystem.edit_text"), is_read=False)
    assert not tracker.observe(*observation(revision="e"), is_read=True)


@pytest.mark.parametrize("user_text", [
    "Read first.py and second.py, then tell me which one implements authentication.",
    "Read first.py and second.py, then report that both were read.",
    "Show both files.",
])
def test_multi_file_answer_is_not_replaced_with_last_file(user_text):
    first = read_result()
    second = (first[0].model_copy(update={"arguments": {"path": "second.py"}}), first[1])
    assert grounded_text_read_answer(user_text, "Authentication is in first.py.", [first, second]) is None


@pytest.mark.parametrize("user_text", ["Read main.py, then tell me which function handles authentication.",
    "Read main.py and report whether it is complete."])
def test_single_source_analysis_answer_is_preserved(user_text):
    assert grounded_text_read_answer(user_text, "The handler is authenticate().", [read_result()]) is None


def test_remaining_api_capacity_fits_a_useful_reply_without_waiting_or_changing_profile(make_engine):
    clock, bodies = Clock(), []
    settings = load_cloud_config().model_copy(update={"rate_limits": limits()})
    def handle(request):
        bodies.append(json.loads(request.content))
        return sse_response(response())
    engine = make_engine(handle, **settings.model_dump())
    pacer = engine._rate_pacer = OpenAIRatePacer(limits(), clock=clock, sleep=clock.sleep)
    pacer.observe(engine.active_model, headers("tokens", 200_000, 50_000, "60s"))
    answer = engine.respond(MESSAGES)
    allowance = bodies[0]["max_output_tokens"]
    assert 16_384 <= allowance < 50_000 and not clock.waits
    assert engine.max_response_tokens == 128_000
    assert answer.completion.request_metrics.configured_output_tokens == 128_000
    assert answer.completion.request_metrics.effective_output_tokens == allowance
    assert sum(entry.tokens for entry in pacer.budgets[engine.active_model].ledger) <= 50_000


def test_capacity_floor_waits_instead_of_forcing_a_tiny_reply_and_honors_project_limit():
    clock = Clock()
    pacer = OpenAIRatePacer(limits(), clock=clock, sleep=clock.sleep)
    model = "gpt-6-luna"
    pacer.observe(model, headers("tokens", 200_000, 10_000, "60s"))
    assert pacer.output_allowance(model, 6_256, 128_000) == 128_000
    pacer.observe(model, headers("project-tokens", 100_000, 90_000, "60s"))
    assert pacer.output_allowance(model, 6_256, 128_000) == 93_744
    clock.now = 61
    assert pacer.output_allowance(model, 6_256, 128_000) == 128_000
    assert pacer.output_allowance("unknown", 6_256, 128_000) == 128_000
    assert pacer.output_allowance(model, 6_256, 4096) == 4096


@pytest.mark.parametrize("model", ["gpt-6.1-terra", "gpt-6-astra"])
def test_public_model_metrics_survive_sanitization_but_private_echo_does_not(model):
    metrics = RequestMeasurement().finish("completed", model=model, echoed_model=model,
        configured_output_tokens=128_000, effective_output_tokens=43_744)
    event = safe_metrics_event(metrics.model_dump())
    assert event["model"] == event["echoed_model"] == model
    assert safe_metrics_event({**event, "echoed_model": "private-secret-model"})["echoed_model"] is None


def test_unsupported_no_tool_completion_gets_one_correction_then_stops(harness):
    make, app, project, state, policy = harness
    claim = "The requested file changes and tests are complete."
    service, runtime, model = make([ModelResponse.text(claim), ModelResponse.text(claim)])
    result = runtime.run([{"role": "user", "content": "Make the requested changes to two files and run the tests."}],
        session_id="claim", turn_id="turn-1", portable_root=app, allowed_read_roots=(project,), host_access_policy=policy)
    assert result.status == AgentRunStatus.INCOMPLETE and result.assistant_text is None
    assert result.model_requests == 2 and result.capability_calls == 0
    assert "without supporting current tool receipts" in model.requests[-1][0][-1]["content"]


def test_claim_correction_can_report_blocker_without_forcing_tools(harness):
    make, app, project, state, policy = harness
    service, runtime, model = make([ModelResponse.text("Tests passed."),
        ModelResponse.text("I could not run the tests because no test project was supplied.")])
    result = runtime.run([{"role": "user", "content": "Run the tests"}], session_id="claim",
        turn_id="turn-1", portable_root=app, host_access_policy=policy)
    assert result.status == AgentRunStatus.COMPLETED and result.capability_calls == 0
    assert "could not run" in result.assistant_text


def test_question_about_prior_changes_does_not_trigger_new_operations(harness):
    make, app, project, state, policy = harness
    answer = "Updated a.py. Tests passed."
    service, runtime, model = make([ModelResponse.text(answer)])
    result = runtime.run([{"role": "user", "content": "What did you change?"}], session_id="history",
        turn_id="turn-1", portable_root=app, host_access_policy=policy)
    assert result.status == AgentRunStatus.COMPLETED and result.assistant_text == answer
    assert result.model_requests == 1 and result.capability_calls == 0


def receipt(name, output, arguments=None, success=True):
    c = ModelCapabilityCall(provider_call_id="p", capability=name, arguments=arguments or {})
    r = CapabilityResult(call_id="r", capability=name, success=success, output=output, duration_ms=0)
    return SettledCall(provider_message_id="m", call=c, result=r)


def test_passed_check_claim_needs_current_matching_receipt():
    passed = receipt("project.verify", {"passed": True}, {"kind": "test"})
    saved = receipt("filesystem.write_text", {"path": "a.py", "sha256": "b" * 64})
    assert unsupported_claims("Updated a.py. Tests passed.", [saved, passed]) == ()
    assert unsupported_claims("Updated a.py. Tests passed.", [passed, saved]) == ("completed tests",)
    assert unsupported_claims("Tests passed.", [receipt("project.verify", {"passed": False}, {"kind": "test"})])
    assert unsupported_claims("Tests passed.", [receipt("project.verify", {"passed": True}, {"kind": "build"})])
    assert unsupported_claims("Tests passed.", [receipt("shell.run", {"command_completed": True,
        "command_succeeded": True}, {"command": "Get-Location"})])
    assert unsupported_claims("Tests passed.", [], request_text="Fix the files, then report what did you change.")


@pytest.mark.parametrize("answer", ["I have not changed any files. Tests were not run.",
    "If tests pass, you can save the file.", "You should run the tests.",
    '> Tests passed.\nThis was the earlier claim.', 'Example:\n```text\nTests passed.\n```',
    'The answer is 42.'])
def test_normal_answers_negation_and_examples_need_no_operation_receipts(answer):
    assert unsupported_claims(answer, []) == ()
