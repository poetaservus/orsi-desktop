"""Honest test disclaimers and explicit JavaScript test receipts remain distinct."""
import json

import pytest

from app.agent.contracts import AgentRunStatus
from app.conversation.store import ConversationStore
from app.inference.completion import CompletionText
from app.inference.request_report import request_report
from app.inference.protocol import ModelResponse
from app.orchestration.completion_claims import unsupported_claims
from tests.test_completion_claims import receipt, shell, SESSION
from tests.test_completion_state import qt_app
from tests.test_t3_orchestration import call, harness, run_arguments


@pytest.mark.parametrize("answer", [
    "No tests were completed.",
    "No automated tests completed.",
    "No tests passed.",
    "Updated the file. No tests were completed.",
])
def test_negated_test_assertions_do_not_claim_success(answer):
    saved = receipt("filesystem.write_text", {"path": "sample.py"}, {"changed": True})
    assert unsupported_claims(answer, [saved]) == ()


@pytest.mark.parametrize("answer", [
    "No tests run (build passed).",
    "No tests were completed, but build passed.",
    "No automated tests passed; build completed.",
])
def test_negated_tests_preserve_independent_build_claims(answer):
    build = receipt("project.verify", {"kind": "build"}, {"passed": True})
    assert unsupported_claims(answer, [build]) == ()
    assert unsupported_claims(answer, []) == ("passed checks",)


@pytest.mark.parametrize("answer", [
    "Tests passed with no failures.",
    "No failures: tests passed.",
    "No tests were skipped; tests passed.",
    "No tests were completed, but checks passed.",
    "No tests completed; tests passed.",
])
def test_no_elsewhere_does_not_hide_a_positive_claim(answer):
    expected = "passed checks" if "checks passed" in answer else "completed tests"
    assert unsupported_claims(answer, []) == (expected,)


@pytest.mark.parametrize("command", [
    "npm run test:unit",
    "pnpm test:integration",
    "yarn run test:unit",
    "node --test tests/sample.test.js",
    "npx playwright test",
    "npx vitest run",
])
def test_explicit_javascript_tests_need_successful_current_terminal_receipts(command):
    assert unsupported_claims("Tests passed.", [shell(command)]) == ()
    assert unsupported_claims("Tests passed.", [shell(), shell(command, passed=False)]) == ("completed tests",)
    assert unsupported_claims("Tests passed.", [shell(command, completed=False)]) == ("completed tests",)
    changed = receipt("filesystem.write_text", {"path": "sample.js"}, {"changed": True})
    assert unsupported_claims("Tests passed.", [shell(command), changed]) == ("completed tests",)
    started = shell(command, completed=False, session=SESSION)
    done = shell(action="status", session=SESSION)
    assert unsupported_claims("Tests passed.", [started, done]) == ()


@pytest.mark.parametrize("command", [
    "npm install test:unit",
    "npm run test-helper",
    "node sample.js --test",
    "node -e \"console.log('node --test')\"",
    "npx playwright install",
    "npx vitest --help",
    "Write-Output 'npx playwright test'",
])
def test_javascript_names_and_examples_are_not_test_receipts(command):
    assert unsupported_claims("Tests passed.", [shell(command)]) == ("completed tests",)


@pytest.mark.parametrize("corrected", ["No tests were completed.", "No automated tests passed."])
def test_runtime_accepts_an_honest_negated_correction(harness, corrected):
    make, app, project, state, policy = harness
    _, runtime, model = make([ModelResponse.text("Tests passed."), ModelResponse.text(corrected)])
    result = runtime.run([{"role": "user", "content": "Report the actual checks and limitations."}],
        **run_arguments(app, project, policy))
    assert result.status == AgentRunStatus.COMPLETED, result.message
    assert result.assistant_text.startswith(corrected + "\n\n**Verification limits**")
    assert len(model.requests) == 2 and result.capability_calls == 0
    assert not result.completion.unverified_claims
    saved = json.loads(next((state / "runs_v2").glob("*.json")).read_text())
    assert saved["state"] == "completed"


def test_runtime_still_stops_a_repeated_positive_claim_with_no_failures(harness):
    make, app, project, _, policy = harness
    answer = "Tests passed with no failures."
    _, runtime, model = make([ModelResponse.text(answer), ModelResponse.text(answer)])
    result = runtime.run([{"role": "user", "content": "Report the actual checks and limitations."}],
        **run_arguments(app, project, policy))
    assert result.status == AgentRunStatus.INCOMPLETE
    assert result.completion.unverified_claims == ("completed_tests",)
    assert len(model.requests) == 2 and result.capability_calls == 0


@pytest.mark.parametrize("request_limit", [1, None])
def test_runtime_reports_unverified_completion_when_checks_have_no_receipt(harness, request_limit):
    make, app, project, state, policy = harness
    answer = "Checks completed."
    _, runtime, model = make([ModelResponse.text(answer), ModelResponse.text(answer)])
    if request_limit is not None:
        runtime.limits = runtime.limits.model_copy(update={"cloud_max_model_requests": request_limit})
    result = runtime.run([{"role": "user", "content": "Report the actual checks and limitations."}],
        **run_arguments(app, project, policy))

    assert result.status == AgentRunStatus.INCOMPLETE and result.assistant_text is None
    assert "completed checks" in result.message
    assert "No tool results were recorded for this turn." in result.partial_text
    assert "check completion" in result.partial_text
    assert len(model.requests) == (request_limit or 2) and result.capability_calls == 0
    assert json.loads(request_report(result.completion))["final"]["unverified_claims"] == ["completed_checks"]
    saved = json.loads(next((state / "runs_v2").glob("*.json")).read_text())
    assert saved["result"]["completion"]["unverified_claims"] == ["completed_checks"]


def test_repeated_pass_claim_delivers_recorded_results_to_chat_and_saved_history(harness, qt_app):
    from app.ui.chat import ChatView
    from app.ui.worker import ConversationWorker

    make, _, project, _, _ = harness
    source = project / "answer.txt"
    proposal = "Checks passed. Rejected model text."
    service, _, model = make([call("filesystem.write_text", {"path": str(source), "text": "finished edit"}),
        ModelResponse.text(proposal), ModelResponse.text(proposal)])
    worker = ConversationWorker(service, "Write finished edit to the disposable file and report the checks.")
    delivered, failed = [], []
    worker.finished.connect(delivered.append)
    worker.failed.connect(failed.append)
    worker.run()

    assert not failed
    answer, = delivered
    assert "Successful file operations: 1" in answer
    assert "Rejected model text" not in answer and str(source) in answer
    assert "**Verification limits**" in answer
    assert answer.completion.unverified_claims == ("passed_checks",)
    assert source.read_text() == "finished edit"
    assert len(model.requests) == 3

    reopened = ConversationStore(service.store.path)
    turn = reopened.turns()[-1]
    assert turn.outcome.status == AgentRunStatus.INCOMPLETE and turn.outcome.partial_text == answer
    assert len(turn.settled_calls) == 1
    message = reopened.visible_messages()[-1]
    assert message.stopped and message.content == answer
    chat = ChatView()
    try:
        chat.add_message("Agent", CompletionText(message.content, message.completion), message.stopped)
        view = chat._messages[-1]
        assert "Verification incomplete" in view.completion_label.text()
        assert "Successful file operations" in view.label.text()
    finally:
        chat.close()
