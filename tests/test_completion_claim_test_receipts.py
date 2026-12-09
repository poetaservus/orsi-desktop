"""Honest test disclaimers and explicit JavaScript test receipts remain distinct."""
import json

import pytest

from app.agent.contracts import AgentRunStatus
from app.conversation.store import ConversationStore
from app.inference.completion import CompletionText
from app.inference.request_report import request_report
from app.inference.protocol import ModelResponse
from app.orchestration.completion_claims import unsupported_claim_details, unsupported_claims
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
def test_runtime_accepts_a_truthful_answer_about_checks(harness, corrected):
    make, app, project, state, policy = harness
    _, runtime, model = make([ModelResponse.text(corrected)])
    result = runtime.run([{"role": "user", "content": "Report the actual checks and limitations."}],
        **run_arguments(app, project, policy))
    assert result.status == AgentRunStatus.COMPLETED, result.message
    assert result.assistant_text == corrected
    assert len(model.requests) == 1 and result.capability_calls == 0
    assert not result.completion.unverified_claims
    saved = json.loads(next((state / "runs_v2").glob("*.json")).read_text())
    assert saved["state"] == "completed"


def test_runtime_flags_an_unsupported_claim_with_no_tool_errors(harness):
    make, app, project, _, policy = harness
    answer = "Tests passed with no failures."
    _, runtime, model = make([ModelResponse.text(answer)])
    result = runtime.run([{"role": "user", "content": "Report the actual checks and limitations."}],
        **run_arguments(app, project, policy))
    assert result.status == AgentRunStatus.COMPLETED
    assert result.completion.unverified_claims == ("completed_tests",)
    assert result.assistant_text == answer
    assert result.completion.unverified_statements == (answer,)
    assert len(model.requests) == 1 and result.capability_calls == 0


@pytest.mark.parametrize("request_limit", [1, None])
def test_runtime_reports_unverified_completion_when_checks_have_no_receipt(harness, request_limit):
    make, app, project, state, policy = harness
    answer = "Checks completed."
    _, runtime, model = make([ModelResponse.text(answer)])
    if request_limit is not None:
        runtime.limits = runtime.limits.model_copy(update={"cloud_max_model_requests": request_limit})
    result = runtime.run([{"role": "user", "content": "Report the actual checks and limitations."}],
        **run_arguments(app, project, policy))

    assert result.status == AgentRunStatus.COMPLETED and result.fulfillment == "unknown"
    assert result.assistant_text == answer
    assert result.completion.unverified_statements == (answer,)
    assert len(model.requests) == 1 and result.capability_calls == 0
    report = request_report(result.completion)
    assert json.loads(report)["turn"]["unverified_claims"] == ["completed_checks"]
    assert answer not in report
    saved = json.loads(next((state / "runs_v2").glob("*.json")).read_text())
    assert saved["result"]["completion"]["unverified_claims"] == ["completed_checks"]


def test_unsupported_pass_claim_preserves_reply_in_chat_and_saved_history(harness, qt_app):
    from app.ui.chat import ChatView
    from app.ui.worker import ConversationWorker

    make, _, project, _, _ = harness
    source = project / "answer.txt"
    proposal = "I saved the edit. Checks passed. You can reopen the file."
    service, _, model = make([call("filesystem.write_text", {"path": str(source), "text": "finished edit"}),
        ModelResponse.text(proposal)])
    worker = ConversationWorker(service, "Write finished edit to the disposable file and report the checks.")
    delivered, failed = [], []
    worker.finished.connect(delivered.append)
    worker.failed.connect(failed.append)
    worker.run()

    assert not failed
    answer, = delivered
    assert str(answer) == proposal
    assert answer.completion.unverified_claims == ("passed_checks",)
    assert answer.completion.unverified_statements == ("Checks passed.",)
    assert source.read_text() == "finished edit"
    assert len(model.requests) == 2

    reopened = ConversationStore(service.store.path)
    turn = reopened.turns()[-1]
    assert turn.outcome.status == AgentRunStatus.COMPLETED and turn.outcome.assistant_text == answer
    assert len(turn.settled_calls) == 1
    message = reopened.visible_messages()[-1]
    assert not message.stopped and message.content == answer
    assert message.completion.unverified_statements == answer.completion.unverified_statements
    assert reopened.messages()[-1]["content"] == proposal
    assert reopened.agent_messages()[-1]["content"].endswith(
        "Tool receipts did not verify all claims about passed checks in this reply.")
    chat = ChatView()
    try:
        chat.add_message("Agent", CompletionText(message.content, message.completion), message.stopped)
        view = chat._messages[-1]
        assert "Checks passed." in view.completion_label.text()
        assert "I saved the edit." not in view.completion_label.text()
        assert "You can reopen the file." not in view.completion_label.text()
        assert "I saved the edit." in view.label.text()
    finally:
        chat.close()


@pytest.mark.parametrize("answer", ["12 tests completed. All 12 tests passed.",
                                    "12 tests completed and all 12 tests passed."])
def test_flag_only_the_unsupported_pass_when_the_same_receipt_confirms_completion(answer):
    failed_test = receipt("shell.run", {"command": "cargo test"},
        {"command_completed": True, "command_succeeded": False, "exit_code": 1,
         "stop_reason": None, "owned_processes_released": True})
    supported_build = receipt("project.verify", {"kind": "build"}, {"passed": True})
    actual = unsupported_claim_details(answer + " Build completed.", [failed_test, supported_build])
    assert list(actual) == ["completed tests"]
    statement, = actual["completed tests"]
    assert statement.casefold() == "all 12 tests passed."
