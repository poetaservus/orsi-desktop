"""A completed browser inspection is an operation receipt, not a test verdict."""
import json

import pytest

from app.agent.contracts import AgentRunStatus
from app.capabilities.contracts import CapabilityErrorCode as Code
from app.inference.completion import CompletionMetadata
from app.inference.protocol import ModelResponse
from app.inference.request_report import request_report
from app.orchestration.completion_claims import unsupported_claims
from app.orchestration.store import command_identity
from app.security.host_access import HostAccessPolicy
from tests.test_completion_claims import receipt
from tests.test_t3_inspection_followthrough import inspector, image_messages
from tests.test_t3_orchestration import call, run_arguments


PROMPT = ("in dark mode make the grid almost the same color as the background, and only change parts "
          "of it to the current light color that are interacting with the cursor")


def inspected(**changes):
    return receipt("project.inspect", {"kind": "browser"},
        {"inspection_complete": True, "owned_processes_released": True, "evidence_version": 2,
         "visual_verification_status": "requires_review", **changes})


@pytest.mark.parametrize("answer", ["Browser check completed.", "Visual verification completed.",
    "Browser checks are complete.", "Updated the dark-mode grid. Browser check completed."])
def test_production_inspection_receipt_supports_completion_without_a_passed_flag(answer):
    saved = receipt("filesystem.write_text", {"path": "grid.css"}, {"sha256": "a" * 64})
    assert unsupported_claims(answer, [saved, inspected()], request_text=PROMPT) == ()


@pytest.mark.parametrize("evidence", [[], [inspected(inspection_complete=False)],
    [inspected(owned_processes_released=False)],
    [receipt("project.inspect", {}, error=Code.INVALID_OUTPUT)],
    [receipt("project.verify", {"kind": "build"}, {"passed": True})]])
def test_inspection_completion_needs_its_own_completed_released_receipt(evidence):
    assert unsupported_claims("Browser check completed.", evidence) == ("completed inspection",)


@pytest.mark.parametrize("answer,missing", [("Tests passed.", "completed tests"),
    ("Visual checks passed.", "passed checks")])
def test_inspection_completion_does_not_invent_a_pass_verdict(answer, missing):
    assert unsupported_claims(answer, [inspected()]) == (missing,)


def test_inspection_and_test_or_build_claims_are_evaluated_separately():
    build = receipt("project.verify", {"kind": "build"}, {"passed": True})
    tests = receipt("project.verify", {"kind": "test"}, {"passed": True})
    assert unsupported_claims("Build completed. Browser check completed.", [build, inspected()]) == ()
    assert unsupported_claims("Tests passed. Browser check completed.", [tests, inspected()]) == ()
    assert unsupported_claims("Tests passed. Browser check completed.", [tests]) == ("completed inspection",)
    assert unsupported_claims("Tests passed. Browser check completed.", [inspected()]) == ("completed tests",)
    assert unsupported_claims("Visual checks passed.", [build, inspected()]) == ("passed checks",)


@pytest.mark.parametrize("answer", ["UI build completed.", "Build passed (no automated tests were run).",
    "Checks completed for ui.css."])
def test_ui_words_or_non_test_disclaimers_do_not_reclassify_a_build(answer):
    build = receipt("project.verify", {"kind": "build"}, {"passed": True})
    assert unsupported_claims(answer, [build]) == ()


def test_style_change_does_not_require_unrequested_tests_or_browser_execution():
    saved = receipt("filesystem.write_text", {"path": "grid.css"}, {"sha256": "a" * 64})
    assert unsupported_claims("Updated the dark-mode grid. Tests were not run. Visual review remains unverified.",
        [saved], request_text=PROMPT) == ()


def test_source_changes_require_a_new_inspection_but_denial_does_not():
    changed = receipt("filesystem.write_text", {"path": "grid.css"}, {"sha256": "b" * 64})
    denied = receipt("filesystem.write_text", {"path": "grid.css"}, error=Code.PERMISSION_DENIED)
    assert unsupported_claims("Browser check completed.", [inspected(), changed]) == ("completed inspection",)
    assert unsupported_claims("Browser check completed.", [inspected(), denied]) == ()
    assert unsupported_claims("Browser check completed.", [inspected(), changed, inspected()]) == ()


@pytest.mark.parametrize("final", ["Updated the dark-mode grid. Browser check completed.",
    "Updated the dark-mode grid. Tests passed."])
def test_t3_correction_uses_realistic_inspection_contract_and_reports_actual_rejection(inspector, monkeypatch, final):
    runtime, model, tool, args, _, approvals, executions, _, app, project = inspector()
    original = tool.execute
    def production_shape(arguments, context):
        result = original(arguments, context)
        result.pop("passed")  # The production capability does not return this field.
        result["owned_processes_released"] = True
        return result
    monkeypatch.setattr(tool, "execute", production_shape)
    source = project / "grid.css"
    source.write_text("body { background: #111; }")
    def correction(messages):
        assert image_messages(messages), "inspection pixels must reach the provider"
        return ModelResponse.text(final)
    model.responses = iter([call("filesystem.write_text", {"path": str(source), "text": "body { background: #121212; }"}, "write"),
        call("project.inspect", args, "inspect"), ModelResponse.text("Updated the dark-mode grid. Visual checks passed."), correction])
    policy = HostAccessPolicy.full_local(application_root=app, user_home=app.parent, acknowledged=True)
    result = runtime.run([{"role": "user", "content": PROMPT}], **run_arguments(app, project, policy))
    assert len(model.requests) == 4 and result.capability_calls == 2
    assert len(approvals) == 2 and len(executions) == 1
    assert source.read_text() == "body { background: #121212; }"
    if "Tests passed" not in final:
        assert result.status == AgentRunStatus.COMPLETED, result.message
        assert result.assistant_text.startswith(final + "\n\n") and str(source) in result.assistant_text
    else:
        assert result.status == AgentRunStatus.INCOMPLETE
        assert "completed tests" in result.message
        report = json.loads(request_report(result.completion, result.completion_history))
        assert report["final"]["unverified_claims"] == ["passed_checks", "completed_tests"]
        assert str(project) not in json.dumps(report) and "grid.css" not in json.dumps(report)
        identity = command_identity("chat", "turn-1")
        reopened = runtime._run_store_factory(identity)
        try:
            assert not reopened.begin(identity, create=False)
            assert reopened.record.result.completion.unverified_claims == ("passed_checks", "completed_tests")
        finally:
            reopened.close()


def test_claim_diagnostics_are_allowlisted_and_legacy_metadata_has_no_claims():
    assert json.loads(request_report(CompletionMetadata()))["final"]["unverified_claims"] == []
    forged = CompletionMetadata().model_copy(update={"unverified_claims":
        ("completed_inspection", "PRIVATE C:/secret/file sk-proj-secret", {"arguments": "private"})})
    report = request_report(forged)
    assert json.loads(report)["final"]["unverified_claims"] == ["completed_inspection"]
    assert "PRIVATE" not in report and "arguments" not in report and "sk-proj" not in report
