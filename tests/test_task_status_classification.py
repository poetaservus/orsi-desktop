"""Exercise fulfillment through final settlement, receipts and persisted status."""
import json
import os

import pytest

from app.agent.contracts import AgentRunStatus
from app.conversation.orchestrator import ConversationService
from app.conversation.status_dashboard import status_document
from app.conversation.store import ConversationStore
from app.inference.completion import CompletionMetadata
from app.inference.engine import InferenceEngine, InferenceUnavailable
from app.inference.protocol import ModelResponse
from app.orchestration.store import RunStore
from app.runtime.cancellation import CancellationSource
from tests.test_agent_runtime import build_runtime, capability_call, run
from tests.test_auto_compaction import pressured_messages, setup as compaction_setup
from tests.test_bounded_edit_recovery import call, edit, make_service, read


requires_windows = pytest.mark.skipif(os.name != "nt", reason="Windows host-file tool adapter")


def final(text):
    return ModelResponse.text(text).model_copy(update={"completion": CompletionMetadata(finish_reason="stop")})


def write(index, path, text, **arguments):
    return call(index, "filesystem.write_text", path=str(path), text=text, **arguments)


def deny_approval(service, ordinal):
    approvals = []

    def approve(record):
        approvals.append(record)
        service.resolve_approval(record.approval_id, len(approvals) != ordinal)

    service.set_approval_requester(approve)
    return approvals


@requires_windows
@pytest.mark.parametrize("kind,followup", [
    ("edit", None), ("write", None), ("edit", "read"), ("edit", "restore"), ("edit", "correct"),
    ("mismatch", None), ("cloud-bom", None),
])
def test_denied_restoration_uses_revision_evidence(tmp_path, make_service, kind, followup):
    path = tmp_path / "App.tsx"
    bom = b"\xef\xbb\xbf" if kind == "cloud-bom" else b""
    path.write_bytes(bom + b"old")
    reason = "Restore the baseline for the requested animation."
    denied = (write(4, path, "old", reversal_reason=reason) if kind == "write" else
              edit(4, path, "new", "unrelated" if kind == "mismatch" else "old", reversal_reason=reason))
    replies = [read(1, path, encoding="utf-8-sig"), edit(2, path, "old", "new"),
        read(3, path, encoding="utf-8-sig"), denied]
    if followup == "read":
        replies.append(read(5, path))
    elif followup:
        replies.append(edit(5, path, "new", "old" if followup == "restore" else "corrected"))
    body = "The initial edit remains saved." if followup in {None, "read"} else "Applied the correction."
    replies.append(final(body))
    service, model, _ = make_service(replies, "cloud" if kind == "cloud-bom" else "local",
                                     write_enabled=True, auto_review=False)
    approvals = deny_approval(service, 2)

    answer = service.run("Fix the animation.")
    outcome = service._turn_result
    denial = outcome.settled_calls[3].result
    assert denial.error.code.value == "permission_denied" and denial.metadata["authorization_denied"] is True
    assert outcome.execution_completed and outcome.completion.finish_reason == "stop"
    assert not outcome.completion.incomplete and not outcome.completion.local_stop_reason
    assert len(model.requests) == len(replies) == outcome.inference_requests
    assert len(approvals) == (3 if followup in {"restore", "correct"} else 2)
    unfinished = kind != "mismatch" and followup in {None, "read"}
    assert outcome.status == (AgentRunStatus.INCOMPLETE if unfinished else AgentRunStatus.COMPLETED)
    assert outcome.fulfillment == ("unfinished" if unfinished else "unknown")
    assert ("Task unfinished" in answer) == unfinished
    assert answer.endswith(body)
    assert path.read_bytes() == bom + {"restore": b"old", "correct": b"corrected"}.get(followup, b"new")

    reopened = ConversationStore(service.store.path)
    stored = reopened.turns()[-1]
    assert stored.outcome.fulfillment == outcome.fulfillment and stored.outcome.execution_completed
    assert stored.outcome.completion == outcome.completion and stored.settled_calls[3].result == denial
    assert reopened.messages()[-1]["content"] == answer
    status = reopened.status_snapshot()
    assert (status["completed"], status["failed"], status["unfinished"]) == (1, 0, int(unfinished))
    assert status["successful"] == 0 and status["fulfillment_rate"] == (0 if unfinished else None)


@requires_windows
@pytest.mark.parametrize("recovery", ["none", "correction", "independent", "alternative", "optional-denial"])
def test_verified_delivery_survives_unrelated_failures(tmp_path, make_service, recovery):
    target, optional = tmp_path / "report.txt", tmp_path / "scratch.txt"
    replies = []
    errors = []
    if recovery in {"correction", "independent", "alternative"}:
        replies.append(edit(1, target, "missing", "output", expected_sha256="invalid"))
        errors.append("invalid_arguments")
    if recovery == "independent":
        replies.append(read(2, optional))
        errors.append("not_found")
    if recovery == "alternative":
        replies.append(write(3, optional, 123))
        errors.append("invalid_arguments")
    if recovery == "optional-denial":
        replies.append(write(4, optional, "optional"))
        errors.append("permission_denied")
    body = "Delivered report.txt. An unrelated historical build failed."
    replies.extend((write(5, target, "output"), final(body)))
    service, model, _ = make_service(replies, write_enabled=True, auto_review=False)
    if recovery == "optional-denial":
        deny_approval(service, 1)

    assert service.run("Create report.txt.") == body
    outcome = service._turn_result
    assert outcome.status == AgentRunStatus.COMPLETED and outcome.fulfillment == "verified_delivery"
    assert outcome.execution_completed and len(model.requests) == len(replies) == outcome.inference_requests
    assert [item.result.error.code.value for item in outcome.settled_calls if not item.result.success] == errors
    assert target.read_bytes() == b"output" and not optional.exists()
    stats = service.store.status_snapshot()
    assert stats["successful"] == stats["completed"] == 1 and stats["fulfillment_rate"] == 100
    if recovery in {"correction", "independent", "alternative"}:
        assert stats["recovered"] == 1


@requires_windows
def test_consecutive_partial_verified_and_uncertain_deliveries(tmp_path, make_service):
    saved, missing, preexisting = (tmp_path / name for name in ("report.txt", "summary.txt", "existing.txt"))
    preexisting.write_bytes(b"prior output")
    replies = [write(1, saved, "report"), final("The report is saved. The summary remains outstanding."),
        final("Only the report is available."), write(4, missing, "summary"), final("Saved the summary."),
        read(6, preexisting), final("The file was already present.")]
    service, model, _ = make_service(replies, write_enabled=True, auto_review=False)

    partial = service.run("Create report.txt and summary.txt.")
    assert "Task unfinished" in partial and "summary.txt" in partial
    assert saved.read_bytes() == b"report" and not missing.exists()
    assert service._turn_result.status == AgentRunStatus.INCOMPLETE and service._turn_result.fulfillment == "unfinished"
    assert service.run("Create summary.txt.") == "Saved the summary."
    assert service.run("Create existing.txt.") == "The file was already present."
    assert len(model.requests) == len(replies)

    store = ConversationStore(service.store.path)
    assert [turn.outcome.fulfillment for turn in store.turns()] == ["unfinished", "verified_delivery", "unknown"]
    stats = store.status_snapshot()
    assert (stats["completed"], stats["successful"], stats["unfinished"], stats["fulfillment_unknown"]) == (3, 1, 1, 1)
    assert stats["success_rate"] == 100 and stats["fulfillment_rate"] == 50
    metrics = {row["metric"]: row["value"] for row in status_document(stats).datasets[0].rows}
    assert metrics["Task success rate"] == "50.0%" and metrics["Execution success rate"] == "100.0%"


def test_informational_chat_and_legacy_completion_remain_unverified(tmp_path):
    class Chat(InferenceEngine):
        requests = 0

        def respond(self, messages):
            self.requests += 1
            return "Failed and incomplete are examples of English adjectives."

    path = tmp_path / "chat.json"
    model = Chat()
    service = ConversationService(model, ConversationStore(path), portable_root=tmp_path)
    try:
        answer = service.run("What are some adjectives?")
        assert answer.startswith("Failed and incomplete") and model.requests == 1
        outcome = service._turn_result
        assert outcome.status == AgentRunStatus.COMPLETED and outcome.fulfillment == "unknown"
        assert outcome.execution_completed and not outcome.settled_calls
    finally:
        service.shutdown()
    historical = json.loads(path.read_text(encoding="utf-8"))
    historical["turns"][0]["outcome"].pop("fulfillment")
    path.write_text(json.dumps(historical), encoding="utf-8")
    store = ConversationStore(path)
    assert store.turns()[0].outcome.fulfillment is None and store.turns()[0].outcome.execution_completed
    stats = store.status_snapshot()
    assert (stats["completed"], stats["successful"], stats["fulfillment_unknown"]) == (1, 0, 1)
    assert stats["success_rate"] == 100 and stats["fulfillment_rate"] is None
    assert model.requests == 1


@pytest.mark.parametrize("cancelled", [False, True])
def test_stops_before_settlement_retain_execution_status(tmp_path, cancelled):
    cancellation = CancellationSource()
    replies = [capability_call(1), final("Late answer.") if cancelled else InferenceUnavailable("offline")]
    runtime, model, _, _, _ = build_runtime(tmp_path, replies)
    if cancelled:
        model.before_request[1] = lambda *_: cancellation.cancel()
    try:
        result = run(runtime, tmp_path, cancellation=cancellation.token)
        assert result.status == (AgentRunStatus.CANCELLED if cancelled else AgentRunStatus.MODEL_UNAVAILABLE)
        assert not result.execution_completed and result.fulfillment is None
        assert result.settled_calls[0].result.success and len(model.requests) == len(replies)
    finally:
        runtime.shutdown()


def test_extended_task_recovers_then_settles_without_a_review_request(tmp_path):
    replies = [capability_call(0, arguments={"value": 1}),
        *(capability_call(index, value=str(index)) for index in range(1, 137)), final("Processed all entries.")]
    runtime, model, _, _, _ = build_runtime(tmp_path, replies)
    runtime._run_store_factory = lambda _: RunStore()
    try:
        outcome = run(runtime, tmp_path)
        assert outcome.status == AgentRunStatus.COMPLETED and outcome.fulfillment == "unknown"
        assert outcome.execution_completed and outcome.semantic_corrections == 1
        assert outcome.settled_calls[0].result.error.code.value == "invalid_arguments"
        assert all(item.result.success for item in outcome.settled_calls[1:])
        assert len(model.requests) == len(replies) == outcome.inference_requests
    finally:
        runtime.shutdown()


def test_natural_settlement_after_compaction_keeps_its_request_count(compaction_setup):
    make, _, _, _ = compaction_setup
    runtime, model, args = make([final("Finished the response.")])
    outcome = runtime.run(pressured_messages(), **args)
    assert outcome.status == AgentRunStatus.COMPLETED and outcome.fulfillment == "unknown"
    assert outcome.execution_completed and outcome.completion.finish_reason == "stop"
    assert outcome.context_compactions == len(model.summaries) == 1
    assert len(model.requests) == outcome.model_requests == 1 and outcome.inference_requests == 2
