"""Check approved revision changes and receipt-backed durable task goals."""
from hashlib import sha256
import json
import os

import pytest
from pydantic import ValidationError

from app.agent.contracts import AgentRunStatus
from app.agent.goals import TaskGoal, evidence_report
from app.conversation.store import ConversationStore, TurnHistoryError
from app.inference.protocol import ModelResponse
from tests.test_bounded_edit_recovery import make_service, read, edit, call


pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows host-write adapter")


def explained(response, text="The fresh source shows an unmet requirement; restore the original value before the remaining fix."):
    return response.model_copy(update={"assistant_text": text})


@pytest.mark.parametrize("mode", ["local", "cloud"])
@pytest.mark.parametrize("bom", [b"", b"\xef\xbb\xbf"])
def test_first_reversal_uses_approval_and_can_finish(tmp_path, make_service, mode, bom):
    path = tmp_path / "main.py"
    path.write_bytes(bom + b"old\r\nkeep\r\n")
    service, model, approvals = make_service([read(1, path, encoding="utf-8-sig"),
        edit(2, path, "old", "new"), read(3, path, encoding="utf-8-sig"),
        edit(4, path, "new", "old"), read(5, path, encoding="utf-8-sig"),
        ModelResponse.text("Restored the requested value. Tests unrun.")], mode)
    answer = service.run("Change the value in main.py and keep the other line.")
    outcome = service._turn_result
    assert len(approvals) == 2 and path.read_bytes() == bom + b"old\r\nkeep\r\n"
    assert outcome.status == AgentRunStatus.COMPLETED and outcome.semantic_corrections == 0
    assert outcome.settled_calls[3].result.success
    assert answer == "Restored the requested value. Tests unrun."
    goal = service.store.turns()[-1].goal
    assert goal.state == "reported_unverified" and goal.behaviour_verified is False
    item = goal.artifacts[0]
    assert item.saved_sha256 == sha256(path.read_bytes()).hexdigest()
    assert item.source_check_call_id == outcome.settled_calls[4].result.call_id
    assert service.store.turns()[-1].goal == goal
    restored = ConversationStore(service.store.path)
    assert restored.turns()[-1].goal == goal
    assert restored.turns()[-1].outcome.goal == goal and len(model.requests) == 6


def test_explained_rollback_is_still_approved(tmp_path, make_service):
    path = tmp_path / "main.py"
    path.write_bytes(b"old")
    service, _, approvals = make_service([read(1, path), edit(2, path, "old", "new"),
        read(3, path), explained(edit(4, path, "new", "old")),
        edit(5, path, "old", "final"), read(6, path), ModelResponse.text("Changed main.py; tests unrun.")])
    service.run("Fix main.py.")
    outcome = service._turn_result
    assert outcome.status == AgentRunStatus.COMPLETED and len(approvals) == 3
    assert path.read_bytes() == b"final" and outcome.semantic_corrections == 0
    assert service.store.turns()[-1].goal.artifacts[0].source_check_call_id == outcome.settled_calls[-1].result.call_id


@pytest.mark.parametrize("mode", ["local", "cloud"])
@pytest.mark.parametrize("capability", ["filesystem.edit_text", "filesystem.write_text"])
def test_tool_only_rollback_can_supply_reason_and_request_normal_approval(
        tmp_path, make_service, mode, capability):
    path = tmp_path / "App.tsx"
    path.write_bytes(b"disabled")

    def change(index, old, new, **arguments):
        if capability == "filesystem.edit_text":
            return edit(index, path, old, new, **arguments)
        return call(index, capability, path=str(path), text=new, **arguments)

    service, _, approvals = make_service([read(1, path), change(2, "disabled", "broken"),
        read(3, path), read(4, path),
        change(5, "broken", "disabled", reversal_reason="Restore the baseline before re-enabling the animation."),
        read(6, path), change(7, "disabled", "enabled"), read(8, path),
        ModelResponse.text("Re-enabled the animation; source checked, runtime checks unrun.")],
        mode, write_enabled=capability == "filesystem.write_text")
    service.run("great. currently the first section animation is disabled, can you re-enable it?\\")
    outcome = service._turn_result
    assert outcome.status == AgentRunStatus.COMPLETED
    assert path.read_bytes() == b"enabled" and len(approvals) == 3
    assert outcome.semantic_corrections == 0
    assert outcome.settled_calls[4].result.output["sha256"] == sha256(b"disabled").hexdigest()
    assert outcome.settled_calls[5].result.success and outcome.settled_calls[6].result.success


def test_identical_reads_after_approved_reversal_can_continue(tmp_path, make_service):
    path = tmp_path / "App.tsx"
    path.write_bytes(b"old")
    service, _, approvals = make_service([read(1, path), edit(2, path, "old", "new"),
        read(3, path), read(4, path), edit(5, path, "new", "old"),
        read(6, path), read(7, path), read(8, path), ModelResponse.text("Finished.")])
    service.run("Fix the animation.")
    outcome = service._turn_result
    assert outcome.status == AgentRunStatus.COMPLETED
    assert len(outcome.settled_calls) == 8 and outcome.settled_calls[-1].result.success
    assert path.read_bytes() == b"old" and len(approvals) == 2


def test_tool_only_rollback_reason_does_not_bypass_denied_approval(tmp_path, make_service):
    path = tmp_path / "App.tsx"
    path.write_bytes(b"old")
    service, _, _ = make_service([read(1, path), edit(2, path, "old", "new"), read(4, path),
        edit(5, path, "new", "old", reversal_reason="Restore the baseline for the requested animation."),
        ModelResponse.text("The rollback was denied; the first edit remains saved.")])
    approvals = []

    def approve(record):
        approvals.append(record)
        service.resolve_approval(record.approval_id, len(approvals) == 1)

    service.set_approval_requester(approve)
    answer = service.run("Fix the animation.")
    assert path.read_bytes() == b"new" and len(approvals) == 2
    assert service._turn_result.settled_calls[-1].result.error.code.value == "permission_denied"
    assert "Task unfinished" in answer and service._turn_result.status == AgentRunStatus.INCOMPLETE


@pytest.mark.parametrize("missing", ["read", "explanation", "same_batch_read", "blank_reason", "reason_without_read"])
def test_reversal_uses_current_snapshot_with_or_without_read_or_explanation(tmp_path, make_service, missing):
    path = tmp_path / "main.py"
    path.write_bytes(b"old")
    responses = [read(1, path), edit(2, path, "old", "new")]
    if missing == "read":
        responses.append(explained(edit(4, path, "new", "old")))
    elif missing == "explanation":
        responses.extend([read(4, path), edit(5, path, "new", "old")])
    elif missing == "blank_reason":
        responses.extend([read(4, path), edit(5, path, "new", "old", reversal_reason=" \n ")])
    elif missing == "reason_without_read":
        responses.append(edit(4, path, "new", "old", reversal_reason="Restore the baseline for the requested animation."))
    else:
        responses.append(ModelResponse.calls((read(4, path).capability_calls[0], edit(5, path, "new", "old").capability_calls[0]),
            assistant_text="Restore the original value for the unmet requirement."))
    service, _, approvals = make_service([*responses, ModelResponse.text("Restored the earlier value.")])
    service.run("Fix main.py.")
    outcome = service._turn_result
    assert outcome.status == AgentRunStatus.COMPLETED
    assert service.store.turns()[-1].goal.state == "reported_unverified"
    assert path.read_bytes() == b"old" and len(approvals) == 2
    assert outcome.settled_calls[-1].result.output["sha256"] == sha256(b"old").hexdigest()


@pytest.mark.parametrize("tool_only", [False, True])
def test_multiple_reversals_bind_and_approve_each_revision(tmp_path, make_service, tool_only):
    path = tmp_path / "main.py"
    path.write_bytes(b"old")

    def justified(index, old, new):
        proposal = edit(index, path, old, new, expected_sha256=sha256(old.encode()).hexdigest(),
                        **({"reversal_reason": "Restore the unmet requirement."} if tool_only else {}))
        return proposal if tool_only else explained(proposal)

    service, _, approvals = make_service([read(1, path), justified(2, "old", "new"),
        justified(3, "new", "old"), justified(4, "old", "new"), justified(5, "new", "old"),
        ModelResponse.text("Restored the earlier value.")])
    service.run("Fix main.py.")
    outcome = service._turn_result
    assert outcome.status == AgentRunStatus.COMPLETED and len(approvals) == 4
    assert path.read_bytes() == b"old"
    assert [item.result.output["sha256"] for item in outcome.settled_calls[1:]] == [
        sha256(data).hexdigest() for data in (b"new", b"old", b"new", b"old")]


@pytest.mark.parametrize("capability", ["filesystem.edit_text", "filesystem.write_text"])
def test_restoring_tried_revisions_can_precede_a_novel_correction(tmp_path, make_service, capability):
    path = tmp_path / "App.tsx"
    path.write_bytes(b"disabled")

    def change(index, old, new, **arguments):
        return edit(index, path, old, new, **arguments) if capability == "filesystem.edit_text" else call(
            index, capability, path=str(path), text=new, **arguments)

    service, _, approvals = make_service([read(1, path), change(2, "disabled", "static"),
        change(3, "static", "disabled"), read(4, path), change(5, "disabled", "static"),
        read(6, path), change(7, "static", "animated"), read(8, path),
        ModelResponse.text("Enabled animation with a changing controller; source checked, execution unrun.")],
        write_enabled=capability == "filesystem.write_text")
    service.run("great. currently the first section animation is disabled, can you re-enable it?\\")
    outcome = service._turn_result
    assert outcome.status == AgentRunStatus.COMPLETED
    assert path.read_bytes() == b"animated" and len(approvals) == 4
    assert outcome.settled_calls[4].result.output["sha256"] == sha256(b"static").hexdigest()
    assert outcome.settled_calls[6].result.output["sha256"] == sha256(b"animated").hexdigest()


def test_novel_correction_can_follow_a_cycle_without_another_read(tmp_path, make_service):
    path = tmp_path / "App.tsx"
    path.write_bytes(b"old")
    service, _, approvals = make_service([read(1, path), edit(2, path, "old", "new"),
        edit(3, path, "new", "old"), edit(4, path, "old", "new"), edit(5, path, "new", "corrected"),
        ModelResponse.text("Corrected the final revision.")])
    service.run("Fix the animation.")
    outcome = service._turn_result
    assert outcome.status == AgentRunStatus.COMPLETED
    assert path.read_bytes() == b"corrected" and len(approvals) == 4
    assert outcome.settled_calls[-1].result.output["sha256"] == sha256(b"corrected").hexdigest()


def test_whole_file_restore_still_requires_normal_approval(tmp_path, make_service):
    path = tmp_path / "main.py"
    path.write_bytes(b"initial")
    service, _, approvals = make_service([call(1, "filesystem.write_text", path=str(path), text="one"),
        call(2, "filesystem.write_text", path=str(path), text="two"),
        call(3, "filesystem.write_text", path=str(path), text="one"),
        ModelResponse.text("Restored the earlier revision; checks unrun.")], write_enabled=True)
    service.run("Update main.py.")
    outcome = service._turn_result
    assert outcome.status == AgentRunStatus.COMPLETED
    assert path.read_bytes() == b"one" and len(approvals) == 3
    assert outcome.settled_calls[-1].result.output["sha256"] == sha256(b"one").hexdigest()


def test_new_user_request_can_reverse_a_previous_turn_without_old_guard_state(tmp_path, make_service):
    path = tmp_path / "main.py"
    path.write_bytes(b"old")
    service, _, approvals = make_service([read(1, path), edit(2, path, "old", "new"),
        ModelResponse.text("Changed main.py; tests unrun."), read(3, path), edit(4, path, "new", "old"),
        read(5, path), ModelResponse.text("Restored main.py; tests unrun.")])
    service.run("Change main.py to the new value.")
    service.run("Undo the previous change in main.py.")
    turns = service.store.turns()
    assert len(approvals) == 2 and path.read_bytes() == b"old"
    assert turns[0].goal.objective != turns[1].goal.objective
    assert turns[0].goal.artifacts[0].source_check_call_id is None
    assert turns[1].goal.artifacts[0].source_check_call_id is not None
    assert service._turn_result.semantic_corrections == 0


def test_mutation_invalidates_old_source_check_and_truncated_read_cannot_verify(tmp_path, make_service):
    path = tmp_path / "main.py"
    path.write_bytes(b"old\nkeep\n")
    service, _, _ = make_service([read(1, path), edit(2, path, "old", "new"), read(3, path),
        edit(4, path, "new", "final"), read(5, path, max_lines=1), ModelResponse.text("Done; tests unrun.")])
    answer = service.run("Fix main.py.")
    goal = service._turn_result.goal
    assert goal.artifacts[0].source_check_call_id is None
    assert goal.artifacts[0].saved_sha256 == sha256(path.read_bytes()).hexdigest()
    assert answer == "Done; tests unrun." and not goal.behaviour_verified


def test_interrupted_goal_restores_settled_evidence_without_replaying(tmp_path, make_service):
    path = tmp_path / "main.py"
    path.write_bytes(b"old")
    service, _, _ = make_service([read(1, path), edit(2, path, "old", "new"), ModelResponse.text("Done.")])
    service.run("Fix main.py.")
    raw = json.loads(service.store.path.read_text(encoding="utf-8"))
    turn = raw["turns"][-1]
    turn["outcome"] = None
    turn["ended_at"] = None
    turn["goal"]["state"] = "active"
    turn["assistant_index"] = None
    service.store.path.write_text(json.dumps(raw), encoding="utf-8")
    recovered = ConversationStore(service.store.path)
    restored = recovered.turns()[-1]
    assert restored.goal.state == "stopped" and restored.outcome.goal == restored.goal
    assert len(restored.settled_calls) == 2 and path.read_bytes() == b"new"


@pytest.mark.parametrize("tamper", ["digest", "receipt", "objective", "verified", "dangling"])
def test_goal_evidence_cannot_be_fabricated_independently_of_receipts(tmp_path, make_service, tamper):
    path = tmp_path / "main.py"
    path.write_bytes(b"old")
    service, _, _ = make_service([read(1, path), edit(2, path, "old", "new"), ModelResponse.text("Done.")])
    service.run("Fix main.py.")
    raw = json.loads(service.store.path.read_text(encoding="utf-8"))
    goal = raw["turns"][-1]["goal"]
    if tamper == "digest":
        goal["artifacts"][0]["saved_sha256"] = "0" * 64
    elif tamper == "receipt":
        goal["artifacts"][0]["source_check_call_id"] = "invented"
    elif tamper == "objective":
        goal["objective"] = "Another request"
    elif tamper == "verified":
        goal["behaviour_verified"] = True
    else:
        del raw["turns"][-1]["goal"]
    service.store.path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(TurnHistoryError):
        ConversationStore(service.store.path)
    assert path.read_bytes() == b"new"


def test_verified_completion_is_not_a_model_settable_flag():
    with pytest.raises(ValidationError):
        TaskGoal(goal_id="turn-1", objective="Fix the UI", behaviour_verified=True)


def test_external_changed_revision_invalidates_source_evidence(tmp_path, make_service):
    path = tmp_path / "main.py"
    path.write_bytes(b"old")
    service, model, _ = make_service([read(1, path), edit(2, path, "old", "new"), read(3, path),
        read(4, path), ModelResponse.text("Done.")])
    model.before_request[3] = lambda *_: path.write_bytes(b"external")
    answer = service.run("Fix main.py.")
    item = service._turn_result.goal.artifacts[0]
    assert item.saved_sha256 == sha256(b"new").hexdigest()
    assert item.integrity_uncertain and item.source_check_call_id is None
    assert answer == "Done." and "require review" in evidence_report(service._turn_result.goal)
    assert path.read_bytes() == b"external"


def test_legacy_history_without_goals_remains_loadable(tmp_path, make_service):
    path = tmp_path / "main.py"
    path.write_bytes(b"old")
    service, _, _ = make_service([read(1, path), edit(2, path, "old", "new"), ModelResponse.text("Done.")])
    service.run("Fix main.py.")
    raw = json.loads(service.store.path.read_text(encoding="utf-8"))
    turn = raw["turns"][-1]
    del turn["goal"]
    del turn["outcome"]["goal"]
    del turn["outcome"]["completion_review"]
    service.store.path.write_text(json.dumps(raw), encoding="utf-8")
    restored = ConversationStore(service.store.path)
    assert restored.turns()[-1].goal is None
    assert len(restored.turns()[-1].settled_calls) == 2 and path.read_bytes() == b"new"


def test_truncated_read_does_not_block_a_snapshot_validated_rollback(tmp_path, make_service):
    path = tmp_path / "main.py"
    path.write_bytes(b"old\nkeep\n")
    new = sha256(b"new\nkeep\n").hexdigest()
    service, _, approvals = make_service([read(1, path), edit(2, path, "old", "new"),
        read(3, path, max_lines=1), explained(edit(4, path, "new", "old", expected_sha256=new)),
        ModelResponse.text("Restored the earlier value.")])
    service.run("Fix main.py.")
    outcome = service._turn_result
    assert outcome.status == AgentRunStatus.COMPLETED
    assert outcome.settled_calls[2].result.output["source_complete"] is False
    assert outcome.settled_calls[3].result.success
    assert path.read_bytes() == b"old\nkeep\n" and len(approvals) == 2


def test_missing_target_invalidates_previous_source_check(tmp_path, make_service):
    path = tmp_path / "main.py"
    path.write_bytes(b"old")
    service, model, _ = make_service([read(1, path), edit(2, path, "old", "new"), read(3, path),
        read(4, path), ModelResponse.text("Review the missing target.")])
    model.before_request[3] = lambda *_: path.unlink()
    answer = service.run("Fix main.py.")
    item = service._turn_result.goal.artifacts[0]
    assert item.integrity_uncertain and item.source_check_call_id is None
    assert answer == "Review the missing target." and "require review" in evidence_report(service._turn_result.goal)


def test_attachment_only_goal_retains_the_literal_request_and_attachment(tmp_path):
    from app.agent.contracts import AgentRunResult
    store = ConversationStore(tmp_path / "chat.json")
    reference = store.attachment_store.import_bytes(b"A requested file", name="request.txt")
    turn_id = store.begin_turn("", attachments=(reference,))
    store.start_goal(turn_id)
    store.finish_turn(turn_id, AgentRunResult(status=AgentRunStatus.COMPLETED, assistant_text="Received.",
        steps=0, capability_calls=0, protocol_failures=0), "Received.")
    restored = ConversationStore(store.path)
    assert restored.turns()[-1].goal.objective == ""
    assert restored.visible_messages()[0].attachments == (reference,)


@pytest.mark.parametrize("first_mutation", ["edit", "write"])
def test_truncated_read_preserves_both_settled_whole_file_revisions(tmp_path, make_service, first_mutation):
    path = tmp_path / "main.py"
    path.write_bytes(b"old\nkeep\n")
    change = edit(2, path, "old", "new") if first_mutation == "edit" else call(2,
        "filesystem.write_text", path=str(path), text="new\nkeep\n")
    service, _, approvals = make_service([read(1, path), change, read(3, path, max_bytes=1),
        call(4, "filesystem.write_text", path=str(path), text="old\nkeep\n"),
        ModelResponse.text("Restored the earlier revision; runtime checks unrun.")], write_enabled=True)
    service.run("Change main.py to the new value and keep the other line.")
    outcome = service._turn_result
    assert outcome.status == AgentRunStatus.COMPLETED
    assert path.read_bytes() == b"old\nkeep\n" and len(approvals) == 2
    assert outcome.settled_calls[1].result.output["sha256"] == sha256(b"new\nkeep\n").hexdigest()
    assert outcome.settled_calls[3].result.output["sha256"] == sha256(b"old\nkeep\n").hexdigest()
