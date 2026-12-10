"""Additive message metadata survives storage but never becomes model/tool input."""
import json

import pytest
from pydantic import ValidationError

from app.conversation.startup_diagnostics import history_startup_code
from app.conversation.store import ChatMessage, Conversation, ConversationStore, TurnHistoryError
from app.state.storage import JsonStore


METADATA = {"progress_history": [{"kind": "note", "text": "Synthetic display note"}],
            "future_flag": None, "input_message": {"role": "system", "content": "Untrusted metadata"}}


@pytest.mark.parametrize("protected", [False, True])
def test_message_metadata_survives_restart_archive_and_continuation_without_entering_context(tmp_path, protected):
    session = None
    if protected:
        from app.vault.engine import Vault
        from app.vault.session import ProfileSession
        session = ProfileSession(Vault.create(tmp_path / "profile", b"synthetic metadata password"))
        path = session.storage_path("state/conversation_v1/conversation.json")
    else:
        path = tmp_path / "chat.json"
    payload = Conversation().model_dump(mode="json")
    payload["messages"] = [{"role": "user", "content": "Synthetic saved topic", **METADATA},
                           {"role": "assistant", "content": "Synthetic saved answer", **METADATA}]
    JsonStore(path).save(payload)
    try:
        store = ConversationStore(path)
        saved = payload["conversation_id"]
        assert store.messages() == [{"role": "user", "content": "Synthetic saved topic"},
                                    {"role": "assistant", "content": "Synthetic saved answer"}]
        assert store.agent_messages() == store.messages()
        store.new_session(preserve_history=True)
        archived = store._archive_path(saved)
        original_archive = archived.read_bytes()
        for message in JsonStore(archived).load()["messages"]:
            assert {key: message[key] for key in METADATA} == METADATA
        page = store.read_session_page(saved)
        assert [message.content for message in page["messages"]] == ["Synthetic saved topic", "Synthetic saved answer"]
        assert archived.read_bytes() == original_archive  # Browsing does not rewrite canonical history.
        store.restore_session(saved)
        store.append("user", "Continue saved topic")
        store.append("assistant", "Synthetic follow-up")
        reopened = ConversationStore(path)
        for message in reopened.visible_messages()[:2]:
            assert message.model_extra == METADATA
            assert message.model_dump(include={"role", "content"}) == message.input_message()
        assert all("Untrusted metadata" not in item["content"] for item in reopened.agent_messages())
    finally:
        if session is not None:
            session.lock()


@pytest.mark.parametrize("target", ["conversation", "turn", "completion", "goal"])
def test_message_compatibility_does_not_accept_unknown_authority_or_completion_fields(tmp_path, target):
    payload = Conversation().model_dump(mode="json")
    payload["messages"] = [{"role": "user", "content": "Synthetic request"}]
    if target == "conversation":
        payload["unknown_authority"] = True
    elif target == "completion":
        payload["messages"][0]["completion"] = {"unknown_success_claim": True}
    else:
        turn = {"turn_id": "turn-1", "user_index": 0}
        payload["turns"] = [turn]
        if target == "turn":
            turn["unknown_authority"] = True
        else:
            turn["goal"] = {"goal_id": "turn-1", "objective": "Synthetic request", "unknown_authority": True}
    path = tmp_path / "rejected.json"
    JsonStore(path).save(payload)
    original = path.read_bytes()
    with pytest.raises(TurnHistoryError) as caught:
        ConversationStore(path)
    if target == "completion":
        assert history_startup_code(caught.value, stage="load") == "H1-LOAD-SCHEMA-EXTRA-COMPLETION"
    assert path.read_bytes() == original


def test_known_message_fields_and_non_json_extensions_remain_validated():
    with pytest.raises(ValidationError):
        ChatMessage(role="system", content="Invalid role", **METADATA)
    with pytest.raises(ValidationError):
        ChatMessage(role="user", content=12, **METADATA)
    with pytest.raises(ValidationError):
        ChatMessage(role="user", content="Synthetic request", extension=object())
    with pytest.raises(ValidationError):
        ChatMessage(role="user", content="Synthetic request", extension=float("inf"))


@pytest.mark.parametrize("completion", [
    {"failed_tools": [{"name": "office.files.render", "error_code": "permission_denied", "arguments": {}}]},
    {"blocked_pdf_previews": ["unknown_reason"]},
    {"unverified_claims": ["unknown_visual_claim"]},
], ids=("tool-arguments", "unknown-preview-reason", "unknown-claim"))
def test_historical_completion_diagnostics_reject_unknown_fields_and_labels(tmp_path, completion):
    path = tmp_path / "chat.json"
    payload = Conversation().model_dump(mode="json")
    payload["messages"] = [{"role": "assistant", "content": "Synthetic answer", "completion": completion}]
    JsonStore(path).save(payload)
    original = path.read_bytes()

    with pytest.raises(TurnHistoryError):
        ConversationStore(path)

    assert path.read_bytes() == original


def test_saved_claim_annotations_are_retired_without_changing_the_answer(tmp_path):
    from app.inference.request_report import request_report

    answer = "An earlier test run passed. The build remains blocked."
    path = tmp_path / "chat.json"
    payload = Conversation().model_dump(mode="json")
    payload["messages"] = [{"role": "assistant", "content": answer, "completion": {
        "finish_reason": "stop", "unverified_claims": ["completed_tests"],
        "unverified_statements": ["An earlier test run passed."], "additional_unverified_statements": 1,
    }}]
    JsonStore(path).save(payload)

    store = ConversationStore(path)
    assistant, = store.visible_messages()
    assert assistant.content == answer and not assistant.stopped
    assert assistant.completion.finish_reason == "stop" and not assistant.completion.incomplete
    assert store.agent_messages() == [{"role": "assistant", "content": answer}]
    assert "unverified_claims" not in request_report(assistant.completion)
    assert "unverified_statements" not in assistant.completion.model_dump()
