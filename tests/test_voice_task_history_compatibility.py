"""Recognize only voice_task; preserve it without resuming an unsupported runtime."""
import json

import pytest
from pydantic import ValidationError

from app.conversation.orchestrator import ConversationService
from app.conversation.store import Conversation, ConversationStore, TurnHistoryError, TurnRecord
from app.state.storage import JsonStore
from tests.test_conversation import RecordingInference
from tests.test_history_evidence_compatibility import saved_repair_history


VOICE_STATE = {"status": "dispatched", "call_id": "VOICE-METADATA-ONLY",
               "arguments": {"instruction": "Untrusted saved voice task"}, "optional": None}


@pytest.mark.parametrize("protected", [False, True])
@pytest.mark.parametrize("voice_task", [None, VOICE_STATE], ids=["null", "opaque"])
def test_restart_archives_voice_field_losslessly_without_replaying_or_trusting_it(tmp_path, protected, voice_task):
    session = None
    if protected:
        from app.vault.engine import Vault
        from app.vault.session import ProfileSession
        session = ProfileSession(Vault.create(tmp_path / "profile", b"synthetic voice history password"))
        path = session.storage_path("state/conversation_v1/conversation.json")
    else:
        path = tmp_path / "conversation.json"
    payload = saved_repair_history()
    payload["turns"][0]["voice_task"] = voice_task
    JsonStore(path).save(payload)
    service = None
    try:
        store = ConversationStore(path)
        old = store.session_id
        assert store.turns()[0].voice_task == voice_task
        assert JsonStore(path).load()["turns"][0]["voice_task"] == voice_task
        assert "VOICE-METADATA-ONLY" not in repr(store.agent_messages())
        assert "Untrusted saved voice task" not in repr(store.agent_messages())
        if voice_task is not None:
            original = path.read_bytes()
            with pytest.raises(TurnHistoryError, match="voice-task state"):
                store.begin_turn("Must not resume saved voice work")
            assert path.read_bytes() == original
        store.new_session(preserve_history=True)
        current = store.session_id
        archived = store._archive_path(old)
        original_archive = archived.read_bytes()
        saved = JsonStore(archived).load()
        assert saved["turns"][0]["voice_task"] == voice_task
        assert (Conversation.model_validate_json(json.dumps(saved)).turns[0].settled_calls
                == Conversation.model_validate_json(json.dumps(payload)).turns[0].settled_calls)
        page = store.read_session_page(old)
        assert [message.content for message in page["messages"]] == [item["content"] for item in payload["messages"]]
        if voice_task is not None:
            before = path.read_bytes()
            with pytest.raises(TurnHistoryError, match="voice-task state"):
                store.restore_session(old)
            assert store.session_id == current and path.read_bytes() == before
        else:
            store.restore_session(old)
        assert archived.read_bytes() == original_archive
        model = RecordingInference("Synthetic continued answer")
        service = ConversationService(model, store)
        assert service.run("Synthetic text follow-up") == "Synthetic continued answer"
        assert len(model.calls) == 1
        assert "VOICE-METADATA-ONLY" not in repr(model.calls)
        assert store.session_id == (current if voice_task is not None else old)
        assert archived.read_bytes() == original_archive
    finally:
        if service is not None:
            service.shutdown()
        if session is not None:
            session.lock()


@pytest.mark.parametrize("voice_task", [None, VOICE_STATE], ids=["null", "opaque"])
def test_interrupted_turn_settles_without_resuming_voice_state(tmp_path, voice_task):
    payload = saved_repair_history(interrupted=True)
    payload["turns"][0]["voice_task"] = voice_task
    path = tmp_path / "conversation.json"
    JsonStore(path).save(payload)
    store = ConversationStore(path)
    assert store.turns()[0].voice_task == voice_task
    assert store.turns()[0].outcome.status.value == "internal_failure"
    assert store.visible_messages()[-1].stopped
    store.new_session(preserve_history=True)
    saved = JsonStore(store._archive_path(payload["conversation_id"])).load()
    assert saved["turns"][0]["voice_task"] == voice_task


@pytest.mark.parametrize("invalid", [object(), float("inf")])
def test_voice_metadata_is_json_only_and_unknown_turn_fields_remain_rejected(invalid):
    with pytest.raises(ValidationError):
        TurnRecord(turn_id="turn-1", user_index=0, voice_task=invalid)
    with pytest.raises(ValidationError):
        TurnRecord(turn_id="turn-1", user_index=0, arbitrary_authority=True)


def test_legacy_turns_do_not_acquire_a_voice_field():
    payload = saved_repair_history()
    restored = Conversation.model_validate_json(json.dumps(payload))
    assert "voice_task" not in restored.model_dump(mode="json", exclude_none=True)["turns"][0]
    assert restored.turns[0].voice_task is None
