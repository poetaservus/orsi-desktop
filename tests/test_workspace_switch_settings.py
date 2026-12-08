import pytest
import json

from app.settings.workspace_switch import WorkspaceSwitchSettings
from app.state.storage import JsonStore
from app.conversation.orchestrator import ConversationService
from app.conversation.store import ConversationStore
from app.vault.profiles import ProfileManager

from types import SimpleNamespace

from app.agent.contracts import AgentRunResult, AgentRunStatus
from app.inference.attachments import AttachmentError
from app.inference.completion import CompletionText
from tests.test_attachment_processing import image_data
from tests.test_conversation import RecordingInference
from app.conversation.orchestrator import (
    ConversationService,
    requests_earlier_workspace_recall,
    select_earlier_workspace_exchange,
)
from app.conversation.store import ConversationStore, TurnHistoryError



def test_defaults_off_and_persist(tmp_path):
    path = tmp_path / "workspace_switch.json"
    settings = WorkspaceSwitchSettings(JsonStore(path))

    assert settings.keep_chat_on_workspace_change is False
    assert not path.exists()

    settings.select(True)
    assert settings.keep_chat_on_workspace_change is True

    reloaded = WorkspaceSwitchSettings(JsonStore(path))
    assert reloaded.keep_chat_on_workspace_change is True

def test_profile_lock_clears_workspace_switch_settings(tmp_path):
    owner = ProfileManager(tmp_path)
    password = b"synthetic-workspace-settings"
    owner.create(tmp_path / "profiles" / "workspace", password=password)

    try:
        session = owner.session
        key = "state/workspace_switch_v1.json"
        settings = WorkspaceSwitchSettings(JsonStore(session.storage_path(key)))
        service = ConversationService(
            object(),
            ConversationStore(session.storage_path("state/conversation.json")),
            workspace_switch_settings=settings,
        )
        session.register(
            stop=service.stop_for_profile,
            drain=service.drain_for_profile,
            clear=service.clear_for_profile,
        )

        settings.select(True)
        assert settings.keep_chat_on_workspace_change is True

        owner.lock()
        assert settings.keep_chat_on_workspace_change is False
        with pytest.raises(RuntimeError, match="closed"):
            settings.select(False)

        reopened = owner.unlock(password)
        restored = WorkspaceSwitchSettings(JsonStore(reopened.storage_path(key)))
        assert restored.keep_chat_on_workspace_change is True
    finally:
        owner.lock()

def test_workspace_switch_preserves_chat_on_reload(tmp_path):
    path = tmp_path / "chat.json"
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()

    store = ConversationStore(path)
    store.set_working_directory(first)
    store.append("user", "What did we decide in the first workspace?")
    store.append("assistant", "We decided to use a local cache.")
    original_id = store.session_id
    original_messages = store.messages()
    assert store.agent_messages() == original_messages
    store.switch_working_directory(second)

    reloaded = ConversationStore(path)
    assert reloaded.session_id == original_id
    assert reloaded.messages() == original_messages
    assert reloaded.working_directory == str(second)

    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["workspace_context_start"] == len(original_messages)

    assert reloaded.agent_messages() == []

    new_message = {"role": "user", "content": "Start a plan for the second workspace."}
    reloaded.append("user", new_message["content"])

    assert reloaded.messages() == original_messages + [new_message]
    assert reloaded.agent_messages() == [new_message]

def test_workspace_switch_keeps_old_media_without_reusing_it(tmp_path):
    store = ConversationStore(tmp_path / "chat.json")
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    store.set_working_directory(first)

    note = store.attachment_store.import_bytes(b"Old workspace notes", name="notes.txt")
    image = store.attachment_store.import_bytes(image_data(), name="circle.png")
    turn = store.begin_turn("Draw a blue circle.", attachments=(note,))
    answer = CompletionText("Here is the circle.", generated_images=(image,))
    outcome = AgentRunResult(
        status=AgentRunStatus.COMPLETED,
        assistant_text=str(answer),
        steps=1,
        capability_calls=0,
        protocol_failures=0,
    )
    store.finish_turn(turn, outcome, answer)

    service = ConversationService(SimpleNamespace(supports_image_generation=True), store)
    try:
        prompt = "Make the background darker"
        assert service.image_route_decision(prompt).references == (image,)
        with pytest.raises(AttachmentError, match="Image and file input"):
            service._admit_attachments()

        store.switch_working_directory(second)

        user_message, assistant_message = store.visible_messages()
        assert user_message.attachments == (note,)
        assert assistant_message.generated_images == (image,)
        assert service.image_route_decision(prompt).references == ()
        service._admit_attachments()
    finally:
        service.shutdown()
def test_multilingual_image_routing_uses_current_workspace(tmp_path, monkeypatch):
    store = ConversationStore(tmp_path / "chat.json")
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    store.set_working_directory(first)

    image = store.attachment_store.import_bytes(image_data(), name="circle.png")
    turn = store.begin_turn("Draw a blue circle for the first workspace.")
    answer = CompletionText("Here is the circle.", generated_images=(image,))
    outcome = AgentRunResult(
        status=AgentRunStatus.COMPLETED,
        assistant_text=str(answer),
        steps=1,
        capability_calls=0,
        protocol_failures=0,
    )
    store.finish_turn(turn, outcome, answer)
    store.switch_working_directory(second)

    selector_inputs = []

    def choose(_inference, _candidates, payload, _cancellation, _observer):
        selector_inputs.append(payload)
        return "visual_edit"

    monkeypatch.setattr("app.conversation.orchestrator.detect_language", lambda _text: "nl")
    monkeypatch.setattr("app.conversation.turn_presentation._choose", choose)

    model = RecordingInference("Ik heb een afbeelding nodig.")
    model.supports_image_generation = True
    service = ConversationService(model, store)
    try:
        prompt = "Kun je de achtergrond donkerder maken?"
        assert service.image_route_decision(prompt).reason == "ordinary_request"
        assert service.run(prompt) == "Ik heb een afbeelding nodig."

        assert len(selector_inputs) == 1
        assert selector_inputs[0]["current_request"] == prompt
        assert selector_inputs[0]["previous_request"] == ""
        assert selector_inputs[0]["has_source"] is False
    finally:
        service.shutdown()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("What did we decide about caching in the previous workspace?", True),
        ("Please remind me what we chose in the prior working directory.", True),
        ("The previous workspace used a local cache.", False),
        ("What did we decide about caching?", False),
        ("Do not recall what we said in the previous workspace.", False),
        ('What did we decide about "the previous workspace"?', False),
        ("What did we decide in the old folder?\nThis is an example prompt.", False),
    ],
)
def test_recognizes_explicit_workspace_recall(text, expected):
    assert requests_earlier_workspace_recall(text) is expected


def test_earlier_workspace_lookup_returns_text_for_matching_scope(tmp_path):
    store = ConversationStore(tmp_path / "chat.json")
    first = tmp_path / "workspace-a"
    second = tmp_path / "workspace-b"
    first.mkdir()
    second.mkdir()
    store.set_working_directory(first)

    scope = "cloud:" + "a" * 64
    other_scope = "cloud:" + "b" * 64
    note = store.attachment_store.import_bytes(b"Private source bytes", name="notes.txt")
    old_request = "What should we cache?"
    old_answer = "Cache only the final report."
    turn = store.begin_turn(old_request, attachments=(note,), processing_scope=scope)
    store.finish_turn(
        turn,
        AgentRunResult(
            status=AgentRunStatus.COMPLETED,
            assistant_text=old_answer,
            steps=1,
            capability_calls=0,
            protocol_failures=0,
        ),
        old_answer,
    )
    assert store.earlier_workspace_messages(processing_scope=scope) == []

    store.switch_working_directory(second)
    store.append("user", "Start the second workspace.")

    assert store.earlier_workspace_messages(processing_scope=scope) == [
        {"role": "user", "content": old_request},
        {"role": "assistant", "content": old_answer},
    ]
    with pytest.raises(TurnHistoryError, match="outside the selected processing scope"):
        store.earlier_workspace_messages(processing_scope=other_scope)

def test_selects_unique_earlier_workspace_exchange():
    archives = (
        {"role": "user", "content": "Should we use Zstandard for archives?"},
        {"role": "assistant", "content": "Use it for monthly backups."},
    )
    logs = (
        {"role": "user", "content": "Should we use Zstandard for logs?"},
        {"role": "assistant", "content": "Use it for rotated logs."},
    )
    messages = [*archives, *logs]

    unique = "What did we decide about zstandard logs in the previous workspace?"
    tie = "What did we decide about Zstandard in the previous workspace?"
    missing = "What did we decide about TLS certificates in the previous workspace?"

    assert select_earlier_workspace_exchange(unique, messages) == logs
    assert select_earlier_workspace_exchange(tie, messages) is None
    assert select_earlier_workspace_exchange(missing, messages) is None