"""Paged display is separate from full engine resume and trusted canonical history."""
import json
from pathlib import Path
from uuid import uuid4

import pytest

from app.conversation.store import ChatMessage, Conversation, ConversationStore, TurnHistoryError
from app.conversation.orchestrator import ConversationService
from app.state.storage import JsonStore
from app.ui.main_window import MainWindow
from tests.test_conversation import RecordingInference
from tests.test_progress_narrative import app
from tests.test_attachment_composer import wait_for


def stored_dialogue(count):
    return [ChatMessage(role="user" if index % 2 == 0 else "assistant", content=f"Message {index}.")
        for index in range(count)]


@pytest.mark.parametrize("protected", [False, True])
def test_display_pages_read_no_canonical_body_and_preserve_order_and_revocation(tmp_path, monkeypatch, protected):
    session = None
    if protected:
        from app.vault.engine import Vault
        from app.vault.session import ProfileSession
        session = ProfileSession(Vault.create(tmp_path / "profile", b"synthetic-paging-password"))
        path = session.storage_path("state/conversation_v1/conversation.json")
    else:
        path = tmp_path / "chat.json"
    store = ConversationStore(path)
    original = stored_dialogue(53)
    store._commit(store._conversation.model_copy(update={"messages": original}))
    old = store.session_id
    store.new_session(preserve_history=True)
    active = store.session_id
    store.list_sessions()
    source = store._archive_path(old)
    before = source.read_bytes()
    store.read_session_page(old)  # Build the deferred pages before testing warm reads.
    read = type(source).read_text
    def forbid_canonical(self, *args, **kwargs):
        if self == source:
            pytest.fail("A ready display page must not reopen the canonical transcript")
        return read(self, *args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(type(source), "read_text", forbid_canonical)
        pages, cursor = [], None
        while True:
            result = store.read_session_page(old, cursor=cursor)
            assert len(result["messages"]) <= 6
            pages.insert(0, result["messages"])
            cursor = result["next_cursor"]
            if cursor is None:
                break
        assert [item.content for page in pages for item in page] == [item.content for item in original]
        assert store.session_id == active
    assert source.read_bytes() == before
    invalid = store.read_session_page(old)["next_cursor"]
    altered = store._read_archive(source)
    altered.messages[0].content = "Xessage 0."
    signature = store._archive_signature(source)
    store._save_document(source, altered)
    assert signature != store._archive_signature(source)
    assert signature[0] == store._archive_signature(source)[0]  # Same-size encrypted rewrites must invalidate pages too.
    with pytest.raises(TurnHistoryError, match="expired|changed"):
        store.read_session_page(old, cursor=invalid)
    with pytest.raises(TurnHistoryError):
        store.read_session_page(old, cursor="../../outside")
    if session is not None:
        from app.vault.types import VaultLocked
        session.lock()
        with pytest.raises(VaultLocked):
            store.read_session_page(old)
        for file in (tmp_path / "profile").rglob("*"):
            if file.is_file():
                assert b"Message 52." not in file.read_bytes()


@pytest.mark.parametrize("protected", [False, True])
def test_legacy_index_is_built_without_resuming_and_then_reuses_only_pages(tmp_path, monkeypatch, protected):
    session = None
    if protected:
        from app.vault.engine import Vault
        from app.vault.session import ProfileSession
        session = ProfileSession(Vault.create(tmp_path / "profile", b"synthetic-legacy-password"))
        path = session.storage_path("state/conversation_v1/conversation.json")
    else:
        path = tmp_path / "chat.json"
    store = ConversationStore(path)
    legacy = Conversation(messages=stored_dialogue(43))
    source = path.parent / "archives" / "old-random-name.json"
    JsonStore(source).save(legacy.model_dump(mode="json"))
    before = source.read_bytes()
    first = store.read_session_page(legacy.conversation_id)
    assert [message.content for message in first["messages"]] == [f"Message {i}." for i in range(37, 43)]
    read = type(source).read_text
    def forbid(self, *args, **kwargs):
        if self == source:
            pytest.fail("Legacy conversion must be reused")
        return read(self, *args, **kwargs)
    monkeypatch.setattr(type(source), "read_text", forbid)
    second = store.read_session_page(legacy.conversation_id, cursor=first["next_cursor"])
    assert [message.content for message in second["messages"]] == [f"Message {i}." for i in range(31, 37)]
    assert source.read_bytes() == before and store.session_id != legacy.conversation_id
    if session is not None:
        session.lock()


@pytest.mark.parametrize("protected", [False, True])
@pytest.mark.parametrize("missing", [False, True])
def test_damaged_display_cache_repairs_once_without_changing_canonical_history(tmp_path, protected, missing):
    session = None
    if protected:
        from app.vault.engine import Vault
        from app.vault.session import ProfileSession
        session = ProfileSession(Vault.create(tmp_path / "profile", b"synthetic-recovery-password"))
        path = session.storage_path("state/conversation_v1/conversation.json")
    else:
        path = tmp_path / "chat.json"
    store = ConversationStore(path)
    store._commit(store._conversation.model_copy(update={"messages": stored_dialogue(53)}))
    old = store.session_id
    store.new_session(preserve_history=True)
    active = store.session_id
    source = store._archive_path(old)
    before = source.read_bytes()
    folder = store._display_path(old)
    store.read_session_page(old)  # Explicitly prepare the cache this test damages.
    if missing:
        (folder / "header.json").unlink()
        assert store.read_session_page(old)["message_start"] == 47
        (folder / "0.json").unlink()
    else:
        JsonStore(folder / "0.json").save([{"invalid": "disposable"}])
    first = store.read_session_page(old)
    assert [item.content for item in first["messages"]] == [f"Message {i}." for i in range(47, 53)]
    if missing:
        (folder / "1.json").unlink()
    else:
        JsonStore(folder / "1.json").save([{"invalid": "disposable"}])
    with pytest.raises(TurnHistoryError, match="Reopen"):
        store.read_session_page(old, cursor=first["next_cursor"], limit=50)
    rebuilt = store.read_session_page(old)
    assert rebuilt["next_cursor"] != first["next_cursor"]
    assert store.read_session_page(old, cursor=rebuilt["next_cursor"], limit=50)["message_start"] == 0
    assert source.read_bytes() == before and store.session_id == active
    if session is not None:
        session.lock()


def test_legacy_encrypted_chat_opens_in_sidebar_and_continues_full_history(app, tmp_path, monkeypatch):
    from app.vault.engine import Vault
    from app.vault.session import ProfileSession
    session = ProfileSession(Vault.create(tmp_path / "profile", b"synthetic-sidebar-legacy-password"))
    path = session.storage_path("state/conversation_v1/conversation.json")
    service = ConversationService(RecordingInference("Ready"), ConversationStore(path))
    service.run("Unrelated active conversation")
    active = service.store.session_id
    legacy = Conversation(messages=stored_dialogue(14))
    source = path.parent / "archives" / "legacy-random-name.json"
    JsonStore(source).save(legacy.model_dump(mode="json"))
    before = source.read_bytes()
    window = MainWindow(service, "encrypted legacy history")
    window.bind_profile(session)
    monkeypatch.setattr(window.notifications, "notify", lambda *_: None)
    window.show()
    try:
        window.history_button.click()
        wait_for(lambda: window._history_list_thread is None)
        sidebar = window.history_sidebar
        from PySide6.QtCore import Qt
        item = next(sidebar.list.item(index) for index in range(sidebar.list.count())
            if sidebar.list.item(index).data(Qt.ItemDataRole.UserRole) == legacy.conversation_id)
        sidebar.list.itemClicked.emit(item)
        wait_for(lambda: window.thread is None and window._history_list_thread is None)
        assert window._history_notice is None and window._view_session_id == legacy.conversation_id
        assert service.store.session_id == active and len(service.inference.calls) == 1
        assert [str(message._content) for message in window.chat._messages] == [f"Message {i}." for i in range(8, 14)]
        assert source.read_bytes() == before
        window.earlier_messages.click()
        wait_for(lambda: window.thread is None and window._history_list_thread is None)
        assert [str(message._content) for message in window.chat._messages[:6]] == [f"Message {i}." for i in range(2, 8)]
        window.input.setPlainText("Continue the selected older chat")
        window.submit()
        wait_for(lambda: window.thread is None and window._history_list_thread is None)
        assert service.store.session_id == legacy.conversation_id and len(service.inference.calls) == 2
        assert any(message.get("content") == "Message 0." for message in service.inference.calls[-1])
        assert not any(message.get("content") == "Unrelated active conversation" for message in service.inference.calls[-1])
    finally:
        window.close()
        service.shutdown()
        session.lock()


def test_encrypted_display_cache_yields_capacity_to_durable_history(tmp_path):
    from app.vault.engine import Vault
    from app.vault.session import ProfileSession
    from app.vault.types import QuotaExceeded
    vault = Vault.create(tmp_path / "profile", b"synthetic-capacity-password")
    session = ProfileSession(vault)
    store = ConversationStore(session.storage_path("state/conversation_v1/conversation.json"))
    messages = stored_dialogue(40)
    for message in messages:
        message.content += " synthetic display text" * 250
    store._commit(store._conversation.model_copy(update={"messages": messages}))
    old = store.session_id
    store.new_session(preserve_history=True)
    store.read_session_page(old)  # Create disposable pages before testing quota reclamation.
    prefix = store._display_path(old).parent.key + "/"
    assert any(key.startswith(prefix) for key in vault.list_paths())
    vault.set_quota(vault.usage_bytes() + 24 * 1024)
    proposed = store._conversation.model_copy(update={"messages": [ChatMessage(role="user", content="x" * 64000)]})
    with pytest.raises(QuotaExceeded):
        store._persist_document(store.path, proposed, proposed.model_dump(mode="json", exclude_none=True))
    store._commit(proposed)
    assert store.visible_messages()[0].content == "x" * 64000
    assert not any(key.startswith(prefix) for key in vault.list_paths())
    assert store._read_archive(store._archive_path(old)).messages[0].content == messages[0].content
    session.lock()


def test_long_chat_renders_one_window_resumes_only_on_send_and_pages_after_continuation(app, tmp_path, monkeypatch):
    store = ConversationStore(tmp_path / "chat.json")
    project = tmp_path / "original workspace"
    project.mkdir()
    store.set_working_directory(project)
    store._commit(store._conversation.model_copy(update={"messages": stored_dialogue(140)}))
    old = store.session_id
    model = RecordingInference("Current result")
    model.context_length = 1000000
    service = ConversationService(model, store)
    service.new_session(preserve_history=True)
    service.run("Unrelated current topic")
    active = store.session_id
    window = MainWindow(service, "paged")
    monkeypatch.setattr(window.notifications, "notify", lambda *_: None)
    window.show()
    resumes, meters = [], []
    restore, measure = service.restore_session, service.context_budget
    def resume(session_id):
        resumes.append(session_id)
        restore(session_id)
    def meter():
        meters.append(True)
        return measure()
    monkeypatch.setattr(service, "restore_session", resume)
    monkeypatch.setattr(service, "context_budget", meter)
    try:
        window.history_button.click()
        wait_for(lambda: window._history_list_thread is None)
        window._open_conversation(old)
        wait_for(lambda: window.thread is None and window._history_list_thread is None)
        assert not resumes and not meters and store.session_id == active
        assert len(window.chat._messages) == 6
        assert [str(message._content) for message in window.chat._messages] == [f"Message {i}." for i in range(134, 140)]
        assert window.earlier_messages.isVisible()
        window.earlier_messages.click()
        wait_for(lambda: window.thread is None and window._history_list_thread is None)
        assert len(window.chat._messages) == 12 and not resumes and not meters
        assert [str(message._content) for message in window.chat._messages] == [f"Message {i}." for i in range(128, 140)]
        assert service.selected_directory is None and not resumes and not meters
        window.input.setPlainText("Continue the old topic")
        model.reply = "Old topic continued"
        window.submit()
        wait_for(lambda: window.thread is None and window._history_list_thread is None)
        assert resumes == [old] and store.session_id == old
        assert service.selected_directory == project
        assert any(message.get("content") == "Message 0." for message in model.calls[-1])
        assert not any(message.get("content") == "Unrelated current topic" for message in model.calls[-1])
        assert len(model.calls) == 2
        assert len(window.chat._messages) == 14
        window.earlier_messages.click()
        wait_for(lambda: window.thread is None and window._history_list_thread is None)
        assert len(window.chat._messages) == 20
        assert [str(message._content) for message in window.chat._messages[:6]] == [f"Message {i}." for i in range(122, 128)]
        window.resize(760, 650)
        app.processEvents()
        window.grab().save(str(tmp_path / "paged-history-narrow.png"))
    finally:
        wait_for(lambda: window.thread is None and window._history_list_thread is None)
        window.close()
        service.shutdown()


def test_choosing_workspace_while_browsing_opens_a_separate_chat(app, tmp_path, monkeypatch):
    store = ConversationStore(tmp_path / "chat.json")
    model = RecordingInference("First fictional customer summary")
    service = ConversationService(model, store)
    service.run("Read synthetic customer A policy")
    previous = store.session_id
    service.new_session(preserve_history=True)
    service.run("Unrelated active topic")
    active = store.session_id
    project = tmp_path / "customer-b"
    project.mkdir()
    window = MainWindow(service, "workspace")
    monkeypatch.setattr(window.notifications, "notify", lambda *_: None)
    window.show()
    try:
        window._open_conversation(previous)
        wait_for(lambda: window.thread is None and window._history_list_thread is None)
        assert store.session_id == active
        window._select_directory(project)
        assert store.session_id not in {previous, active}
        assert window._view_session_id == store.session_id and service.selected_directory == project
        assert not window.chat._messages
        assert len(model.calls) == 2
        model.reply = "Second fictional customer summary"
        window.input.setPlainText("Read synthetic customer B policy")
        window.submit()
        wait_for(lambda: window.thread is None and window._history_list_thread is None)
        assert all("customer A" not in str(item.get("content")) for item in model.calls[-1])
    finally:
        window.close()
        service.shutdown()
@pytest.mark.parametrize("turn_off_before_send", [False, True], ids=["on", "turned-off"])
def test_archived_chat_resumes_with_selected_workspace(app, tmp_path, monkeypatch, turn_off_before_send):
    store = ConversationStore(tmp_path / "chat.json")
    model = RecordingInference("First workspace reply.")
    service = ConversationService(model, store)
    first = tmp_path / "workspace-a"
    second = tmp_path / "workspace-b"
    first.mkdir()
    second.mkdir()

    service.select_directory(first)
    old_request = "Review the first workspace."
    service.run(old_request)
    archived_id = store.session_id
    service.new_session(preserve_history=True)
    service.run("An unrelated active conversation.")
    active_id = store.session_id
    service.select_keep_chat_on_workspace_change(True)

    window = MainWindow(service, "workspace")
    monkeypatch.setattr(window.notifications, "notify", lambda *_: None)
    window.show()
    try:
        window._open_conversation(archived_id)
        wait_for(lambda: window.thread is None and window._history_list_thread is None)
        original_bands = tuple(window.chat._messages)
        assert original_bands

        window._select_directory(second)

        assert window._view_session_id == archived_id
        assert store.session_id == active_id
        assert tuple(window.chat._messages) == original_bands
        assert window.directory_badge.toolTip() == str(second.resolve())
        assert window.attachment_hint.isHidden()
        if turn_off_before_send:
            window.settings_button.click()
            assert window.workspace_switch_toggle.isChecked()
            window.workspace_switch_toggle.click()
            assert service.workspace_switch_settings.keep_chat_on_workspace_change is False
            window.settings_panel.hide()
            assert window.directory_badge.toolTip() == str(second.resolve())
        new_request = "Review the second workspace."
        window.input.setPlainText(new_request)
        assert window.submit()
        wait_for(lambda: window.thread is None and window._history_list_thread is None)

        assert store.session_id == archived_id
        assert service.selected_directory == second.resolve()
        assert window.directory_badge.toolTip() == str(second.resolve())
        assert [m["content"] for m in store.messages() if m["role"] == "user"] == [
            old_request, new_request,
        ]
        assert all(old_request not in m["content"] for m in model.calls[-1])
    finally:
        window.close()
        service.shutdown()

def test_browsed_question_answers_resume_the_selected_chat(app, tmp_path, monkeypatch):
    from app.conversation.questions import Question, QuestionBatch
    batch = QuestionBatch(version=1, questions=(Question(id="q", title="Which comparison?", kind="text"),))
    model = RecordingInference("```orsi_questions\n" + batch.model_dump_json() + "\n```")
    service = ConversationService(model, ConversationStore(tmp_path / "chat.json"))
    service.run("Help choose a comparison for the supplied project")
    old = service.store.session_id
    service.new_session(preserve_history=True)
    model.reply = "Unrelated answer"
    service.run("Unrelated conversation")
    current = service.store.session_id
    window = MainWindow(service, "question browsing")
    monkeypatch.setattr(window.notifications, "notify", lambda *_: None)
    window.show()
    try:
        window.history_button.click()
        wait_for(lambda: window._history_list_thread is None)
        window._open_conversation(old)
        wait_for(lambda: window.thread is None and window._history_list_thread is None)
        assert service.store.session_id == current and window._question_panel is not None
        model.reply = "Comparison selected"
        window.submit(question_answer="Compare performance")
        wait_for(lambda: window.thread is None and window._history_list_thread is None)
        assert service.store.session_id == old
        # A fast reply may settle before the admitted question panel finishes fading out.
        wait_for(lambda: window._question_panel is None)
        assert any(message.get("content") == "Help choose a comparison for the supplied project" for message in model.calls[-1])
        assert not any(message.get("content") == "Unrelated conversation" for message in model.calls[-1])
    finally:
        window.close()
        service.shutdown()

def test_archived_chat_keeps_old_question_without_reopening_form(app, tmp_path):
    from app.conversation.questions import Question, QuestionBatch

    batch = QuestionBatch(
        version=1, questions=(Question(id="q", title="Which comparison?", kind="text"),)
    )
    intro = "Let's choose a comparison."
    model = RecordingInference(f"{intro}\n\n```orsi_questions\n{batch.model_dump_json()}\n```")
    store = ConversationStore(tmp_path / "chat.json")
    service = ConversationService(model, store)
    first, second = tmp_path / "workspace-a", tmp_path / "workspace-b"
    first.mkdir()
    second.mkdir()
    window = None

    try:
        service.select_directory(first)
        service.run("Help choose a comparison for the supplied project")
        assert store.has_pending_questions()

        service.select_keep_chat_on_workspace_change(True)
        service.select_directory(second)
        assert not store.has_pending_questions()
        archived_id = store.session_id
        service.new_session(preserve_history=True)

        page = store.read_session_page(archived_id)
        assert page["latest_in_current_workspace"] is False
        assert page["messages"][-1].question_batch is not None

        window = MainWindow(service, "archived question")
        window.show()
        window._open_conversation(archived_id)
        wait_for(lambda: window.thread is None and window._history_list_thread is None)
        assert window._view_session_id == archived_id
        assert any(intro in str(message._content) for message in window.chat._messages)
        assert window._question_panel is None
    finally:
        if window is not None:
            window.close()
        service.shutdown()


def test_interrupted_continuation_keeps_earlier_pages_available(app, tmp_path, monkeypatch):
    from app.inference.completion import CompletionMetadata, IncompleteResponseError
    store = ConversationStore(tmp_path / "chat.json")
    store._commit(store._conversation.model_copy(update={"messages": stored_dialogue(30)}))
    old = store.session_id
    service = ConversationService(RecordingInference(), store)
    service.new_session(preserve_history=True)
    window = MainWindow(service, "interrupted paging")
    monkeypatch.setattr(window.notifications, "notify", lambda *_: None)
    def interrupt(_):
        raise IncompleteResponseError("Stopped by the user", CompletionMetadata(finish_reason="cancelled"),
            partial_text="Partially continued")
    monkeypatch.setattr(service.inference, "respond", interrupt)
    window.show()
    try:
        window._open_conversation(old)
        wait_for(lambda: window.thread is None and window._history_list_thread is None)
        window.input.setPlainText("Continue until interrupted")
        window.submit()
        wait_for(lambda: window.thread is None and window._history_list_thread is None)
        assert store.session_id == old and window.earlier_messages.isVisible()
        assert len(store.visible_messages()) == 32
        window.earlier_messages.click()
        wait_for(lambda: window.thread is None and window._history_list_thread is None)
        assert window._history_notice is None
        assert [str(message._content) for message in window.chat._messages[:6]] == [f"Message {i}." for i in range(18, 24)]
    finally:
        window.close()
        service.shutdown()


def test_view_cache_never_authorizes_invalid_engine_history_and_resume_failure_keeps_draft(app, tmp_path, monkeypatch, caplog):
    service = ConversationService(RecordingInference("Current result"), ConversationStore(tmp_path / "chat.json"))
    service.run("Current topic")
    current = service.store.session_id
    old = Conversation(messages=stored_dialogue(2))
    raw = old.model_dump(mode="json")
    raw["turns"] = [{"invalid-private-detail": "PRIVATE-TOOL-ARGUMENT"}]
    raw["messages"][0]["unexpected_tool_trace"] = "PRIVATE-TOOL-ARGUMENT"
    JsonStore(tmp_path / "archives" / "legacy.json").save(raw)
    window = MainWindow(service, "invalid history")
    notices = []
    monkeypatch.setattr(window.notifications, "notify", notices.append)
    window.show()
    try:
        window.history_button.click()
        wait_for(lambda: window._history_list_thread is None)
        window._open_conversation(old.conversation_id)
        wait_for(lambda: window.thread is None and window._history_list_thread is None)
        assert window._view_session_id == old.conversation_id and service.store.session_id == current
        assert not notices
        assert "PRIVATE-TOOL-ARGUMENT" not in (service.store._display_path(old.conversation_id) / "0.json").read_text()
        window.input.setPlainText("Preserve this unsent request")
        window.submit()
        wait_for(lambda: window.thread is None and window._history_list_thread is None)
        assert service.store.session_id == current and len(service.inference.calls) == 1
        assert window.input.toPlainText() == "Preserve this unsent request"
        assert "PRIVATE-TOOL-ARGUMENT" not in caplog.text
        assert notices == ["error"]
    finally:
        window.close()
        service.shutdown()
