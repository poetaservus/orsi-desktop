"""Saved chat navigation uses existing history, never replays past operations."""
import json

import pytest
from PySide6.QtCore import Qt

from app.conversation.store import ConversationStore, TurnHistoryError
from app.conversation.orchestrator import ConversationService
from app.inference.protocol import ModelResponse
from app.agent.contracts import AgentRunResult, AgentRunStatus
from app.ui.main_window import MainWindow
from tests.test_conversation import RecordingInference
from tests.test_progress_narrative import app, task_service
from tests.test_attachment_composer import wait_for


def test_archives_restore_latest_context_without_duplicates_and_survive_restart(tmp_path):
    store = ConversationStore(tmp_path / "chat.json")
    first = store.session_id
    store.append("user", "First conversation")
    store.append("assistant", "First result")
    store.new_session(preserve_history=True)
    second = store.session_id
    store.append("user", "Second conversation")
    store.restore_session(first)
    store.append("user", "Continue first")
    store.restore_session(second)
    store.restore_session(first)
    assert [message.content for message in store.visible_messages()] == [
        "First conversation", "First result", "Continue first"]
    assert len(store.list_sessions()) == 2
    assert store.list_sessions()[0]["current"]
    restarted = ConversationStore(store.path)
    restarted.new_session(preserve_history=True)  # The existing startup behavior.
    restarted.restore_session(first)
    assert restarted.session_id == first and restarted.messages() == store.messages()


@pytest.mark.parametrize("failure", ["missing", "archive", "active"])
def test_switch_failure_preserves_current_and_target(tmp_path, monkeypatch, failure):
    store = ConversationStore(tmp_path / "chat.json")
    first = store.session_id
    store.append("user", "Saved first")
    store.new_session(preserve_history=True)
    current = store.session_id
    store.append("user", "Keep current")
    archive = store._archive_path(first)
    original = archive.read_bytes()
    save = store._save_document
    def fail(path, value):
        if (path == store.path) == (failure == "active"):
            raise OSError("Synthetic storage failure")
        save(path, value)
    if failure != "missing":
        monkeypatch.setattr(store, "_save_document", fail)
    if failure == "archive":
        def fail_snapshot(*args, **kwargs):
            raise OSError("Synthetic storage failure")
        monkeypatch.setattr(store._store, "snapshot", fail_snapshot)
    with pytest.raises((TurnHistoryError, OSError)):
        store.restore_session("../../outside" if failure == "missing" else first)
    assert store.session_id == current and store.messages()[0]["content"] == "Keep current"
    assert archive.read_bytes() == original
    assert json.loads(store.path.read_text())["conversation_id"] == current


def test_legacy_archive_names_corrupt_files_and_unfinished_work_are_preserved(tmp_path):
    store = ConversationStore(tmp_path / "chat.json")
    first = store.session_id
    store.begin_turn("Unfinished task")
    store.new_session(preserve_history=True)
    original = store._archive_path(first)
    legacy = original.with_name("old-random-archive.json")
    original.rename(legacy)
    corrupt = legacy.with_name("broken.json")
    corrupt.write_text("broken history")
    assert first in {item["session_id"] for item in store.list_sessions()}
    with pytest.raises(TurnHistoryError, match="unfinished"):
        store.restore_session(first)
    assert legacy.exists() and corrupt.read_text() == "broken history"


def test_resume_real_tool_history_changes_context_without_replaying_tools(tmp_path):
    service, model, runtime, _ = task_service(tmp_path)
    project = tmp_path / "project"
    project.mkdir()
    try:
        service.select_directory(project)
        service.run("Inspect the first conversation's files")
        first = service.store.session_id
        service.new_session(preserve_history=True)
        model.responses.append(ModelResponse.text("Second answer"))
        service.run("Unrelated second conversation")
        requests = len(model.requests)
        assert service.selected_directory is None
        service.restore_session(first)
        assert len(model.requests) == requests and service.selected_directory == project
        model.responses.append(ModelResponse.text("Continued first answer"))
        assert service.run("Continue from that result") == "Continued first answer"
        history = model.requests[-1]
        assert any(message.get("content") == "Inspect the first conversation's files" for message in history)
        assert not any(message.get("content") == "Unrelated second conversation" for message in history)
        assert len(service.store.turns()[0].settled_calls) == 2
        assert not service.store.turns()[-1].settled_calls
        assert len(model.requests) == requests + 1
        service._run_lock.acquire()
        try:
            with pytest.raises(RuntimeError, match="current response"):
                service.restore_session(first)
        finally:
            service._run_lock.release()
    finally:
        service.shutdown()


@pytest.mark.parametrize("protected", [False, True])
def test_saved_attachments_and_profile_isolation_survive_navigation(tmp_path, protected):
    session = None
    if protected:
        from app.vault.engine import Vault
        from app.vault.session import ProfileSession
        session = ProfileSession(Vault.create(tmp_path / "profile", b"synthetic-history-password"))
        path = session.storage_path("state/conversation_v1/conversation.json")
    else:
        path = tmp_path / "chat.json"
    store = ConversationStore(path)
    first = store.session_id
    ref = store.attachment_store.import_bytes(b"Private attachment source", name="source.txt", draft=True)
    turn = store.begin_turn("Private history title", attachments=[ref])
    store.finish_turn(turn, AgentRunResult(status=AgentRunStatus.COMPLETED, assistant_text="Read source",
        steps=1, capability_calls=0, protocol_failures=0), "Read source")
    store.new_session(preserve_history=True)
    store.restore_session(first)
    assert store.visible_messages()[0].attachments == (ref,)
    store.attachment_store.verify(ref)
    assert not store.attachment_store.discard_draft(ref)
    other = ConversationStore(tmp_path / "other-profile" / "chat.json")
    assert first not in {item["session_id"] for item in other.list_sessions()}
    if session is not None:
        from app.vault.types import VaultLocked
        session.lock()  # Release the exclusive vault lease before inspecting ciphertext files.
        for file in (tmp_path / "profile").rglob("*"):
            if file.is_file():
                assert b"Private history title" not in file.read_bytes()
                assert b"Private attachment source" not in file.read_bytes()
        with pytest.raises(VaultLocked):
            store.list_sessions()


def test_sidebar_reopens_chat_continues_context_and_keeps_unsent_text(app, tmp_path, monkeypatch):
    model = RecordingInference("First result")
    service = ConversationService(model, ConversationStore(tmp_path / "chat.json"))
    service.run("First topic")
    first = service.store.session_id
    window = MainWindow(service, "history")
    monkeypatch.setattr(window.notifications, "notify", lambda *_: None)
    window.show()
    try:
        window.input.setPlainText("Unsent first draft")
        window.new_session_button.click()
        wait_for(lambda: window.thread is None and window._history_list_thread is None)
        assert service.store.session_id == first
        model.reply = "Second result"
        window.input.setPlainText("Second topic")
        window.submit()
        wait_for(lambda: window.thread is None)
        second = service.store.session_id
        assert second != first
        window.input.setPlainText("Unsent second draft")
        window.history_button.click()
        wait_for(lambda: window._history_list_thread is None)
        sidebar = window.history_sidebar
        assert sidebar.isVisible() and sidebar.list.count() == 2
        sidebar.search.setText("first topic")
        assert sum(not sidebar.list.item(index).isHidden() for index in range(sidebar.list.count())) == 1
        item = next(sidebar.list.item(index) for index in range(sidebar.list.count())
            if sidebar.list.item(index).data(Qt.ItemDataRole.UserRole) == first)
        sidebar.list.itemClicked.emit(item)
        assert window.thread is not None
        wait_for(lambda: window.thread is None and window._history_list_thread is None)
        assert service.store.session_id == second and window._view_session_id == first
        assert window.input.toPlainText() == "Unsent first draft"
        assert [str(message._content) for message in window.chat._messages] == ["First topic", "First result"]
        assert not window._intro_active
        wait_for(lambda: window.history_dock.animation.state() == window.history_dock.animation.State.Stopped)
        window.resize(760, 650)
        app.processEvents()
        assert window.chat.width() <= 488
        assert all(band.width() == window.chat._message_area_width() for band in window.chat._message_bands)
        assert window.chat._content.width() <= window.chat.viewport().width()
        window.grab().save(str(tmp_path / "history-narrow.png"))
        sidebar.search.clear()
        window._open_conversation(second)
        wait_for(lambda: window.thread is None and window._history_list_thread is None)
        assert window.input.toPlainText() == "Unsent second draft"
        window._open_conversation(first)
        wait_for(lambda: window.thread is None and window._history_list_thread is None)
        model.reply = "First continued"
        window.input.setPlainText("Continue first")
        window.submit()
        assert not sidebar.list.isEnabled()
        window._open_conversation(second)
        assert window._view_session_id == first
        wait_for(lambda: window.thread is None)
        wait_for(lambda: window._history_list_thread is None)
        assert service.store.session_id == first
        assert any(message.get("content") == "First topic" for message in model.calls[-1])
        assert not any(message.get("content") == "Second topic" for message in model.calls[-1])
        source = tmp_path / "unsent.txt"
        source.write_text("Unsent attachment")
        window.attachment_tray.add_paths([source])
        wait_for(lambda: not window.attachment_tray.is_processing)
        references = window.attachment_tray.references
        window._open_conversation(second)
        assert service.store.session_id == first and window.attachment_tray.references == references
        assert sidebar.status.isVisible()
        window.resize(1280, 800)
        app.processEvents()
        window.grab().save(str(tmp_path / "history-wide.png"))
        sidebar.dismissed.emit()
        wait_for(sidebar.isHidden)
        assert not window.history_button.isChecked() and sidebar.isHidden()
        window._clear_profile_view()
        assert sidebar.list.count() == 0 and not window._conversation_drafts
    finally:
        window.close()
        service.shutdown()
