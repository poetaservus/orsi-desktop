"""Session folder context and the composer selection boundary."""
import json
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QApplication, QFileDialog

from app.agent.bootstrap import build_agent_runtime
from app.conversation.orchestrator import ConversationService
from app.conversation.store import ConversationStore
from app.inference.protocol import ModelResponse
from app.security.host_access import HostAccessPolicy
from app.settings.agent import AgentFeatureConfig
from app.ui.main_window import MainWindow
from tests.test_attachment_composer import Recorder, windows, wait_for
from tests.test_t3_orchestration import Replay, call


DIRECTORY_MARKER = "\n\nSESSION WORKING DIRECTORY\n"


def selected_path(messages):
    system = next(message["content"] for message in messages
                  if message["role"] == "system" and DIRECTORY_MARKER in message["content"])
    payload = system.split(DIRECTORY_MARKER, 1)[1].split("\n", 1)[0]
    return Path(json.loads(payload)["selected_directory"])


def test_selected_project_summary_reaches_existing_file_tools(tmp_path):
    application = tmp_path / "application"
    application.mkdir()
    project = application / "project with spaces"
    project.mkdir()
    (project / "README.md").write_text("A compact task tracker.", encoding="utf-8")

    def discover(messages):
        assert messages[-1]["content"] == "summarize this project"
        return call("filesystem.list", {"path": str(selected_path(messages))}, "list")

    def read(messages):
        result = messages[-1]["result"]
        assert result["success"] and "README.md" in json.dumps(result)
        return call("filesystem.read_text", {"path": str(selected_path(messages) / "README.md")}, "read")

    def finish(messages):
        assert messages[-1]["result"]["success"]
        assert "A compact task tracker." in json.dumps(messages[-1])
        return ModelResponse.text("This project is a compact task tracker.")

    model = Replay([discover, read, finish, ModelResponse.text("No project selected.")])
    policy = HostAccessPolicy.portable_root(application)
    runtime = build_agent_runtime(model, config=AgentFeatureConfig(
        filesystem_stat_enabled=True, filesystem_list_enabled=True, filesystem_read_text_enabled=True),
        portable_root=application, state_directory=application / "state", host_access_policy=policy)
    service = ConversationService(model, ConversationStore(application / "state" / "conversation.json"),
        agent_runtime=runtime, portable_root=application, host_access_policy=policy)
    try:
        baseline = service._model_request().messages[0]
        capabilities = service.agent_capabilities
        service.select_directory(project)
        assert not model.requests and not runtime.executor.journal.records
        assert service.run("summarize this project") == "This project is a compact task tracker."
        assert len(service._turn_result.settled_calls) == 2
        assert all(selected_path(messages) == project for messages, _ in model.requests)
        assert service.store.visible_messages()[0].content == "summarize this project"
        assert service.host_access_policy is policy and service.portable_root == application
        assert service.agent_capabilities == capabilities
        service.select_directory(None)
        service.run("summarize this project")
        assert baseline in model.requests[-1][0]
        assert all(DIRECTORY_MARKER not in message["content"] for message in model.requests[-1][0]
                   if message["role"] == "system")
        assert service._turn_result.capability_calls == 0
    finally:
        service.shutdown()


def test_selection_is_atomic_persisted_and_cleared_by_new_session(tmp_path):
    model = Recorder("local", False)
    service = ConversationService(model, ConversationStore(tmp_path / "chat.json"))
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    baseline = service._model_request().messages[0]
    service.select_directory(first)
    service.run("summarize this project")
    first_chat = service.store.session_id
    service.select_directory(second)
    assert service.store.session_id != first_chat
    service.run("summarize this project")
    assert [selected_path(messages) for messages in model.requests] == [first, second]
    assert "SESSION WORKING DIRECTORY" not in service.store.path.read_text(encoding="utf-8")
    restarted = ConversationService(Recorder("local", False), ConversationStore(service.store.path))
    assert restarted.selected_directory == second
    assert restarted.store.read_session_page(first_chat)["working_directory"] == str(first)
    restarted.shutdown()
    for invalid in (Path("relative"), tmp_path / "missing", service.store.path):
        with pytest.raises(ValueError):
            service.select_directory(invalid)
        assert service.selected_directory == second
    service._run_lock.acquire()
    try:
        with pytest.raises(RuntimeError, match="current response"):
            service.select_directory(None)
    finally:
        service._run_lock.release()
    assert service.selected_directory == second
    service.new_session()
    assert service.selected_directory is None
    assert service._model_request().messages[0] == baseline
    service.shutdown()
    with pytest.raises(RuntimeError, match="closed"):
        service.select_directory(first)


def choose(window, path, monkeypatch):
    window.folder_placeholder.click()
    dialog = window._directory_picker
    assert type(dialog) is QFileDialog
    assert dialog.fileMode() == QFileDialog.FileMode.Directory
    assert dialog.testOption(QFileDialog.Option.ShowDirsOnly)
    assert not dialog.testOption(QFileDialog.Option.DontUseNativeDialog)
    monkeypatch.setattr(dialog, "selectedFiles", lambda: [str(path)])
    dialog.done(QFileDialog.DialogCode.Accepted)
    QApplication.processEvents()
    assert window._directory_picker is None


def test_picker_label_draft_cancel_replace_and_clear(windows, tmp_path, monkeypatch):
    window = windows()
    project = tmp_path / "orsi_rebuild"
    project.mkdir()
    baseline = window.service._model_request().messages[0]
    window.input.setPlainText("summarize this project")
    choose(window, project, monkeypatch)
    assert window.service.selected_directory is None
    assert window.input.toPlainText() == "summarize this project"
    assert "Send or clear the draft" in window.attachment_hint.toolTip()
    window.input.clear()
    choose(window, project, monkeypatch)
    assert window.service.selected_directory == project
    assert not window.input.toPlainText()
    assert window.attachment_hint.isHidden()
    window.attachment_hint.hide()
    window._refresh_attachment_composer()
    assert not window.directory_badge.isHidden() and window.composer.height() == 110
    badge = window.directory_badge
    assert badge.label.text() == project.name
    assert badge.toolTip() == str(project)
    folder = window.folder_placeholder.mapTo(window.composer, QPoint(0, 0))
    label = badge.mapTo(window.composer, QPoint(0, 0))
    assert 4 <= label.x() - (folder.x() + window.folder_placeholder.width()) <= 8
    assert abs((label.y() + badge.height() / 2)
               - (folder.y() + window.folder_placeholder.height() / 2)) <= 1
    window.folder_placeholder.click()
    dialog = window._directory_picker
    assert Path(dialog.directory().absolutePath()) == project
    window.folder_placeholder.click()
    assert window._directory_picker is dialog
    dialog.reject()
    assert window.service.selected_directory == project
    replacement = tmp_path / "another project"
    replacement.mkdir()
    choose(window, replacement, monkeypatch)
    assert window.directory_badge.label.text() == replacement.name
    window.input.setPlainText("summarize this project")
    window.submit()
    wait_for(lambda: window.thread is None)
    assert selected_path(window.service.inference.requests[-1]) == replacement
    assert window.service.selected_directory == replacement
    badge.clear_button.click()
    assert window.service.selected_directory is None and window.directory_badge.isHidden()
    window.attachment_hint.hide()
    window._refresh_attachment_composer()
    assert window.composer.height() == 110
    assert window.service._model_request().messages[0] == baseline


def test_picker_keeps_chat_and_updates_badge_when_enabled(windows, tmp_path, monkeypatch):
    window = windows()
    first = tmp_path / "workspace-a"
    second = tmp_path / "workspace-b"
    first.mkdir()
    second.mkdir()

    window.service.select_keep_chat_on_workspace_change(True)
    choose(window, first, monkeypatch)
    window.input.setPlainText("Review the first workspace.")
    window.submit()
    wait_for(lambda: window.thread is None)

    chat_id = window.service.store.session_id
    original_bands = tuple(window.chat._messages)
    assert original_bands

    choose(window, second, monkeypatch)

    assert window.service.store.session_id == chat_id
    assert tuple(window.chat._messages) == original_bands
    assert window.service.selected_directory == second.resolve()
    assert not window.directory_badge.isHidden()
    assert window.directory_badge.label.text() == second.name
    assert window.directory_badge.toolTip() == str(second.resolve())
    assert window.attachment_hint.isHidden()
def test_folder_label_elides_and_coexists_with_attachments(windows, tmp_path, monkeypatch):
    window = windows()
    path = tmp_path / ("a long working project name " * 5).strip()
    path.mkdir()
    choose(window, path, monkeypatch)
    window.attachment_hint.hide()
    window._refresh_attachment_composer()
    source = tmp_path / "notes.txt"
    source.write_text("Attachment", encoding="utf-8")
    window.attachment_tray.add_paths([source])
    wait_for(lambda: not window.attachment_tray.is_processing)
    badge = window.directory_badge
    assert badge.width() <= 220 and badge.label.text() != path.name
    assert badge.label.text() and badge.label.toolTip() == str(path)
    assert badge.label.textFormat() == Qt.TextFormat.PlainText
    assert window.composer.height() == 186
    window.theme_controller.select("conformist")
    QApplication.processEvents()
    assert badge.label.text() == badge.label.fontMetrics().elidedText(
        path.name, Qt.TextElideMode.ElideMiddle, badge.label.width())
    for width in (1280, 760):
        window.resize(width, 800)
        QApplication.processEvents()
        assert window.composer.rect().contains(badge.mapTo(window.composer, badge.rect().bottomRight()))
        badge_right = badge.mapTo(window.composer, badge.rect().topRight()).x()
        assert badge_right < window.composer_model_selector.mapTo(window.composer, QPoint()).x()
        for control in (window.composer_model_selector, window.reasoning_selector,
                        window.microphone_placeholder, window.action_slot):
            assert window.composer.rect().contains(control.mapTo(window.composer, control.rect().bottomRight()))
    window._set_busy(True)
    assert not window.folder_placeholder.isEnabled() and not badge.clear_button.isEnabled()
    window._set_busy(False)
    window._settings_worker_busy(True)
    assert not window.folder_placeholder.isEnabled() and not badge.clear_button.isEnabled()
    window._settings_worker_busy(False)
    window.create_new_session()
    wait_for(lambda: window.thread is None)
    assert window.service.selected_directory is None and window.directory_badge.isHidden()
    assert window.composer.height() == 110


def test_invalid_selection_and_closing_picker_preserve_draft(windows, tmp_path, monkeypatch):
    window = windows()
    choose(window, tmp_path, monkeypatch)
    window.input.setPlainText("Keep this draft")
    choose(window, tmp_path / "missing", monkeypatch)
    assert window.service.selected_directory == tmp_path
    assert window.directory_badge.toolTip() == str(tmp_path)
    assert window.input.toPlainText() == "Keep this draft"
    window.folder_placeholder.click()
    window.close()
    assert window._directory_picker is None


def test_window_restores_existing_service_selection(windows, tmp_path):
    project = tmp_path / "orsi_rebuild"
    project.mkdir()
    original = windows()
    original.service.select_directory(project)
    window = MainWindow(original.service, "test")
    try:
        window.show()
        QApplication.processEvents()
        assert window.directory_badge.label.text() == project.name
        assert window.composer.height() == 110
    finally:
        window.close()
