import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QMimeData, QPoint, QPointF, QTimer, QUrl, Qt
from PySide6.QtGui import QImage, QColor, QDragEnterEvent, QDropEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QLabel

from app.conversation.attachment_processing import AttachmentProcessor
from app.conversation.orchestrator import ConversationService
from app.conversation.store import ConversationStore
from app.inference.engine import InferenceEngine
from app.ui.attachments import AttachmentPreparationWorker
from app.ui.main_window import MainWindow


class Recorder(InferenceEngine):
    def __init__(self, mode, enabled):
        self.mode = mode
        self.supports_attachment_inputs = enabled
        self.requests = []

    def respond(self, messages):
        self.requests.append(messages)
        return "Reply"

    def respond_with_attachments(self, messages, *, attachment_store):
        self.requests.append(messages)
        return "Attachment reply"

    def count_attachment_message_tokens(self, messages):
        return 500


def wait_for(predicate, timeout=10):
    deadline = monotonic() + timeout
    while not predicate():
        assert monotonic() < deadline, "GUI worker did not settle"
        QApplication.processEvents()
        # QTest.qWait can hold the Python GIL while pumping Qt, starving the
        # Python preparation worker. The real QApplication loop releases it.
        sleep(0.01)
    QApplication.processEvents()


@pytest.fixture
def windows(tmp_path, monkeypatch):
    # These tests supply synthetic OS selections/cancellation. Keep the actual
    # native dialog configuration and Qt signals, without opening Shell UI that
    # cannot be reliably driven by QFileDialog.accept()/reject() from a test.
    monkeypatch.setattr(QFileDialog, "open", lambda self: None)
    app = QApplication.instance() or QApplication([])
    values = []
    def make(mode="local", enabled=False):
        root = tmp_path / str(len(values))
        engine = Recorder(mode, enabled)
        service = ConversationService(engine, ConversationStore(root / "chat.json"))
        inference = SimpleNamespace(mode=mode, available_modes=("local", "cloud"), context_length=8192,
            cloud_has_api_key=True, cloud_provider_name="Cloud", consume_notice=lambda: None,
            close=lambda: None)
        def set_mode(mode):
            inference.mode = engine.mode = mode
        inference.set_mode = set_mode
        engine.set_mode = set_mode  # Match the service-owned mode boundary used by the real Hybrid backend.
        window = MainWindow(service, "test", inference=inference)
        window.resize(1280, 800)
        window.show()
        QApplication.processEvents()
        values.append(window)
        return window
    yield make
    for window in values:
        window.close()
        wait_for(lambda: not window.attachment_tray.is_processing and window.thread is None)
        window.close()
    QApplication.processEvents()


def text_file(tmp_path, name="file.txt", content="file contents"):
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    return path


def test_plus_opens_single_file_picker_in_local_and_prepares_draft(windows, tmp_path, monkeypatch):
    window = windows()
    path = text_file(tmp_path)
    window.add_placeholder.click()
    dialog = window._attachment_picker
    assert dialog.fileMode() == QFileDialog.FileMode.ExistingFile
    assert type(dialog) is QFileDialog
    assert not dialog.testOption(QFileDialog.Option.DontUseNativeDialog)
    monkeypatch.setattr(dialog, "selectedFiles", lambda: [str(path)])
    dialog.done(QFileDialog.DialogCode.Accepted)
    wait_for(lambda: not window.attachment_tray.is_processing)
    assert window._attachment_picker is None and window.attachment_tray.ready and window.attachment_tray.count == 1
    ref = window.attachment_tray.references[0]
    assert AttachmentProcessor(window.service.store.attachment_store).load(ref).text == "file contents"
    assert window.composer.height() == 186 and not window.attachment_tray.isHidden()
    assert window.folder_placeholder.toolTip() == "Choose working folder"


def test_cloud_picker_accepts_multiple_in_order_without_small_cap(windows, tmp_path, monkeypatch):
    window = windows("cloud")
    paths = [text_file(tmp_path, f"{i}.txt", str(i)) for i in range(12)]
    window.add_placeholder.click()
    dialog = window._attachment_picker
    assert dialog.fileMode() == QFileDialog.FileMode.ExistingFiles
    assert type(dialog) is QFileDialog
    assert not dialog.testOption(QFileDialog.Option.DontUseNativeDialog)
    monkeypatch.setattr(dialog, "selectedFiles", lambda: [str(p) for p in paths])
    dialog.done(QFileDialog.DialogCode.Accepted)
    wait_for(lambda: not window.attachment_tray.is_processing)
    assert [ref.name for ref in window.attachment_tray.references] == [p.name for p in paths]
    assert window.attachment_tray.ready and window.attachment_tray.count == 12


def test_local_limit_is_atomic_across_picker_drop_and_paste(windows, tmp_path):
    window = windows()
    paths = [text_file(tmp_path, f"{i}.txt") for i in range(2)]
    window.attachment_tray.add_paths(paths)
    assert window.attachment_tray.count == 0 and "one file or image" in window.attachment_hint.toolTip()
    window.attachment_tray.add_paths(paths[:1])
    wait_for(lambda: not window.attachment_tray.is_processing)
    image = QImage(20, 20, QImage.Format.Format_RGB32)
    image.fill(QColor("red"))
    mime = QMimeData()
    mime.setImageData(image)
    window.input.insertFromMimeData(mime)
    assert window.attachment_tray.count == 1
    assert window.attachment_tray.references[0].name == "0.txt"


def test_clipboard_image_is_encoded_in_worker_and_has_thumbnail(windows):
    window = windows()
    image = QImage(160, 120, QImage.Format.Format_RGB32)
    image.fill(QColor("#778899"))
    QApplication.clipboard().setImage(image)
    window.input.paste()
    wait_for(lambda: not window.attachment_tray.is_processing)
    ref = window.attachment_tray.references[0]
    assert ref.name == "Clipboard image.png" and ref.kind == "image"
    entry = next(iter(window.attachment_tray._entries.values()))
    assert not entry["preview"].pixmap().isNull()
    assert entry["prepared"].processed.width == 160
    assert window.input.toPlainText() == ""


def test_local_file_urls_are_attached_and_remote_links_remain_text(windows, tmp_path):
    window = windows()
    path = text_file(tmp_path)
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(path))])
    window.input.insertFromMimeData(mime)
    wait_for(lambda: not window.attachment_tray.is_processing)
    assert window.attachment_tray.references[0].name == path.name and window.input.toPlainText() == ""
    remote = QMimeData()
    remote.setText("https://example.com/image.png")
    remote.setUrls([QUrl("https://example.com/image.png")])
    window.input.insertFromMimeData(remote)
    assert window.attachment_tray.count == 1
    assert "https://example.com/image.png" in window.input.toPlainText()


def test_remove_restores_compact_composer_and_allows_next_file(windows, tmp_path):
    window = windows()
    path = text_file(tmp_path)
    window.attachment_tray.add_paths([path])
    wait_for(lambda: not window.attachment_tray.is_processing)
    entry = next(iter(window.attachment_tray._entries.values()))
    entry["remove"].click()
    assert window.attachment_tray.count == 0 and window.composer.height() == 110
    window.attachment_tray.add_paths([path])
    wait_for(lambda: not window.attachment_tray.is_processing)
    assert window.attachment_tray.count == 1


def test_gate_preserves_text_and_attachments_without_inference_or_key_prompt(windows, tmp_path, monkeypatch):
    window = windows("cloud")
    window.attachment_tray.add_paths([text_file(tmp_path)])
    wait_for(lambda: not window.attachment_tray.is_processing)
    window.input.setPlainText("Read this carefully")
    monkeypatch.setattr(window, "_ensure_cloud_ready", lambda: pytest.fail("Unexpected credential prompt"))
    window.submit()
    assert window.input.toPlainText() == "Read this carefully" and window.attachment_tray.count == 1
    assert not window.service.inference.requests and window.service.store.messages() == []
    assert window.thread is None and "not enabled" in window.attachment_hint.toolTip()


def test_attachment_only_dispatch_uses_verified_references_when_adapter_ready(windows, tmp_path):
    window = windows(enabled=True)
    window.attachment_tray.add_paths([text_file(tmp_path)])
    wait_for(lambda: not window.attachment_tray.is_processing)
    reference = window.attachment_tray.references[0]
    window.submit()
    wait_for(lambda: window.thread is None)
    assert window.service.store.visible_messages()[0].content == ""
    assert window.service.store.visible_messages()[0].attachments == (reference,)
    assert window.attachment_tray.count == 0
    labels = window.chat._messages[0].findChildren(QLabel, "messageAttachment")
    assert labels[0].text() == "File · file.txt"
    assert window.chat._messages[1]._content == "Attachment reply"


def test_local_document_adapter_sends_prepared_text_and_retains_reference(windows, tmp_path):
    window = windows()
    window.service.inference.supports_local_document_inputs = True
    window.attachment_tray.add_paths([text_file(tmp_path, content="Local document evidence")])
    wait_for(lambda: not window.attachment_tray.is_processing)
    reference = window.attachment_tray.references[0]
    window.input.setPlainText("Explain this document")
    window.submit()
    wait_for(lambda: window.thread is None)
    assert window.attachment_tray.count == 0
    request = window.service.inference.requests[0]
    assert "Local document evidence" in request[-1]["content"]
    assert "attachments" not in request[-1]
    assert window.service.store.visible_messages()[0].attachments == (reference,)
    assert window.chat._messages[-1]._content == "Reply"


@pytest.mark.parametrize("archived", [False, True])
def test_reopened_history_displays_saved_image_after_original_is_removed(windows, tmp_path, archived):
    window = windows("cloud", enabled=True)
    source = tmp_path / "saved-photo.png"
    image = QImage(320, 200, QImage.Format.Format_RGB32)
    image.fill(QColor("#4455cc"))
    assert image.save(str(source))
    window.attachment_tray.add_paths([source])
    wait_for(lambda: not window.attachment_tray.is_processing)
    ref = window.attachment_tray.references[0]
    window.input.setPlainText("Remember this picture")
    window.submit()
    wait_for(lambda: window.thread is None)
    source.unlink()
    path = window.service.store.path
    if archived:
        window.service.store.new_session(preserve_history=True)
        path = next((path.parent / "archives").glob("*.json"))
    store = ConversationStore(path)
    window.close()
    reopened = MainWindow(ConversationService(Recorder("cloud", True), store), "test")
    reopened.resize(1280, 800)
    reopened.show()
    try:
        wait_for(lambda: ref.id in reopened.chat.image_loader._images)
        assert not reopened.chat.image_loader._images[ref.id].isNull()
        assert reopened.chat._messages[0].image_strip.previews[0].reference == ref
        assert reopened.chat._messages[0].label.text() == "Remember this picture"
    finally:
        reopened.chat.image_loader.clear()
        wait_for(lambda: reopened.chat.image_loader.pool.activeThreadCount() == 0)
        reopened.close()


def saved_picture(window, color="#3366aa", name="original.png"):
    from PySide6.QtCore import QBuffer, QIODevice
    image = QImage(1800, 1000, QImage.Format.Format_RGB32)
    image.fill(QColor(color))
    buffer = QBuffer()
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    assert image.save(buffer, "PNG")
    ref = window.service.store.attachment_store.import_bytes(bytes(buffer.data()), name=name)
    return ref


@pytest.mark.parametrize("all_images", [False, True])
def test_viewer_cloud_reply_reuses_original_references_and_normal_send_path(windows, all_images):
    window = windows("cloud", enabled=True)
    refs = (saved_picture(window), saved_picture(window, "#dd8822", "second.png"))
    window.chat.add_message("User", "Earlier images", attachments=refs)
    window._open_image_viewer(refs, 1)
    viewer = window._image_viewer
    wait_for(lambda: refs[1].id in viewer.loader._images)
    viewer.include_all.setChecked(all_images)
    viewer.prompt.setPlainText("Look at the fine detail")
    viewer.send.click()
    wait_for(lambda: window.thread is None and window._pending_image_reply is None and not window.attachment_tray.is_processing)
    expected = refs if all_images else refs[1:]
    assert window.service.store.visible_messages()[0].attachments == expected
    assert window.service.store.visible_messages()[0].content == "Look at the fine detail"
    assert window.service.store.visible_messages()[0].skill_name is None
    assert window.attachment_tray.count == 0 and window._image_viewer is None
    assert len(window.service.inference.requests) == 1
    for ref in refs:
        window.service.store.attachment_store.verify(ref)


def test_viewer_reply_protects_main_composer_draft(windows):
    window = windows("cloud", enabled=True)
    ref = saved_picture(window)
    window.input.setPlainText("My existing draft")
    window._open_image_viewer((ref,), 0)
    viewer = window._image_viewer
    wait_for(lambda: ref.id in viewer.loader._images)
    viewer.prompt.setPlainText("Another prompt")
    viewer.send.click()
    assert window.input.toPlainText() == "My existing draft"
    assert not window.service.inference.requests and window.attachment_tray.count == 0
    assert "has a draft" in viewer.status.text()
    viewer.reject()


def test_closing_viewer_during_preparation_cancels_auto_send_but_keeps_draft(windows, monkeypatch):
    from app.conversation import cloud_attachments
    window = windows("cloud", enabled=True)
    ref = saved_picture(window)
    entered, release = Event(), Event()
    original = cloud_attachments.prepare_cloud_attachment
    def delayed(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        return original(*args, **kwargs)
    monkeypatch.setattr(cloud_attachments, "prepare_cloud_attachment", delayed)
    window._open_image_viewer((ref,), 0)
    viewer = window._image_viewer
    wait_for(lambda: ref.id in viewer.loader._images)
    viewer.prompt.setPlainText("A prompt to keep")
    viewer.send.click()
    wait_for(entered.is_set)
    viewer.reject()
    release.set()
    wait_for(lambda: not window.attachment_tray.is_processing)
    assert not window.service.inference.requests
    assert window.input.toPlainText() == "A prompt to keep" and window.attachment_tray.references == (ref,)
    window.attachment_tray.clear()
    window.service.store.attachment_store.verify(ref)


@pytest.mark.parametrize("vision", [False, True])
def test_local_viewer_reply_keeps_one_original_and_respects_model_image_gate(windows, vision):
    window = windows()
    engine = window.service.inference
    engine.supports_local_document_inputs = True
    engine.supports_local_image_inputs = vision
    engine.prepare_image_inputs = lambda: None
    engine.count_image_message_tokens = lambda messages: 600
    refs = (saved_picture(window), saved_picture(window, "blue", "other.png"))
    window._open_image_viewer(refs, 1)
    viewer = window._image_viewer
    wait_for(lambda: refs[1].id in viewer.loader._images)
    assert not viewer.include_all.isEnabled()
    viewer.prompt.setPlainText("Inspect this")
    viewer.send.click()
    wait_for(lambda: not window.attachment_tray.is_processing and window.thread is None)
    if vision:
        assert window.service.store.visible_messages()[0].attachments == refs[1:]
        assert len(engine.requests) == 1 and window.attachment_tray.count == 0
    else:
        assert not engine.requests and window.input.toPlainText() == "Inspect this"
        assert window.attachment_tray.references == refs[1:]
        assert "vision model" in window.attachment_hint.toolTip()


def test_local_image_gate_keeps_draft_and_reports_vision_requirement(windows, tmp_path):
    window = windows()
    window.service.inference.supports_local_document_inputs = True
    image = QImage(30, 30, QImage.Format.Format_RGB32)
    image.fill(QColor("white"))
    mime = QMimeData()
    mime.setImageData(image)
    window.attachment_tray.add_mime(mime)
    wait_for(lambda: not window.attachment_tray.is_processing)
    window.input.setPlainText("Read image")
    window.submit()
    assert window.thread is None and not window.service.inference.requests
    assert window.attachment_tray.count == 1 and window.input.toPlainText() == "Read image"
    assert "vision model" in window.attachment_hint.toolTip()


def test_selected_vision_model_dispatches_image_without_automatic_skill(windows, tmp_path):
    window = windows()
    engine = window.service.inference
    engine.supports_local_document_inputs = True
    engine.supports_local_image_inputs = True
    engine.prepare_image_inputs = lambda: None
    engine.count_image_message_tokens = lambda messages: 600
    image = QImage(30, 30, QImage.Format.Format_RGB32);image.fill(QColor("white"))
    mime = QMimeData();mime.setImageData(image)
    window.attachment_tray.add_mime(mime)
    wait_for(lambda: not window.attachment_tray.is_processing)
    ref = window.attachment_tray.references[0]
    window.input.setPlainText("Read image")
    window.submit()
    wait_for(lambda: window.thread is None)
    assert window.attachment_tray.count == 0
    assert window.service.store.visible_messages()[0].attachments == (ref,)
    assert isinstance(engine.requests[0][-1]["content"], list)
    assert window.service.store.visible_messages()[0].skill_name is None
    assert window.chat._messages[-1]._content == "Reply"
    wait_for(lambda: ref.id in window.chat.image_loader._images)
    assert not window.chat.image_loader._images[ref.id].isNull()
    assert window.chat._messages[0].image_strip.previews[0].reference == ref


def test_failed_file_can_be_removed_and_does_not_reach_model(windows, tmp_path):
    window = windows()
    path = tmp_path / "bad.exe"
    path.write_bytes(b"MZ binary")
    window.attachment_tray.add_paths([path])
    wait_for(lambda: not window.attachment_tray.is_processing)
    assert not window.attachment_tray.ready and "Unsupported file type" in window.attachment_hint.toolTip()
    window.submit()
    assert window.thread is None and not window.service.inference.requests
    window.attachment_tray.remove(next(iter(window.attachment_tray._entries)))
    assert window.attachment_tray.ready and window.attachment_tray.count == 0


def test_mode_switch_keeps_cloud_draft_and_requires_local_limit(windows, tmp_path):
    window = windows("cloud")
    window.attachment_tray.add_paths([text_file(tmp_path, "1.txt"), text_file(tmp_path, "2.txt")])
    wait_for(lambda: not window.attachment_tray.is_processing)
    window.model_selector.setCurrentIndex(window.model_selector.findData("local"))
    assert window.attachment_tray.count == 2 and not window.attachment_tray.ready
    assert "Remove the extra attachments" in window.attachment_hint.toolTip()
    window.attachment_tray.remove(next(iter(window.attachment_tray._entries)))
    assert window.attachment_tray.ready


def test_background_preparation_keeps_gui_responsive_and_remove_cancels(windows, tmp_path, monkeypatch):
    window = windows()
    entered = Event()
    original = AttachmentProcessor.prepare
    def delayed(self, ref, *, cancellation=None):
        entered.set()
        assert cancellation.wait(5), "Draft removal did not cancel preparation"
        cancellation.raise_if_cancelled()
        return original(self, ref, cancellation=cancellation)
    monkeypatch.setattr(AttachmentProcessor, "prepare", delayed)
    window.attachment_tray.add_paths([text_file(tmp_path)])
    wait_for(entered.is_set)
    ticks = []
    QTimer.singleShot(0, lambda: ticks.append(True))
    window.input.setPlainText("Still typing")
    wait_for(lambda: bool(ticks))
    window.attachment_tray.remove(next(iter(window.attachment_tray._entries)))
    wait_for(lambda: not window.attachment_tray.is_processing)
    assert window.input.toPlainText() == "Still typing" and not window.service.inference.requests


def test_close_cancels_preparation_and_waits_for_thread_to_release(windows, tmp_path, monkeypatch):
    window = windows()
    entered = Event()
    def delayed(self, ref, *, cancellation=None):
        entered.set()
        assert cancellation.wait(5)
        cancellation.raise_if_cancelled()
    monkeypatch.setattr(AttachmentProcessor, "prepare", delayed)
    window.attachment_tray.add_paths([text_file(tmp_path)])
    wait_for(entered.is_set)
    window.close()
    wait_for(lambda: not window.attachment_tray.is_processing and not window.isVisible())
    assert not window.service.inference.requests


def test_new_session_preserves_prepared_draft_until_removed(windows, tmp_path):
    window = windows()
    window.attachment_tray.add_paths([text_file(tmp_path)])
    wait_for(lambda: not window.attachment_tray.is_processing)
    window.create_new_session()
    wait_for(lambda: window.thread is None)
    assert window.attachment_tray.count == 1 and not window._pending_new_chat
    window.attachment_tray.clear()
    window.create_new_session()
    assert window._pending_new_chat and window.composer.height() == 110


def test_first_send_with_file_uses_new_conversation_owner(windows, tmp_path):
    window = windows("cloud", enabled=True)
    service = window.service
    service.run("Remember this fictional old case")
    old = service.store.session_id
    window.create_new_session()
    window.attachment_tray.add_paths([text_file(tmp_path, content="New fictional case")])
    wait_for(lambda: not window.attachment_tray.is_processing)
    ref = window.attachment_tray.references[0]
    assert ref.conversation_id != old
    assert service.store.session_id == old
    window.input.setPlainText("Read this file")
    window.submit()
    wait_for(lambda: window.thread is None)
    assert service.store.session_id == ref.conversation_id
    assert service.store.visible_messages()[0].attachments == (ref,)
    assert "fictional old case" not in str(service.inference.requests[-1])


def test_attach_when_browsing_uses_displayed_conversation_owner(windows, tmp_path):
    window = windows("cloud", enabled=True)
    service = window.service
    service.run("Fictional archived case")
    archived = service.store.session_id
    service.new_session(preserve_history=True)
    service.run("Fictional active case")
    active = service.store.session_id
    window._open_conversation(archived)
    wait_for(lambda: window.thread is None and window._view_session_id == archived)
    window.attachment_tray.add_paths([text_file(tmp_path, content="More fictional archive evidence")])
    wait_for(lambda: not window.attachment_tray.is_processing)
    ref = window.attachment_tray.references[0]
    assert ref.conversation_id == archived and service.store.session_id == active
    window.input.setPlainText("Add this file to the case")
    window.submit()
    wait_for(lambda: window.thread is None)
    assert service.store.session_id == archived
    assert service.store.visible_messages()[-2].attachments == (ref,)
    assert "Fictional active case" not in str(service.inference.requests[-1])


def test_plain_text_paste_and_enter_keep_existing_behavior(windows):
    window = windows()
    QApplication.clipboard().setText("Plain text")
    window.input.paste()
    QTest.keyClick(window.input, Qt.Key.Key_Return)
    wait_for(lambda: window.thread is None)
    assert window.service.store.messages()[0] == {"role": "user", "content": "Plain text"}
    assert window.attachment_tray.count == 0


def test_window_drop_accepts_local_file_mime(windows, tmp_path):
    window = windows()
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(text_file(tmp_path)))])
    enter = QDragEnterEvent(QPoint(300, 400), Qt.DropAction.CopyAction, mime,
                           Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    window.dragEnterEvent(enter)
    assert enter.isAccepted()
    drop = QDropEvent(QPointF(300, 400), Qt.DropAction.CopyAction, mime,
                     Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    window.dropEvent(drop)
    assert drop.isAccepted()
    wait_for(lambda: not window.attachment_tray.is_processing)
    assert window.attachment_tray.references[0].name == "file.txt"


def test_attachment_gate_preserves_manual_skill_selection(windows, tmp_path):
    window = windows()
    window.attachment_tray.add_paths([text_file(tmp_path)])
    wait_for(lambda: not window.attachment_tray.is_processing)
    window.skill_picker.selected_name = "user-selected-skill"
    window.input.setPlainText("Keep this draft")
    window.submit()
    assert window.skill_picker.selected_name == "user-selected-skill"
    assert window.input.toPlainText() == "Keep this draft"
    assert window.service.active_skill is None and not window.service.inference.requests


def test_cloud_capacity_rejection_preserves_complete_composer_draft(windows, tmp_path, monkeypatch):
    from app.conversation import cloud_attachments
    window = windows('cloud', enabled=True)
    window.service.inference.validate_attachment_selection = cloud_attachments.validate_sources
    window.attachment_tray.add_paths([text_file(tmp_path, 'one.txt'), text_file(tmp_path, 'two.txt')])
    wait_for(lambda: not window.attachment_tray.is_processing)
    references = window.attachment_tray.references
    monkeypatch.setattr(cloud_attachments, 'MAX_FILE_BYTES', sum(r.size_bytes for r in references) - 1)
    window.input.setPlainText('Keep this cloud draft')
    window.skill_picker.selected_name = 'user-selected-skill'
    window.submit()
    assert window.attachment_tray.references == references
    assert window.input.toPlainText() == 'Keep this cloud draft'
    assert window.skill_picker.selected_name == 'user-selected-skill'
    assert not window.service.inference.requests and window.thread is None


def test_worker_preflight_failure_restores_same_sources_and_text_for_manual_retry(windows, tmp_path):
    window = windows('cloud', enabled=True)
    window.attachment_tray.add_paths([text_file(tmp_path)])
    wait_for(lambda: not window.attachment_tray.is_processing)
    references = window.attachment_tray.references
    def reject(*args, **kwargs):
        raise ValueError('Synthetic source preflight rejection')
    window.service.inference.prepare_attachment_context = reject
    window.input.setPlainText('  Preserve this exact draft  ')
    window.submit()
    wait_for(lambda: window.thread is None)
    assert window.input.toPlainText() == '  Preserve this exact draft  '
    assert window.attachment_tray.references == references and window.attachment_tray.ready
    assert not window.service.store.messages() and not window.service.inference.requests
    assert not any(message.from_user for message in window.chat._messages)
    del window.service.inference.prepare_attachment_context
    window.submit()
    wait_for(lambda: window.thread is None)
    assert window.attachment_tray.count == 0 and window.input.toPlainText() == ''
    assert len(window.service.inference.requests) == 1
    assert window.service.store.visible_messages()[0].attachments == references
    for ref in references:
        window.service.store.attachment_store.verify(ref)


def test_failed_attachment_submission_restores_selected_skill_chip(windows, tmp_path):
    window = windows('cloud', enabled=True)
    window.attachment_tray.add_paths([text_file(tmp_path)])
    wait_for(lambda: not window.attachment_tray.is_processing)
    window.skill_picker.select_name('missing-explicit-skill')
    window.input.setPlainText('Keep my selected skill')
    window.submit()
    wait_for(lambda: window.thread is None)
    assert window.skill_picker.selected_name == 'missing-explicit-skill'
    assert not window.skill_picker.chip.isHidden()
    assert window.input.toPlainText() == 'Keep my selected skill'
    assert window.attachment_tray.ready and window.attachment_tray.count == 1


def test_draft_remove_failure_and_late_cancel_cleanup_only_unsent_snapshots(windows, tmp_path, monkeypatch):
    window = windows()
    window.attachment_tray.add_paths([text_file(tmp_path)])
    wait_for(lambda: not window.attachment_tray.is_processing)
    ref = window.attachment_tray.references[0]
    folder = window.service.store.attachment_store.root / ref.id
    window.attachment_tray.clear()
    assert not folder.exists()
    entered, release = Event(), Event()
    def delayed(self, reference, *, cancellation=None):
        entered.set()
        assert release.wait(5)
        cancellation.raise_if_cancelled()
    monkeypatch.setattr(AttachmentProcessor, 'prepare', delayed)
    window.attachment_tray.add_paths([text_file(tmp_path, 'cancelled.txt')])
    wait_for(entered.is_set)
    window.attachment_tray.clear()
    release.set()
    wait_for(lambda: not window.attachment_tray.is_processing)
    assert not list(window.service.store.attachment_store.root.glob('att-*'))


def test_failed_preparation_removes_copy_and_preserves_selected_file(windows, tmp_path):
    window = windows()
    source = tmp_path / 'unsupported.exe'; source.write_bytes(b'Unsupported synthetic source')
    window.attachment_tray.add_paths([source])
    wait_for(lambda: not window.attachment_tray.is_processing)
    assert window.attachment_tray.count == 1 and not window.attachment_tray.ready
    assert not list(window.service.store.attachment_store.root.glob('att-*'))
    assert source.read_bytes() == b'Unsupported synthetic source'


def test_cloud_additions_while_processing_preserve_order(windows, tmp_path, monkeypatch):
    from app.conversation import cloud_attachments
    window = windows("cloud")
    entered, release = Event(), Event()
    original = cloud_attachments.prepare_cloud_attachment
    def delayed(store, ref, *, cancellation=None):
        if ref.name == "first.txt":
            entered.set()
            assert release.wait(5)
        return original(store, ref, cancellation=cancellation)
    monkeypatch.setattr(cloud_attachments, "prepare_cloud_attachment", delayed)
    first, second = text_file(tmp_path, "first.txt"), text_file(tmp_path, "second.txt")
    window.attachment_tray.add_paths([first])
    wait_for(entered.is_set)
    window.attachment_tray.add_paths([second])
    assert not window.attachment_tray.ready and window.attachment_tray.count == 2
    release.set()
    wait_for(lambda: not window.attachment_tray.is_processing)
    assert [ref.name for ref in window.attachment_tray.references] == ["first.txt", "second.txt"]
