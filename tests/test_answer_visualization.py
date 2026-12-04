"""Focused selected-answer conversion and native action checks; no live provider."""
from copy import deepcopy
import json
from threading import Event
from time import monotonic

import pytest
from PySide6.QtCore import QEvent, QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from app.conversation.interactive import GUIDANCE, MAX_BYTES
from app.conversation.orchestrator import ConversationService
from app.conversation.store import ConversationStore
from app.inference.completion import CompletionMetadata, CompletionText
from app.state.storage import JsonStore
from app.ui.chat import ChatView
from app.ui.main_window import MainWindow
from tests.test_interactive_responses import Replies, app, document, wire


def key(message):
    return message.timestamp, message.turn_id


def settled(window, app):
    deadline = monotonic() + 15
    while window.thread is not None and monotonic() < deadline:
        app.processEvents()
        QTest.qWait(10)
    assert window.thread is None


def test_only_selected_answer_is_converted_and_saved_without_new_turn(tmp_path):
    store = ConversationStore(tmp_path / "chat.json")
    store.append("user", "PRIVATE QUESTION")
    store.append("assistant", "One answer with 12 items.")
    store.append("assistant", "One answer with 12 items.")
    store.append("assistant", "PRIVATE OTHER ANSWER")
    original = store.messages()
    turns = store.turns()
    selected = store.visible_messages()[1]
    model = Replies([wire()])
    service = ConversationService(model, store)
    try:
        assert not service.interactive_settings.irui_enabled
        assert service.visualize_answer(key(selected)) == document()
        assert service.visualize_answer(key(selected)) == document()
        assert len(model.requests) == 1
        assert GUIDANCE in model.requests[0][0]["content"]
        assert json.loads(model.requests[0][1]["content"]) == {"assistant_answer": selected.content}
        assert "PRIVATE" not in json.dumps(model.requests)
        assert store.messages() == original and store.turns() == turns
        saved = store.visible_messages()
        assert saved[1].interactive_response == document()
        assert all(item.interactive_response is None for i, item in enumerate(saved) if i != 1)
        assert not service.interactive_settings.irui_enabled
        restored = ConversationStore(tmp_path / "chat.json")
        assert restored.visible_messages()[1].interactive_response == document()
    finally:
        service.shutdown()


@pytest.mark.parametrize("response", ["No panel", wire().replace('"irui/0.1"', '"irui/99"'),
    CompletionText(wire(), CompletionMetadata(finish_reason="length"))], ids=["plain", "invalid", "incomplete"])
def test_rejected_generation_preserves_answer_and_allows_retry(tmp_path, response):
    service = ConversationService(Replies([response, wire()]), ConversationStore(tmp_path / "chat.json"))
    service.store.append("assistant", "Original answer")
    message = service.store.visible_messages()[0]
    original = (tmp_path / "chat.json").read_bytes()
    try:
        with pytest.raises(ValueError):
            service.visualize_answer(key(message))
        before = json.loads(original)
        after = json.loads((tmp_path / "chat.json").read_bytes())
        assert len(after.pop("auxiliary_completions")) == 1
        before.pop("auxiliary_completions")
        before.pop("updated_at")
        after.pop("updated_at")
        assert after == before  # Only accounting metadata changed; the answer is intact.
        assert service.visualize_answer(key(message)) == document()
        assert len(service.inference.requests) == 2
    finally:
        service.shutdown()


def test_rejects_non_answer_stale_target_and_context_overflow_without_request(tmp_path):
    model = Replies([])
    service = ConversationService(model, ConversationStore(tmp_path / "chat.json"))
    service.store.append("user", "A question")
    service.store.append("assistant", CompletionText("Partial", CompletionMetadata(finish_reason="length")))
    service.store.append("assistant", "An answer")
    messages = service.store.visible_messages()
    try:
        for target in (key(messages[0]), key(messages[1]), ("missing", None)):
            with pytest.raises(ValueError):
                service.visualize_answer(target)
        model.context_length = 32
        with pytest.raises(ValueError, match="limit"):
            service.visualize_answer(key(messages[2]))
        model.context_length = 131072
        service.store.append("assistant", "x" * (MAX_BYTES + 1))
        with pytest.raises(ValueError, match="too long"):
            service.visualize_answer(key(service.store.visible_messages()[-1]))
        assert not model.requests
        service.new_session()
        with pytest.raises(ValueError):
            service.visualize_answer(key(messages[2]))
    finally:
        service.shutdown()


def test_stale_source_cannot_replace_another_answers_presentation(tmp_path):
    store = ConversationStore(tmp_path / "chat.json")
    store.append("assistant", "Original")
    message = store.visible_messages()[0]
    changed = message.model_copy(update={"content": "Changed"})
    with pytest.raises(ValueError):
        store.set_answer_visualization(changed, document())
    assert store.visible_messages()[0].interactive_response is None


def test_eye_is_only_offered_for_complete_assistant_answers(app):
    chat = ChatView()
    try:
        bands = [chat.add_message("User", "Question"), chat.add_message("Agent", "Error", True),
                 chat.add_message("Agent", CompletionText("Partial", CompletionMetadata(finish_reason="length"))),
                 chat.add_message("Agent", "Complete", message_key=("saved", None))]
        chat.set_visualization_available(True)
        for index, band in enumerate(bands):
            QApplication.sendEvent(band, QEvent(QEvent.Type.Enter))
            assert band.visualize_button.isHidden() == (index != 3)
        assert bands[-1].visualize_button.isEnabled()
        chat.set_visualization_available(False)
        assert not bands[-1].visualize_button.isEnabled()
    finally:
        chat.close()


def test_eye_converts_new_answer_in_place_and_reuses_saved_panel(app, tmp_path):
    model = Replies(["Original answer with 12 items.", wire()])
    service = ConversationService(model, ConversationStore(tmp_path / "chat.json"))
    window = MainWindow(service, "TEST", preferences_store=JsonStore(tmp_path / "prefs.json"))
    window.resize(1100, 900)
    window.show()
    try:
        window.input.setPlainText("Explain the items")
        window.submit()
        settled(window, app)
        band = window.chat._message_bands[-1]
        assert band.message_key == key(service.store.visible_messages()[-1])
        window.input.setPlainText("Keep this draft")
        QTest.mouseMove(band, QPoint(10, 10))
        app.processEvents()
        assert band.visualize_button.isVisible() and band.copy_button.isVisible()
        assert band.visualize_button.x() > band.copy_button.x()
        assert band.visualize_button.accessibleName() == "Visualize this answer"
        QTest.mouseClick(band.visualize_button, Qt.MouseButton.LeftButton)
        settled(window, app)
        assert window.input.toPlainText() == "Keep this draft"
        assert len(window.chat._message_bands) == 2 and len(model.requests) == 2
        assert band.message.interactive_response.document == document()
        assert not band.message.interactive_response.isHidden()
        band.copy_message()
        assert QApplication.clipboard().text() == "Original answer with 12 items."
        window._visualize_answer(band)
        assert band.message.interactive_response.isHidden()
        window._visualize_answer(band)
        assert not band.message.interactive_response.isHidden() and len(model.requests) == 2
        window.chat.verticalScrollBar().setValue(window.chat.verticalScrollBar().maximum())
        app.processEvents()
        window.grab().save(str(tmp_path / "answer-eye-original.png"))
        window.theme_controller.select("cyber2077", persist=False)
        window.resize(780, 850)
        app.processEvents()
        window.grab().save(str(tmp_path / "answer-eye-2077.png"))
    finally:
        window.close(); service.shutdown(); app.processEvents()
    service = ConversationService(Replies([]), ConversationStore(tmp_path / "chat.json"))
    restored = MainWindow(service, "TEST", preferences_store=JsonStore(tmp_path / "prefs.json"))
    try:
        band = restored.chat._message_bands[-1]
        assert band.message.interactive_response is None
        restored._visualize_answer(band)
        assert band.message.interactive_response.document == document()
        assert not service.inference.requests
    finally:
        restored.close(); service.shutdown(); app.processEvents()


def test_failed_eye_shows_local_notice_and_retry_keeps_other_answers_untouched(app, tmp_path):
    service = ConversationService(Replies(["No panel", wire()]), ConversationStore(tmp_path / "chat.json"))
    service.store.append("assistant", "First answer")
    service.store.append("assistant", "Other answer")
    window = MainWindow(service, "TEST", preferences_store=JsonStore(tmp_path / "prefs.json"))
    try:
        band, other = window.chat._message_bands
        window._visualize_answer(band)
        settled(window, app)
        assert not band.visualization_status.isHidden()
        assert band.message.interactive_response is None and band.visualize_button.isEnabled()
        assert other.visualization_status.isHidden()
        window._visualize_answer(band)
        settled(window, app)
        assert band.visualization_status.isHidden() and band.message.interactive_response is not None
        assert other.message.interactive_response is None
        assert [item.content for item in service.store.visible_messages()] == ["First answer", "Other answer"]
    finally:
        window.close(); service.shutdown(); app.processEvents()


def test_running_conversion_excludes_other_requests_and_stop_discards_output(app, tmp_path):
    class Blocking(Replies):
        def __init__(self):
            super().__init__([])
            self.entered, self.release = Event(), Event()
            self.token = None

        def set_request_cancellation(self, token=None):
            self.token = token

        def respond(self, messages):
            self.requests.append(deepcopy(messages))
            self.entered.set()
            assert self.release.wait(5)
            return wire()

        def cancel_current_request(self):
            self.release.set()

    model = Blocking()
    service = ConversationService(model, ConversationStore(tmp_path / "chat.json"))
    service.store.append("assistant", "Original answer")
    original = service.store.visible_messages()
    window = MainWindow(service, "TEST", preferences_store=JsonStore(tmp_path / "prefs.json"))
    try:
        band = window.chat._message_bands[0]
        window._visualize_answer(band)
        assert model.entered.wait(2)
        assert not band.visualize_button.isEnabled() and not window.input.isEnabled()
        assert model.token is not None
        for operation in (lambda: service.run("Another request"), lambda: service.new_session(),
                          lambda: service.visualize_answer(band.message_key)):
            with pytest.raises(RuntimeError):
                operation()
        window.cancel_current_task()
        settled(window, app)
        assert service.store.visible_messages() == original and model.token is None
        assert band.message.interactive_response is None and "stopped" in band.visualization_status.text()
        assert band.visualize_button.isEnabled() and window.input.isEnabled()
    finally:
        model.release.set()
        settled(window, app)
        window.close(); service.shutdown(); app.processEvents()
