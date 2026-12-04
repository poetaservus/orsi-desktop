"""Message times use saved timestamps, remain hover-only and never enter copied text."""
from datetime import datetime, timezone

import pytest
from PySide6.QtCore import QEvent, QPoint
from PySide6.QtWidgets import QApplication

from app.conversation.orchestrator import ConversationService
from app.conversation.store import ConversationStore
from app.ui.chat import ChatView
from app.ui.main_window import MainWindow
from tests.test_attachment_composer import wait_for
from tests.test_conversation import RecordingInference
from tests.test_progress_narrative import app


@pytest.mark.parametrize("sender", ["User", "Agent"])
def test_hover_time_keeps_layout_copy_and_skill_or_duration_intact(app, sender):
    chat = ChatView()
    chat.resize(760, 650)
    chat.show()
    timestamp = "2026-10-30T21:14:35+00:00"
    sent = datetime.fromisoformat(timestamp).astimezone()
    band = chat.add_message(sender, "Hi", sent_at=timestamp,
                            skill_name="style", duration_seconds=1.2)
    try:
        app.processEvents()
        assert band.sent_time.isHidden()
        assert band.sent_time.text() == sent.strftime("%H:%M")
        assert band.sent_time.toolTip() == sent.strftime("%d %b %Y · %H:%M:%S %Z")
        geometry, height = band.message.geometry(), band.height()
        QApplication.sendEvent(band, QEvent(QEvent.Type.Enter))
        app.processEvents()
        assert band.sent_time.isVisible()
        assert band.message.geometry() == geometry and band.height() == height
        assert band.sent_time.width() >= band.sent_time.sizeHint().width()
        assert band.sent_time.geometry().right() < band.width()
        assert not band.sent_time.geometry().intersects(band.copy_button.geometry())
        band.copy_message()
        assert QApplication.clipboard().text() == "Hi"
        if sender == "User":
            assert band.skill_label.text() == "/style" and band.skill_label.isVisible()
            assert not band.skill_label.geometry().intersects(band.sent_time.geometry())
            assert band.sent_time.mapTo(band, QPoint()).y() < band.message.mapTo(band, QPoint()).y()
        else:
            assert band.timing_label.text().startswith("Worked for ")
            assert band.sent_time.mapTo(band, QPoint()).y() > band.message.geometry().bottom()
        QApplication.sendEvent(band, QEvent(QEvent.Type.Leave))
        app.processEvents()
        assert band.sent_time.isHidden()  # Copy feedback must not keep the time visible.
    finally:
        chat.close()


def test_live_send_and_reopened_history_use_the_same_saved_times(app, tmp_path, monkeypatch):
    class OptimisticClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2001, 1, 1, tzinfo=timezone.utc)
    monkeypatch.setattr("app.ui.chat.datetime", OptimisticClock)
    service = ConversationService(RecordingInference(), ConversationStore(tmp_path / "chat.json"))
    window = MainWindow(service, "times")
    monkeypatch.setattr(window.notifications, "notify", lambda *_: None)
    window.show()
    try:
        window.input.setPlainText("Hello")
        window.submit()
        assert "2001" in window.chat._message_bands[0].sent_time.toolTip()
        wait_for(lambda: window.thread is None)
        saved = service.store.visible_messages()
        labels = []
        for message, band in zip(saved, window.chat._message_bands, strict=True):
            sent = datetime.fromisoformat(message.timestamp).astimezone()
            assert band.sent_time.text() == sent.strftime("%H:%M")
            assert band.sent_time.toolTip() == sent.strftime("%d %b %Y · %H:%M:%S %Z")
            labels.append((band.sent_time.text(), band.sent_time.toolTip()))
        path = service.store.path
        window.close()
        service = ConversationService(RecordingInference(), ConversationStore(path))
        before = service.store.path.read_bytes()
        window = MainWindow(service, "reopened")
        assert [(band.sent_time.text(), band.sent_time.toolTip()) for band in window.chat._message_bands] == labels
        assert all(band.sent_time.isHidden() for band in window.chat._message_bands)
        assert service.store.path.read_bytes() == before
    finally:
        window.close()
        service.shutdown()


def test_invalid_legacy_time_does_not_invent_a_send_time_or_hide_message(app):
    chat = ChatView()
    try:
        for sender, timestamp in (("User", "not a date"), ("Agent", "")):
            band = chat.add_message(sender, "Still readable", sent_at=timestamp)
            QApplication.sendEvent(band, QEvent(QEvent.Type.Enter))
            assert band.sent_time.isHidden() and not band.sent_time.text()
            assert band.message._content == "Still readable"
    finally:
        chat.close()
