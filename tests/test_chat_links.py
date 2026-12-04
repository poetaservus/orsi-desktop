"""Activate rendered citations through the actual chat widget without opening a browser."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QPoint, Qt, QTimer, QUrl
from PySide6.QtGui import QContextMenuEvent, QDesktopServices, QPalette, QTextCursor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMenu, QStyle

from app.ui.chat import ChatView
from app.ui.composer import MessageInput
from app.ui.markdown import MarkdownLabel


@pytest.fixture
def reply(monkeypatch):
    app = QApplication.instance() or QApplication([])
    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url.toString()) or True)
    view = ChatView()
    view.resize(1100, 600)
    message = view.add_message("Agent", "Public coverage: [Telex’s coverage](https://telex.hu/example?day=23&lang=en).\n\n"
        "Also read [24.hu’s report](https://24.hu/example#report).").message
    view.show()
    app.processEvents()
    label = message.label
    assert isinstance(label, MarkdownLabel)
    yield app, view, label, opened
    view.close()
    view.deleteLater()
    app.processEvents()


def text_position(label, text, offset=1):
    cursor = label.document.find(text)
    assert not cursor.isNull()
    cursor.setPosition(cursor.selectionStart() + offset)
    bounds = label.cursorRect(cursor)
    return QPoint(bounds.x() + 1, bounds.center().y())


def test_clicking_each_rendered_citation_opens_its_exact_url_and_keeps_reply(reply):
    app, view, label, opened = reply
    source, plain = label.text(), label.plain_text()
    for caption, url in (("Telex’s coverage", "https://telex.hu/example?day=23&lang=en"),
                         ("24.hu’s report", "https://24.hu/example#report")):
        point = text_position(label, caption)
        assert label.anchorAt(point) == url
        QTest.mouseClick(label.viewport(), Qt.MouseButton.LeftButton, pos=point)
        app.processEvents()
    assert opened == ["https://telex.hu/example?day=23&lang=en", "https://24.hu/example#report"]
    assert label.text() == source and label.plain_text() == plain


def test_keyboard_can_activate_a_citation(reply):
    app, view, label, opened = reply
    label.setFocus()
    label.moveCursor(QTextCursor.MoveOperation.Start)
    QTest.keyClick(label, Qt.Key.Key_Tab)
    QTest.keyClick(label, Qt.Key.Key_Return)
    app.processEvents()
    assert opened == ["https://telex.hu/example?day=23&lang=en"]


def test_dragging_across_a_link_selects_text_without_opening_it(reply):
    app, view, label, opened = reply
    start = text_position(label, "Public coverage", 0)
    end = text_position(label, "Telex’s coverage", len("Telex’s coverage"))
    QTest.mousePress(label.viewport(), Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(label.viewport(), end, delay=20)
    QTest.mouseRelease(label.viewport(), Qt.MouseButton.LeftButton, pos=end)
    app.processEvents()
    assert "Telex’s coverage" in label.selectedText()
    QTest.keyClick(label, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier)
    assert app.clipboard().text() == label.selectedText()
    assert not opened


def test_chat_text_context_menu_uses_the_composer_panel_style(reply):
    app, view, label, opened = reply
    composer = MessageInput(view)
    reference = composer.createStandardContextMenu()
    reference.ensurePolished()
    window_role = QPalette.ColorRole.Window
    panel_width = QStyle.PixelMetric.PM_MenuPanelWidth
    expected = (reference.palette().color(window_role), reference.style().pixelMetric(panel_width, None, reference))
    reference.deleteLater()
    observed = []
    actions = set()

    def inspect_popup():
        menu = app.activePopupWidget()
        if isinstance(menu, QMenu):
            observed.append((menu.palette().color(window_role), menu.style().pixelMetric(panel_width, None, menu)))
            actions.update(action.objectName() for action in menu.actions() if action.isEnabled())
            menu.close()

    point = text_position(label, "Telex’s coverage")
    label.setSelection(0, 6)
    QTimer.singleShot(0, inspect_popup)
    event = QContextMenuEvent(QContextMenuEvent.Reason.Mouse, point, label.viewport().mapToGlobal(point))
    QApplication.sendEvent(label.viewport(), event)
    app.processEvents()
    assert observed == [expected]
    assert {"edit-copy", "link-copy", "select-all"} <= actions
    assert "edit-paste" not in actions and not opened


@pytest.mark.parametrize("target", ["file:///C:/private.txt", "javascript:alert(1)", "custom-app://launch",
    "https://user:password@example.org/", "https:///missing-host"])
def test_link_activation_does_not_launch_files_or_application_protocols(reply, target):
    app, view, label, opened = reply
    plain = label.plain_text()
    label.anchorClicked.emit(QUrl(target))
    assert not opened and label.plain_text() == plain


def test_ordinary_rendering_never_opens_links_or_loads_linked_images(reply):
    app, view, label, opened = reply
    other = MarkdownLabel("[Source](https://example.org/) ![remote](https://example.org/image.png)")
    try:
        assert not opened
        assert "[Image]" in other.plain_text()
        assert other.document.loadResource(other.document.ResourceType.ImageResource, QUrl("https://example.org/image.png")).isNull()
    finally:
        other.close()
