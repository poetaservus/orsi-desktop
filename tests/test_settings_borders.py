"""Original inputs omit grey outlines; panel borders use the Settings line tint."""
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QColor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (QCheckBox, QDoubleSpinBox, QFrame, QLineEdit, QListWidget,
                              QMenu, QPlainTextEdit, QPushButton, QRadioButton, QStyle,
                              QStyleOptionButton, QTextEdit, QVBoxLayout, QWidget)

from app.ui.inputs import CompactNumberInput, ScrollSafeComboBox
from app.ui.notification_settings import NotificationSwitch
from app.ui.personal_profile import _STYLE as PROFILE_STYLE
from app.ui.settings_panel import _STYLE as SETTINGS_STYLE
from app.ui.theme_runtime import apply_theme_style
from tests.test_ui_themes import qt


def assert_no_cyan_border(widget, rect=None):
    image = widget.grab().toImage()
    rect = (rect or widget.rect()).intersected(widget.rect())
    for y in range(rect.top(), rect.bottom() + 1):
        for x in range(rect.left(), rect.right() + 1):
            if min(x - rect.left(), rect.right() - x, y - rect.top(), rect.bottom() - y) >= 2:
                continue
            color = image.pixelColor(x, y)
            assert not (color.blue() > 140 and color.green() - color.red() > 25
                        and color.blue() - color.red() > 25), (type(widget).__name__, x, y, color.name())


def assert_panel_border(widget):
    image = widget.grab().toImage()
    color = image.pixelColor(image.width() // 2, 0)
    # The heading's 42/255 white tint composited over the blue list surface.
    assert color == QColor(65, 77, 94), (type(widget).__name__, color.name())


def assert_no_grey_border(widget):
    image = widget.grab().toImage()
    color = image.pixelColor(widget.width() // 2, 0)
    # The antialiased edge may be translucent, but it must keep the blue
    # surface tint instead of drawing the former neutral grey outline.
    assert color.blue() - color.red() > 10, color.name()


@pytest.mark.parametrize("root_type,name,style", [
    (QFrame, "settingsPanel", SETTINGS_STYLE),
    (QWidget, "personalProfilePage", PROFILE_STYLE),
], ids=["settings", "profile"])
def test_original_shared_controls_omit_grey_outlines_in_native_states(qt, root_type, name, style):
    root = root_type()
    root.setObjectName(name)
    apply_theme_style(root, style)
    layout = QVBoxLayout(root)
    line, number, text = QLineEdit("Example"), CompactNumberInput(), QTextEdit("Example")
    decimal, plain = QDoubleSpinBox(), QPlainTextEdit("Example")
    selector = ScrollSafeComboBox()
    selector.addItems(["First", "Second"])
    items = QListWidget()
    items.addItems(["First", "Second"])
    button = QPushButton("Apply")
    checkbox, radio, switch = QCheckBox("Consent"), QRadioButton("Policy"), NotificationSwitch()
    controls = (line, number, decimal, text, plain, selector, button)
    for widget in (*controls, items, checkbox, radio, switch):
        layout.addWidget(widget)
    root.resize(380, 800)
    root.show()
    root.activateWindow()
    QTest.qWait(20)
    try:
        for widget in (*controls, items):
            assert_border = assert_panel_border if widget is items else assert_no_grey_border
            root.setFocus()
            QTest.mouseMove(root, QPoint(1, 1))
            qt.processEvents()
            assert_border(widget)
            widget.setFocus()
            QTest.mouseMove(widget, widget.rect().center())
            qt.processEvents()
            assert widget.hasFocus()
            assert_border(widget)
            widget.setEnabled(False)
            qt.processEvents()
            assert_border(widget)
            widget.setEnabled(True)
        QTest.mousePress(button, Qt.MouseButton.LeftButton)
        qt.processEvents()
        assert_no_grey_border(button)
        QTest.mouseRelease(button, Qt.MouseButton.LeftButton)
        items.setCurrentRow(0)
        items.setFocus()
        qt.processEvents()
        assert_no_cyan_border(items)
        row = items.visualItemRect(items.item(0)).translated(items.viewport().pos())
        assert_no_cyan_border(items, row)
        selector.showPopup()
        qt.processEvents()
        assert_no_cyan_border(selector.view())
        assert_no_grey_border(selector.view())
        selector.hidePopup()
        menu = QMenu(root)
        menu.addAction("Example")
        menu.popup(root.mapToGlobal(QPoint(30, 30)))
        qt.processEvents()
        assert_no_grey_border(menu)
        menu.close()
        for widget in (checkbox, radio, switch):
            option = QStyleOptionButton()
            widget.initStyleOption(option)
            element = QStyle.SubElement.SE_RadioButtonIndicator if widget is radio else QStyle.SubElement.SE_CheckBoxIndicator
            indicator = widget.rect() if widget is switch else widget.style().subElementRect(element, option, widget)
            widget.setFocus()
            QTest.mouseMove(widget, QPoint(8, widget.height() // 2))
            qt.processEvents()
            assert_no_cyan_border(widget, indicator)
            QTest.keyClick(widget, Qt.Key.Key_Space)
            assert widget.isChecked()
            QTest.qWait(150)
            if widget is switch:
                # The enabled track is intentionally blue; focus must not add
                # a separate native selection outline to that custom painting.
                widget._slide.setCurrentTime(widget._slide.duration())
                qt.processEvents()
                focused = widget.grab().toImage()
                widget.clearFocus()
                qt.processEvents()
                assert widget.grab().toImage() == focused
            else:
                assert_no_cyan_border(widget, indicator)
            widget.setEnabled(False)
            qt.processEvents()
            if widget is not switch:
                assert_no_cyan_border(widget, indicator)
    finally:
        root.close()
        qt.processEvents()
