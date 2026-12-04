"""Typed settings controls that leave mouse-wheel gestures to the page."""
from app.ui.localization import ui_text, QComboBox, QSpinBox

import ctypes
from ctypes import wintypes
import sys

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QApplication, QStyle, QStyleOptionComboBox


def _hide_native_popup_border(popup):
    if sys.platform != "win32" or QApplication.platformName() != "windows":
        return
    try:
        function = ctypes.WinDLL("dwmapi").DwmSetWindowAttribute
        function.argtypes = [wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]
        # Windows 11 draws this border outside Qt's already-borderless popup.
        # DWMWA_BORDER_COLOR / DWMWA_COLOR_NONE retains the rounded corners.
        color = wintypes.DWORD(0xFFFFFFFE)
        return function(int(popup.winId()), 34, ctypes.byref(color), ctypes.sizeof(color))
    except (AttributeError, OSError):
        pass  # Other Windows versions retain their normal popup rendering.


class ScrollSafeComboBox(QComboBox):
    def paintEvent(self, event):  # noqa: N802
        super().paintEvent(event)
        from app.ui.theme_runtime import controller_for
        controller = controller_for(self)
        if controller is None or "dialog_surface" not in controller.current.palette:
            return
        option = QStyleOptionComboBox()
        self.initStyleOption(option)
        rect = self.style().subControlRect(QStyle.ComplexControl.CC_ComboBox, option,
                                           QStyle.SubControl.SC_ComboBoxArrow, self)
        center = rect.center()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setOpacity(1.0 if self.isEnabled() else 0.45)
        painter.setPen(QPen(option.palette.color(self.foregroundRole()), 1.2,
                           Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        direction = -1 if self.objectName() == "composerSelector" else 1
        painter.drawPolyline(QPolygonF([QPointF(center.x() - 3, center.y() - direction),
                                       QPointF(center.x(), center.y() + 2 * direction),
                                       QPointF(center.x() + 3, center.y() - direction)]))

    def showPopup(self):  # noqa: N802
        _hide_native_popup_border(self.view().window())
        # Qt swaps an animated temporary window for the real popup, which can
        # flash. Suppress only this opening; preserve the app's effect setting.
        animate = QApplication.isEffectEnabled(Qt.UIEffect.UI_AnimateCombo)
        QApplication.setEffectEnabled(Qt.UIEffect.UI_AnimateCombo, False)
        try:
            super().showPopup()
        finally:
            QApplication.setEffectEnabled(Qt.UIEffect.UI_AnimateCombo, animate)

    def wheelEvent(self, event):  # noqa: N802
        event.ignore()


class CompactNumberInput(QSpinBox):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons)
        # Qt 6.12 clips styled NoButtons editors at x=0 when the hidden
        # step buttons retain right alignment. Keep them outside the text width.
        self.setStyleSheet(
            "QSpinBox::up-button, QSpinBox::down-button { subcontrol-position: top left; }"
        )
        # Settings uses a larger font than standalone profile dialogs. Leave
        # enough space for its 25px glyph metrics plus padding and borders.
        self.setFixedSize(72, 40)

    def wheelEvent(self, event):  # noqa: N802
        event.ignore()
