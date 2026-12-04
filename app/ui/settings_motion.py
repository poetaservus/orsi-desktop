"""Page transitions, navigation highlights and vector button feedback for Settings."""
from app.ui.localization import QFrame, QPushButton, QWidget

from math import sin, pi

from PySide6.QtCore import QEasingCurve, QEvent, QLineF, QObject, QRectF, Qt, Signal
from app.ui.motion_runtime import (MotionPropertyAnimation as QPropertyAnimation,
                                   MotionVariantAnimation as QVariantAnimation)
from PySide6.QtGui import QIcon, QPainter, QPen, QPixmap
from app.ui.theme_runtime import apply_theme_style, controller_for, theme_color, theme_icon
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (QStyle, QStyleOptionButton, QStylePainter)


class _PageCover(QWidget):
    def __init__(self, parent):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.picture = QPixmap()
        self.opacity = 1.0

    def paintEvent(self, event):  # noqa: N802
        painter = QPainter(self)
        painter.setOpacity(self.opacity)
        painter.drawPixmap(self.rect(), self.picture)


class SettingsPageTransition(QObject):
    """Switch Settings pages immediately while retaining profile cleanup hooks."""
    def __init__(self, stack):
        super().__init__(stack)
        self.stack = stack
        self.cover = _PageCover(stack)
        self.cover.hide()
        self.animation = QVariantAnimation(self)
        self.animation.setDuration(50)
        self.animation.setStartValue(1.0)
        self.animation.setEndValue(0.0)
        self.animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.animation.valueChanged.connect(self._frame)
        self.animation.finished.connect(self.cancel)
        stack.currentChanged.connect(self._change)
        stack.installEventFilter(self)

    def _change(self, index):
        # Module and profile-tab changes never capture or fade the previous page.
        self.cancel()

    def _frame(self, opacity):
        self.cover.opacity = opacity
        self.cover.update()

    def cancel(self):
        self.animation.stop()
        self.cover.hide()
        self.cover.picture = QPixmap()

    def eventFilter(self, watched, event):  # noqa: N802
        if event.type() in (QEvent.Type.Hide, QEvent.Type.Resize):
            self.cancel()
        return super().eventFilter(watched, event)


class SettingsNavigationHighlight(QObject):
    """Keep the selected module highlighted without animating its position."""
    def __init__(self, container, buttons, stack):
        super().__init__(container)
        self.container, self.buttons, self.stack = container, buttons, stack
        self.highlight = QFrame(container)
        self.highlight.setObjectName("settingsNavigationHighlight")
        self.highlight.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        apply_theme_style(self.highlight, """
QFrame#settingsNavigationHighlight {
    background: rgba(185, 197, 213, 17); border: none; border-radius: 5px;
}
""")
        self.highlight.hide()
        self.animation = QPropertyAnimation(self.highlight, b"geometry", self)
        self.animation.setDuration(220)
        self.animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        container.installEventFilter(self)
        for button in buttons:
            self.watch(button)
        stack.currentChanged.connect(self._change)

    def watch(self, button):
        button.installEventFilter(self)

    def sync(self):
        self.animation.stop()
        index = self.stack.currentIndex()
        if not self.container.isVisible() or not 0 <= index < len(self.buttons):
            self.highlight.hide()
            return
        self.highlight.setGeometry(self.buttons[index].geometry())
        self.highlight.show()
        self.highlight.lower()

    def _change(self, index):
        self.sync()

    def eventFilter(self, watched, event):  # noqa: N802
        if event.type() in (QEvent.Type.Show, QEvent.Type.Resize, QEvent.Type.Move):
            self.sync()
        elif watched is self.container and event.type() == QEvent.Type.Hide:
            self.animation.stop()
        return super().eventFilter(watched, event)


class SettingsIconButton(QPushButton):
    pulse_finished = Signal()

    def __init__(self, parent=None, *, svg=None, duration=320):
        super().__init__(parent)
        self.renderer = QSvgRenderer(str(svg), self) if svg is not None else None
        self.scale = 1.0
        self.angle = 0.0
        self._start_angle = 0.0
        self._turn = 0.0
        self.animation = QVariantAnimation(self)
        self.animation.setDuration(duration)
        self.animation.setStartValue(0.0)
        self.animation.setEndValue(1.0)
        self.animation.setEasingCurve(QEasingCurve.Type.InOutCubic)
        self.animation.valueChanged.connect(self._frame)
        self.animation.finished.connect(self.pulse_finished)

    def pulse(self, turn=0.0):
        self.animation.stop()
        self._start_angle = self.angle
        self._turn = turn
        self.animation.start()

    def _frame(self, progress):
        self.scale = 1.0 - 0.18 * sin(pi * progress)
        self.angle = self._start_angle + self._turn * progress
        self.update()

    def reset(self):
        self.animation.stop()
        self.scale = 1.0
        self.angle %= 360.0
        self.update()

    def hideEvent(self, event):  # noqa: N802
        self.reset()
        super().hideEvent(event)

    def paintEvent(self, event):  # noqa: N802
        option = QStyleOptionButton()
        self.initStyleOption(option)
        option.icon = QIcon()
        option.text = ""
        painter = QStylePainter(self)
        painter.drawControl(QStyle.ControlElement.CE_PushButton, option)
        painter.setRenderHint(QStylePainter.RenderHint.Antialiasing)
        painter.translate(self.width() / 2, self.height() / 2)
        size = self.scale * (0.94 if self.isDown() else 1.0)
        painter.scale(size, size)
        painter.rotate(self.angle)
        controller = controller_for(self)
        action = getattr(self, "_theme_icon_action", None)
        if action and controller and controller.current.identity != "original":
            side = self.iconSize().width()
            pixmap = theme_icon(self, action).pixmap(self.iconSize())
            painter.drawPixmap(QRectF(-side / 2, -side / 2, side, side), pixmap, QRectF(pixmap.rect()))
        elif self.renderer is not None:
            side = self.iconSize().width()
            self.renderer.render(painter, QRectF(-side / 2, -side / 2, side, side))
        else:
            painter.setPen(QPen(theme_color(self, "#eeeeef" if self.underMouse() else "#cbd0da", "icon"),
                                1.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawLine(QLineF(-5, -5, 5, 5))
            painter.drawLine(QLineF(5, -5, -5, 5))
