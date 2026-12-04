"""Single-line speech captions with a pause before each fade."""
import re

from PySide6.QtCore import QAbstractAnimation, QEasingCurve, Qt, QTimer, Signal
from PySide6.QtWidgets import QGraphicsOpacityEffect, QLabel, QSizePolicy

from app.ui.localization import ui_extra
from app.ui.motion_runtime import MotionPropertyAnimation


class LiveCaption(QLabel):
    visibility_changed = Signal()

    def __init__(self, parent):
        super().__init__(parent)
        self.setObjectName("liveCaption")
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter)
        self.setIndent(0)
        size_policy = QSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        size_policy.setRetainSizeWhenHidden(True)
        self.setSizePolicy(size_policy)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._line = self._pending = ""
        self._listen_when_idle = False
        self.setProperty("listening", False)
        self._hold = QTimer(self, singleShot=True)
        self._opacity = QGraphicsOpacityEffect(self, opacity=1.0)
        self.setGraphicsEffect(self._opacity)
        self._fade = MotionPropertyAnimation(self._opacity, b"opacity", self)
        self._fade.setStartValue(1.0)
        self._fade.setEndValue(0.0)
        self._fade.setDuration(300)
        self._fade.setEasingCurve(QEasingCurve.Type.InOutCubic)
        self._fade.finished.connect(self._next_line)
        self._hold.timeout.connect(self._fade.start)
        self.hide()

    def set_listening(self, listening):
        if listening == self._listen_when_idle:
            return
        self._listen_when_idle = listening
        if listening and self.isHidden():
            self._show_idle()
        elif not listening and self.property("listening") and self._fade.state() != QAbstractAnimation.State.Running:
            self._fade.start()

    def append_fragment(self, fragment):
        waiting = bool(self._pending.strip())
        self._pending = (self._pending + re.sub(r"\s+", " ", fragment))[-700:]
        if waiting or not self._pending.strip() or self._fade.state() == QAbstractAnimation.State.Running:
            return
        if self.property("listening"):
            self._fade.start()
        else:
            self._fill_line()

    def reset(self):
        self._hold.stop()
        self._fade.stop()
        self._line = self._pending = ""
        self._listen_when_idle = False
        self._show_idle()

    def _show_idle(self):
        self._pending = ""
        self._set_listening_style(self._listen_when_idle)
        self.setText(ui_extra("Listening") if self._listen_when_idle else "")
        self._opacity.setOpacity(1.0)
        self._set_content_visible(self._listen_when_idle)

    def _set_listening_style(self, listening):
        if self.property("listening") != listening:
            self.setProperty("listening", listening)
            self.style().unpolish(self)
            self.style().polish(self)

    def _set_content_visible(self, visible):
        if visible == self.isHidden():
            self.setVisible(visible)
            self.visibility_changed.emit()

    def _fill_line(self):
        from app.voice.orchestrator import redact

        text = redact(self._line + self._pending).lstrip()
        if not text:
            return
        self._set_listening_style(False)
        metrics, width = self.fontMetrics(), self.contentsRect().width()
        end = len(text)
        if metrics.horizontalAdvance(text.rstrip()) > width:
            end = 0
            for word in re.finditer(r"\S+", text):
                if metrics.horizontalAdvance(text[:word.end()]) > width:
                    break
                end = word.end()
            if not end:
                fitting = metrics.elidedText(text, Qt.TextElideMode.ElideRight, width).removesuffix("…")
                end = max(1, len(fitting))
        self._line, self._pending = text[:end], text[end:]
        self._render_line()
        self._opacity.setOpacity(1.0)
        self._set_content_visible(True)
        self._hold.start(750 if self._pending.strip() else 1250)

    def _next_line(self):
        self._line = ""
        if self._pending.strip():
            self._fill_line()
        else:
            self._show_idle()

    def _render_line(self):
        self.setText(self.fontMetrics().elidedText(self._line.rstrip(), Qt.TextElideMode.ElideRight,
                                                 self.contentsRect().width()))

    def resizeEvent(self, event):  # noqa: N802
        super().resizeEvent(event)
        if not self.property("listening"):
            self._render_line()
