from __future__ import annotations
from app.ui.localization import ui_extra, ui_text, QLabel, QWidget
from app.runtime.semantic_progress import ProgressPhase


import math

from PySide6.QtCore import (QAbstractAnimation, QElapsedTimer, QEasingCurve, QEvent, QRectF,
                           QSignalBlocker, QTimer, Qt, Signal, Slot)
from PySide6.QtGui import QColor, QPainter
from app.ui.theme_runtime import theme_color
from app.ui.motion_runtime import MotionVariantAnimation, motion_policy, watch_motion



def progress_sentence(phase):
    return {
        ProgressPhase.PREPARE: ui_extra("I'm preparing the task and its inputs."),
        ProgressPhase.WORK: ui_extra("I'm working through the requested task."),
        ProgressPhase.REVIEW: ui_extra("I'm checking the result before finishing."),
        ProgressPhase.FINALIZE: ui_extra("I'm saving the response and task history."),
    }[phase]


class ThinkingDots(QWidget):
    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("thinkingDots")
        self.setFixedSize(37, 22)
        self.setAccessibleName(ui_text('O.R.S.I is thinking'))
        self._elapsed = QElapsedTimer()
        self._seconds = 0.0
        self._active = False
        self._motion_speed = motion_policy(self).speed
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self.update)
        self.hide()
        self._motion_watch = watch_motion(self, self._motion_changed)

    @property
    def is_running(self) -> bool:
        return self._timer.isActive()

    def start(self) -> None:
        self._active = True
        self._seconds = 0.0
        self._elapsed.invalidate()
        self.show()
        self._motion_changed()
        self.update()

    def stop(self) -> None:
        self._active = False
        self._timer.stop()
        self._elapsed.invalidate()
        self.hide()

    def _motion_changed(self):
        if self._elapsed.isValid():
            self._seconds += self._elapsed.nsecsElapsed() / 1_000_000_000 * self._motion_speed
            self._elapsed.invalidate()
        policy = motion_policy(self)
        self._motion_speed = policy.speed
        if self._active and not policy.reduced_motion:
            self._elapsed.start()
            self._timer.start()
        else:
            self._timer.stop()
        self.update()

    def _pulse(self, index: int, seconds: float) -> float:
        return (1 - math.cos(math.tau * (seconds / 1.4 - index * .16))) / 2

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API name
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        seconds = self._seconds + (self._elapsed.nsecsElapsed() / 1_000_000_000 * self._motion_speed
                                   if self._elapsed.isValid() else 0)
        for index, x in enumerate((0.0, 12.0, 24.0)):
            pulse = self._pulse(index, seconds)
            height = 5.0 + pulse * 9.0
            color = theme_color(self, "#c7cad2", "text_muted")
            color.setAlphaF(.35 + pulse * .65)
            painter.setBrush(color)
            painter.drawRoundedRect(QRectF(x, (self.height() - height) / 2, 5, height), 2.5, 2.5)


class ConversationStatus(QLabel):
    def __init__(self, text: str = "", parent: QWidget | None = None):
        super().__init__(text, parent)
        self.setObjectName("conversationStatus")

    @Slot(str)
    def set_activity(self, text: str) -> None:
        self.setText(text)


class StatusDisclosure(QWidget):
    """Reveal a full-size dashboard by changing only its visible height."""

    height_changed = Signal()

    def __init__(self, parent):
        super().__init__(parent)
        self._panel = None
        self._panel_width = 0
        self._panel_height = 0
        self._expanded = False
        self.animation = MotionVariantAnimation(self)
        self.animation.setEasingCurve(QEasingCurve.Type.InOutCubic)
        self.animation.valueChanged.connect(self._reveal)
        self.animation.finished.connect(self._settle)
        self.setFixedHeight(0)
        self.hide()

    def set_panel(self, panel):
        if self._panel is not None:
            self._panel.hide()
            self._panel.deleteLater()
        self._panel = panel
        panel.setParent(self)
        panel.setVisible(not self.isHidden())

    def set_available_width(self, width):
        self._panel_width = width
        self._panel.set_available_width(width)
        self._sync_panel_geometry()

    def set_expanded(self, expanded):
        self._expanded = expanded
        if expanded:
            self._panel.show()
            self._measure_panel()
            self.show()
        self._animate_to_target()

    def _animate_to_target(self, *, paused=False):
        self.animation.stop()
        start = self.height()
        target = self._panel_height if self._expanded else 0
        if start == target or motion_policy(self).reduced_motion:
            self._settle()
            return
        with QSignalBlocker(self.animation):
            self.animation.setDuration(max(1, round(240 * abs(target - start) / max(1, self._panel_height))))
            self.animation.setStartValue(float(start))
            self.animation.setEndValue(float(target))
        self.animation.start()
        if paused:
            self.animation.pause()

    def _measure_panel(self):
        width = self._panel_width
        height = self._panel.heightForWidth(width)
        if height < 0:
            height = self._panel.sizeHint().height()
        self._panel_height = max(height, self._panel.minimumSizeHint().height())
        self._panel.resize(width, self._panel_height)

    def _sync_panel_geometry(self):
        previous_height = self._panel_height
        self._measure_panel()
        if self._expanded and self._panel_height != previous_height:
            state = self.animation.state()
            if state == QAbstractAnimation.State.Stopped:
                self._reveal(self._panel_height)
            else:
                self._animate_to_target(paused=state == QAbstractAnimation.State.Paused)

    def _reveal(self, height):
        height = round(height)
        if self.height() != height:
            self.setFixedHeight(height)
            self.height_changed.emit()

    def _settle(self):
        self._reveal(self._panel_height if self._expanded else 0)
        if not self._expanded:
            self._panel.hide()
            self.hide()

    def event(self, event):  # noqa: N802 - Qt API name
        if event.type() == QEvent.Type.LayoutRequest and self._panel_width:
            self._sync_panel_geometry()
        return super().event(event)
