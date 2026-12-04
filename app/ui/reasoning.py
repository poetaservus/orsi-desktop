"""A model-aware effort slider in a compact popup above the composer."""
from app.ui.localization import ui_text, QFrame, QLabel, QPushButton, QSlider

from PySide6.QtCore import QEasingCurve, QEvent, QPoint, QPointF, QRectF, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QLinearGradient, QPainter, QPainterPath
from PySide6.QtWidgets import QVBoxLayout

from app.ui.composer import ASSETS, COMPOSER_CONTROL_SIZE, REASONING_LABELS
from app.ui.motion import OpeningFade
from app.ui.motion_runtime import MotionVariantAnimation, motion_policy
from app.ui.theme_runtime import apply_theme_style, theme_color


class EffortSlider(QSlider):
    def __init__(self, parent=None):
        super().__init__(Qt.Orientation.Horizontal, parent)
        self.setFixedHeight(30)
        self.setTracking(False)
        self.setAccessibleName(ui_text('Reasoning effort'))

    def _position_at(self, x):
        fraction = max(0., min(1., (x - 15) / max(1, self.width() - 30)))
        return self.minimum() + fraction * (self.maximum() - self.minimum())

    def _preview_position(self, position):
        self.setSliderPosition(round(position))
        self.update()

    def mousePressEvent(self, event):  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton:
            return super().mousePressEvent(event)
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        self.setSliderDown(True)
        self._preview_position(self._position_at(event.position().x()))
        event.accept()

    def mouseMoveEvent(self, event):  # noqa: N802
        if not self.isSliderDown():
            return super().mouseMoveEvent(event)
        self._preview_position(self._position_at(event.position().x()))
        event.accept()

    def mouseReleaseEvent(self, event):  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton or not self.isSliderDown():
            return super().mouseReleaseEvent(event)
        self._preview_position(self._position_at(event.position().x()))
        self.setValue(self.sliderPosition())
        self.setSliderDown(False)
        self.update()
        event.accept()

    def wheelEvent(self, event):  # noqa: N802
        event.ignore()

    def paintEvent(self, event):  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        enabled = self.isEnabled()
        track = QRectF(3, 4, self.width() - 6, 22)
        painter.setBrush(theme_color(self, "#3b4046", "border"))
        painter.drawRoundedRect(track, 11, 11)
        steps = max(1, self.maximum() - self.minimum())
        position = 15 + (self.width() - 30) * (self.sliderPosition() - self.minimum()) / steps
        fill = (theme_color(self, "#2475ef", "accent") if enabled
                else theme_color(self, "#545964", "border"))
        painter.setBrush(fill)
        painter.drawRoundedRect(QRectF(3, 4, position + 8, 22), 11, 11)
        for index in range(self.minimum(), self.maximum() + 1):
            x = 15 + (self.width() - 30) * (index - self.minimum()) / steps
            selected = enabled and index <= self.sliderPosition()
            painter.setBrush(theme_color(self, "#80adf8" if selected else "#777c83",
                                         "accent" if selected else "text_disabled"))
            painter.drawEllipse(QPointF(x, 15), 2., 2.)
        painter.setBrush(theme_color(self, "#ffffff", "text") if enabled
                         else theme_color(self, "#777d8b", "text_disabled"))
        painter.drawEllipse(QPointF(position, 15), 13., 13.)
        if enabled and self.hasFocus():
            painter.setPen(theme_color(self, "#91baff", "focus"))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(QPointF(position, 15), 13., 13.)


class ComposerEffortSlider(EffortSlider):
    def __init__(self, parent):
        super().__init__(parent)
        self._position = float(self.value())
        self._charge = 0.
        self.travel = MotionVariantAnimation(self)
        self.travel.setDuration(90)
        self.travel.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.travel.valueChanged.connect(self._move_thumb)
        self.power_up = MotionVariantAnimation(self)
        self.power_up.setDuration(520)
        self.power_up.setStartValue(0.)
        self.power_up.setEndValue(1.)
        self.power_up.setEasingCurve(QEasingCurve.Type.InOutSine)
        self.power_up.valueChanged.connect(self._set_charge)
        self.sliderReleased.connect(self._finish_drag)

    def _preview_position(self, position):
        self.display(position, animate=False)
        super()._preview_position(position)

    def _finish_drag(self):
        self.display(self.value(), animate=True)

    def display(self, position, *, animate):
        animate = animate and not motion_policy(self).reduced_motion
        if not animate or position != self.maximum():
            self.power_up.stop()
            self._set_charge(0.)
        if animate and self.travel.state() == self.travel.State.Running and self.travel.endValue() == position:
            return
        self.travel.stop()
        if animate and self._position != position:
            self.travel.setStartValue(self._position)
            self.travel.setEndValue(float(position))
            self.travel.start()
        else:
            self._move_thumb(float(position))

    def _move_thumb(self, position):
        self._position = position
        self.update()

    def _set_charge(self, progress):
        if self._charge != progress:
            self._charge = progress
            self.update()

    def paintEvent(self, event):  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        track = QRectF(3, 7, self.width() - 6, 16)
        step = (self.width() - 30) / max(1, self.maximum() - self.minimum())
        position = 15 + step * (self._position - self.minimum())
        accent = theme_color(self, "#2475ef", "accent")
        painter.setBrush(theme_color(self, "#3b4046", "border"))
        painter.drawRoundedRect(track, 8, 8)
        fill = QRectF(track)
        fill.setRight(min(track.right(), position + 12))
        painter.setBrush(accent)
        painter.drawRoundedRect(fill, 8, 8)

        strength = 4 * self._charge * (1 - self._charge)
        if strength > 0:
            self._paint_charge(painter, track, fill, QPointF(position, 15), accent, strength)

        on_fill = theme_color(self, "#cae0ff", "selection_text")
        if on_fill == accent:
            on_fill = theme_color(self, "#202328", "surface")
        off_fill = theme_color(self, "#969ca6", "text_muted")
        for index in range(self.minimum(), self.maximum() + 1):
            x = 15 + step * (index - self.minimum())
            painter.setBrush(on_fill if x <= position else off_fill)
            painter.drawEllipse(QPointF(x, 15), 1.8, 1.8)
        if self.hasFocus():
            painter.setBrush(accent)
            painter.drawEllipse(QPointF(position, 15), 11.5, 11.5)
        painter.setBrush(theme_color(self, "#ffffff", "text"))
        painter.drawEllipse(QPointF(position, 15), 9.5, 9.5)

    def _paint_charge(self, painter, track, fill, thumb, accent, strength):
        x = track.left() + track.width() * self._charge
        shine = QColor("#ffffff")
        shine.setAlphaF(.65 * strength)
        gradient = QLinearGradient(x - 44, 0, x + 44, 0)
        gradient.setColorAt(0, Qt.GlobalColor.transparent)
        gradient.setColorAt(.5, shine)
        gradient.setColorAt(1, Qt.GlobalColor.transparent)
        clip = QPainterPath()
        clip.addRoundedRect(fill, 8, 8)
        painter.save()
        painter.setClipPath(clip)
        painter.fillRect(fill, gradient)
        painter.restore()
        glow = QColor(accent)
        glow.setAlphaF(.45 * strength)
        painter.setBrush(glow)
        radius = 11 + 4 * strength
        painter.drawEllipse(thumb, radius, radius)


class EffortPopup(QFrame):
    dismissed = Signal()

    def mousePressEvent(self, event):  # noqa: N802
        trigger = self.parentWidget()
        if (event.button() == Qt.MouseButton.LeftButton
                and trigger.rect().contains(trigger.mapFromGlobal(event.globalPosition().toPoint()))):
            # The popup's grab can deliver the trigger press here on Windows.
            self.setAttribute(Qt.WidgetAttribute.WA_NoMouseReplay)
            self.hide()
            event.accept()
            return
        super().mousePressEvent(event)

    def paintEvent(self, event):  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
        painter.fillRect(self.rect(), Qt.GlobalColor.transparent)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
        painter.setPen(theme_color(self, "#35393f", "border"))
        painter.setBrush(theme_color(self, "#202328", "surface"))
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(.5, .5, -.5, -.5), 18, 18)

    def keyPressEvent(self, event):  # noqa: N802
        if event.key() == Qt.Key.Key_Escape:
            self.hide()
            event.accept()
        else:
            super().keyPressEvent(event)

    def hideEvent(self, event):  # noqa: N802
        self.dismissed.emit()
        super().hideEvent(event)


class ReasoningSelector(QPushButton):
    effort_selected = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("reasoningSelector")
        self.setAccessibleName(ui_text('Reasoning level'))
        self.setFixedHeight(COMPOSER_CONTROL_SIZE)
        self._efforts = ()
        self.current_effort = None
        self._chevron = QIcon(str(ASSETS / "chevron-up.svg"))
        self.popup = EffortPopup(self, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint
                                 | Qt.WindowType.NoDropShadowWindowHint)
        self.popup.setObjectName("reasoningPopup")
        self.popup.setAttribute(Qt.WidgetAttribute.WA_NoMouseReplay)
        self.popup.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.popup.setAutoFillBackground(False)
        self.popup.setFrameShape(QFrame.Shape.NoFrame)
        font = self.popup.font()
        font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
        font.setHintingPreference(QFont.HintingPreference.PreferVerticalHinting)
        self.popup.setFont(font)
        self.popup.setFixedSize(280, 124)
        apply_theme_style(self.popup, POPUP_STYLE)
        self.opening = OpeningFade(self.popup)
        layout = QVBoxLayout(self.popup)
        layout.setContentsMargins(16, 14, 16, 12)
        layout.setSpacing(2)
        self.level_label = QLabel(self.popup)
        self.level_label.setObjectName("reasoningLevel")
        self.model_label = QLabel(self.popup)
        self.model_label.setObjectName("reasoningModel")
        for label in (self.level_label, self.model_label):
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setTextFormat(Qt.TextFormat.PlainText)
            layout.addWidget(label)
        layout.addSpacing(8)
        self.slider = ComposerEffortSlider(self.popup)
        layout.addWidget(self.slider)
        self.slider.sliderMoved.connect(self._preview)
        self.slider.valueChanged.connect(self._select)
        self.popup.dismissed.connect(self._restore)
        self.clicked.connect(self._toggle_popup)
        self.set_context((), None, "")

    def set_context(self, efforts, current, model):
        efforts = tuple(efforts)
        same_context = efforts == self._efforts and model == self.model_label.toolTip()
        self._efforts = efforts
        self.current_effort = current if current in self._efforts else None
        margins = self.popup.layout().contentsMargins()
        label_width = self.popup.width() - margins.left() - margins.right()
        self.model_label.setText(self.model_label.fontMetrics().elidedText(
            model, Qt.TextElideMode.ElideMiddle, label_width))
        self.model_label.setToolTip(model)
        self.model_label.setAccessibleName(model)
        with QSignalBlocker(self.slider):
            if not same_context:
                self.slider.setSliderDown(False)
            self.slider.setRange(0, max(0, len(self._efforts) - 1))
            self.slider.setValue(self._efforts.index(current) if self.current_effort else 0)
            self.slider.setSliderPosition(self.slider.value())
        self._display_selection(animate=same_context)
        label = ui_text(REASONING_LABELS.get(self.current_effort, "Reasoning"))
        self.setText(label)
        self.setFixedWidth(max(100, self.fontMetrics().horizontalAdvance(label) + 34))
        self.setAccessibleDescription(label)

    def paintEvent(self, event):  # noqa: N802
        super().paintEvent(event)
        painter = QPainter(self)
        mode = QIcon.Mode.Normal if self.isEnabled() else QIcon.Mode.Disabled
        painter.drawPixmap(self.width() - 16, (self.height() - 6) // 2, self._chevron.pixmap(10, 6, mode))

    def _preview(self, index):
        effort = self._efforts[index] if 0 <= index < len(self._efforts) else None
        label = ui_text(REASONING_LABELS.get(effort, "Reasoning"))
        self.level_label.setText(label)
        self.slider.setAccessibleDescription(label)

    def _display_selection(self, *, animate):
        index = self.slider.value()
        self._preview(index)
        self.slider.display(index, animate=animate and self.popup.isVisible())

    def _select(self, index):
        if not self.isEnabled() or not 0 <= index < len(self._efforts):
            return
        effort = self._efforts[index]
        power_up = len(self._efforts) > 1 and index == len(self._efforts) - 1 and effort != self.current_effort
        self.effort_selected.emit(effort)
        if power_up and self.current_effort == effort and self.popup.isVisible():
            self.slider.power_up.start()

    def _restore(self):
        with QSignalBlocker(self.slider):
            self.slider.setSliderDown(False)
            self.slider.setValue(self._efforts.index(self.current_effort) if self.current_effort else 0)
            self.slider.setSliderPosition(self.slider.value())
        self._display_selection(animate=False)

    def _toggle_popup(self):
        if self.popup.isVisible():
            self.popup.hide()
        else:
            self.showPopup()

    def showPopup(self):  # noqa: N802
        if not self.isEnabled() or not self._efforts:
            return
        self._restore()
        anchor = self.mapToGlobal(QPoint(self.width(), 0))
        bounds = self.screen().availableGeometry()
        x = max(bounds.left(), min(anchor.x() - self.popup.width(), bounds.right() - self.popup.width() + 1))
        self.popup.move(x, max(bounds.top(), anchor.y() - self.popup.height() - 8))
        self.window().installEventFilter(self)
        self.popup.show()
        self.slider.setFocus(Qt.FocusReason.PopupFocusReason)

    def eventFilter(self, watched, event):  # noqa: N802
        if watched is self.window() and event.type() in (QEvent.Type.Move, QEvent.Type.Resize, QEvent.Type.Hide):
            self.popup.hide()
        return super().eventFilter(watched, event)

    def changeEvent(self, event):  # noqa: N802
        if event.type() == QEvent.Type.EnabledChange and not self.isEnabled() and hasattr(self, "popup"):
            self.popup.hide()
        super().changeEvent(event)

    def hideEvent(self, event):  # noqa: N802
        self.popup.hide()
        super().hideEvent(event)


POPUP_STYLE = """
QFrame#reasoningPopup { background: transparent; border: none; border-radius: 18px; }
QLabel { background: transparent; border: none; font-family: Saira; }
QLabel#reasoningLevel { color: #71adff; font-size: 17px; font-weight: 600; }
QLabel#reasoningModel { color: #a7adb7; font-size: 13px; }
QSlider { background: transparent; border: none; }
"""
