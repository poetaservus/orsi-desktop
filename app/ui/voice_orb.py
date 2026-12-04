"""Native port of the website hover waves; no microphone or audio ownership."""
from math import exp, floor, sin

from PySide6.QtCore import QElapsedTimer, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

from app.ui.motion_runtime import motion_policy


# The desktop hover field in orsi_website/script.js, cropped around a stationary
# pointer. Keep its source-pixel units so spacing, phase and amplitude scale together.
_FIELD_WIDTH, _FIELD_HEIGHT = 1440, 504
_POINTER_X, _POINTER_Y = _FIELD_WIDTH / 2, _FIELD_HEIGHT / 2
_LENS_RADIUS = 136 * 0.85
_LINE_COUNT = 7  # The website's compact desktop field: Math.round(height / 72).
_PALETTE = ((36, 50, 71), (59, 86, 117), (228, 229, 235))


def _wave_y(x, line, layer, seconds):
    layer_phase = layer * 1.31
    layer_speed = 1 + layer * 0.13
    base_y = ((line + 0.5 + layer * 0.19) / _LINE_COUNT) * _FIELD_HEIGHT
    wave_index = line + layer * _LINE_COUNT
    dx, dy = x / _FIELD_WIDTH - 0.5, base_y / _FIELD_HEIGHT - 0.5
    influence = exp(-(dx * dx * 11 + dy * dy * 22))
    drift = sin(x * 0.009 + seconds * 0.28 * layer_speed + wave_index * 0.31 + layer_phase) * (2.1 + layer * 0.45)
    response = sin(x * 0.016 - seconds * 0.2 * layer_speed + wave_index * 0.47 + layer_phase) * influence * (29 + layer * 4)
    return base_y + drift + response


def paint_wave_circle(painter, bounds, seconds, input_level=0.0):
    """Port the website's desktop hover waves, including its dashed paths/glow dots."""
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    circle = QRectF(bounds).adjusted(3, 3, -3, -3)
    center = circle.center()
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor("#060a14"))
    painter.drawEllipse(circle)
    clip = QPainterPath()
    clip.addEllipse(circle)
    painter.setClipPath(clip)
    painter.translate(center)
    scale = circle.width() / (2 * _LENS_RADIUS)
    painter.scale(scale, scale)
    painter.translate(-_POINTER_X, -_POINTER_Y)
    painter.setOpacity(0.82)  # .hero-wave opacity in the reference stylesheet.
    for layer in range(3):
        alpha = 0.32 + (layer % 2) * 0.06 + 0.18
        for line in range(_LINE_COUNT):
            path = QPainterPath()
            for x in range(-12, _FIELD_WIDTH + 13, 12):
                y = _wave_y(x, line, layer, seconds)
                if x == -12:
                    path.moveTo(x, y)
                else:
                    path.lineTo(x, y)
            color = QColor(*_PALETTE[(line + layer) % len(_PALETTE)])
            color.setAlphaF(alpha)
            pen = QPen(color, 1)
            pen.setDashPattern([1, 6])
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(path)
            painter.setPen(Qt.PenStyle.NoPen)
            x = _POINTER_X - _LENS_RADIUS * 1.8
            while x <= _POINTER_X + _LENS_RADIUS * 1.8:
                y = _wave_y(x, line, layer, seconds)
                dx, dy = x - _POINTER_X, y - _POINTER_Y
                glow = exp(-(dx * dx + dy * dy) / (2 * _LENS_RADIUS * _LENS_RADIUS))
                if glow >= 0.045:
                    rgb = _PALETTE[(line + layer + floor(x / 32)) % len(_PALETTE)]
                    brightness = input_level * glow
                    if brightness:
                        rgb = tuple(round(channel + (255 - channel) * brightness) for channel in rgb)
                    color = QColor(*rgb)
                    color.setAlphaF(min(0.98, 0.5 + glow * 0.48 + brightness * 0.18))
                    painter.setBrush(color)
                    size = 1.6 + glow * 1.1 + brightness * 2.8
                    painter.drawRect(QRectF(x - size / 2, y - size / 2, size, size))
                x += 12
    painter.restore()


class VoiceOrb(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(116, 116)
        self.setAccessibleName("Voice wave animation")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._phase = 0.0
        self._input_level = self._pending_level = 0.0
        self._clock = QElapsedTimer()
        self._clock.start()
        self._speed = 1.0
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._advance)
        self._policy = motion_policy(self)
        if hasattr(self._policy, "changed"):
            self._policy.changed.connect(self._sync_motion)

    def _advance(self):
        elapsed = min(0.1, self._clock.restart() / 1000)
        self._phase += elapsed * self._speed
        self._input_level = max(self._pending_level, self._input_level * exp(-elapsed / 0.14))
        self._pending_level = 0.0
        self.update()

    def set_input_level(self, level):
        if self._timer.isActive():
            self._pending_level = max(self._pending_level, level)

    def reset_input_level(self):
        self._input_level = self._pending_level = 0.0
        self.update()

    def _sync_motion(self):
        self._speed = self._policy.speed
        animate = self.isVisible() and self.isEnabled() and not self._policy.reduced_motion
        self._clock.restart()
        if animate:
            self._timer.start()
        else:
            self._timer.stop()
            self.reset_input_level()
        self.update()

    def showEvent(self, event):  # noqa: N802
        super().showEvent(event)
        self._sync_motion()

    def hideEvent(self, event):  # noqa: N802
        self._timer.stop()
        self.reset_input_level()
        super().hideEvent(event)

    def changeEvent(self, event):  # noqa: N802
        from PySide6.QtCore import QEvent
        super().changeEvent(event)
        if event.type() == QEvent.Type.EnabledChange:
            self._sync_motion()

    def paintEvent(self, event):  # noqa: N802
        painter = QPainter(self)
        paint_wave_circle(painter, self.rect(), self._phase, self._input_level)
