"""Theme-aware image-request placeholders with the shared visibility lifecycle."""
from app.ui.localization import ui_text, QWidget

from math import cos, pi, sin
from random import Random

from PySide6.QtCore import QElapsedTimer, QEvent, QPointF, QRectF, QTimer, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QRadialGradient

from app.ui.theme_runtime import color, controller_for
from app.ui.motion_runtime import motion_policy, watch_motion


class GenerationPlaceholder(QWidget):
    cycle_ms = 10_000
    _cached_visuals = None

    def __init__(self, parent=None, *, aspect_ratio=1.0):
        super().__init__(parent)
        self.setObjectName("imageGenerationPlaceholder")
        self.setAccessibleName(ui_text('Generating image'))
        self.aspect_ratio = aspect_ratio
        self.active = False
        self._occluded = False
        self.status = "Generating image…"
        self._status_key = self._status_path = None
        self._elapsed_ms = 0
        self._dot_key = None
        self._dots = ()
        self._clock = QElapsedTimer()
        self._motion_speed = motion_policy(self).speed
        self.timer = QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self._tick)
        if GenerationPlaceholder._cached_visuals is None:
            layers = tuple(self._layer(color) for color in
                           ("#142942", "#541c2b", "#702438", "#091a30"))
            grain = QImage(256, 256, QImage.Format.Format_ARGB32_Premultiplied)
            random = Random(71)
            for y in range(256):
                for x in range(256):
                    shade = 235 if random.random() > .5 else 0
                    grain.setPixelColor(x, y, QColor(shade, shade, shade, random.randrange(3, 14)))
            GenerationPlaceholder._cached_visuals = (layers, grain)
        self.layers, self.grain = GenerationPlaceholder._cached_visuals
        self.set_frame_width(280)
        self._motion_watch = watch_motion(self, self._motion_changed)

    @staticmethod
    def _layer(color):
        image = QImage(320, 320, QImage.Format.Format_ARGB32_Premultiplied)
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        gradient = QRadialGradient(160, 160, 160)
        gradient.setColorAt(0, QColor(color))
        gradient.setColorAt(.22, QColor(color))
        transparent = QColor(color)
        transparent.setAlpha(0)
        gradient.setColorAt(1, transparent)
        painter.fillRect(image.rect(), gradient)
        painter.end()
        return image

    def set_frame_width(self, width):
        width = max(1, min(420, width))
        self.setFixedSize(width, max(1, round(width / self.aspect_ratio)))

    def start(self):
        self.active = True
        self.status = "Generating image…"
        self.setAccessibleName(ui_text(self.status))
        self._resume()

    def stop(self, status=""):
        self._pause()
        self.active = False
        self.status = status
        self.setAccessibleName(ui_text(status or "Image generation finished"))
        self.update()

    def _pause(self):
        if self._clock.isValid():
            self._elapsed_ms += self._clock.elapsed() * self._motion_speed
            self._clock.invalidate()
        self.timer.stop()

    def _resume(self):
        if (self.active and self.isVisible() and not self._occluded and not self.window().isMinimized()
                and not motion_policy(self).reduced_motion):
            if not self._clock.isValid():
                self._clock.start()
            self.timer.start()

    def _motion_changed(self):
        self._pause()
        self._motion_speed = motion_policy(self).speed
        self._resume()
        self.update()

    def set_occluded(self, occluded):
        self._occluded = bool(occluded)
        self._pause() if self._occluded else self._resume()

    def showEvent(self, event):  # noqa: N802
        super().showEvent(event)
        self.window().installEventFilter(self)
        self._resume()

    def hideEvent(self, event):  # noqa: N802
        self._pause()
        super().hideEvent(event)

    def eventFilter(self, watched, event):  # noqa: N802
        if watched is self.window() and event.type() == QEvent.Type.WindowStateChange:
            self._pause() if watched.isMinimized() else self._resume()
        return super().eventFilter(watched, event)

    def _tick(self):
        if self.visibleRegion().isEmpty():
            return  # Occluded/scrolled-out frames do no painting work.
        self.update()

    def paintEvent(self, event):  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        bounds = QRectF(self.rect())
        clip = QPainterPath()
        clip.addRoundedRect(bounds, 13, 13)
        painter.setClipPath(clip)
        elapsed = self._elapsed_ms + (self._clock.elapsed() * self._motion_speed if self._clock.isValid() else 0)
        appearance = self.placeholder_appearance()
        style = appearance.get("style")
        if style in ("shimmer_dots", "cyber_glitch"):
            if style == "cyber_glitch":
                self._paint_glitch(painter, bounds, elapsed, appearance)
            else:
                self._paint_dots(painter, bounds, elapsed, appearance)
            if self.status and not self.active:
                self._draw_status(painter, bounds)
            return
        painter.fillRect(bounds, QColor("#101720"))
        phase = 2 * pi * elapsed / self.cycle_ms
        for index, layer in enumerate(self.layers):
            angle = phase * (1 + index * .17) + index * 1.7
            cx = self.width() * (.48 + .34 * sin(angle))
            cy = self.height() * (.45 + .30 * cos(angle * .83 + index))
            width = self.width() * (1.15 + .32 * sin(angle + 1))
            height = self.height() * (1.30 + .30 * cos(angle))
            painter.setOpacity(.72 + .14 * sin(angle * 1.3))
            painter.drawImage(QRectF(cx - width / 2, cy - height / 2, width, height), layer)
        painter.setOpacity(.75)
        painter.drawImage(bounds, self.grain)
        if self.status:
            painter.setOpacity(1)
            shade = QLinearGradient(0, self.height() * .65, 0, self.height())
            shade.setColorAt(0, QColor(8, 13, 20, 0))
            shade.setColorAt(1, QColor(8, 13, 20, 145))
            painter.fillRect(bounds, shade)
            if not self.active:
                self._draw_status(painter, bounds)

    def placeholder_appearance(self):
        controller = controller_for(self)
        if controller is None:
            return {}
        return controller.current.package.get("manifest", {}).get("image_placeholder", {})

    def _dot_pattern(self):
        key = (self.width(), self.height())
        if key != self._dot_key:
            # Fixed positions; only brightness changes. Stable phases keep
            # resize/theme switches from restarting the shimmer or reshuffling.
            spacing = 17.0
            columns = max(1, int((self.width() - 22) / spacing) + 1)
            rows = max(1, int((self.height() - 22) / spacing) + 1)
            left = (self.width() - (columns - 1) * spacing) / 2
            top = (self.height() - (rows - 1) * spacing) / 2
            dots = []
            for row in range(rows):
                for column in range(columns):
                    random = Random(71 + row * 1009 + column * 9176)
                    dots.append((QPointF(left + column * spacing, top + row * spacing),
                                 random.random() * 2 * pi, .85 + random.random() * .30))
            self._dots = tuple(dots)
            self._dot_key = key
        return self._dots

    def _paint_dots(self, painter, bounds, elapsed, appearance):
        painter.fillRect(bounds, color(appearance.get("background", "#141414")))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color(appearance.get("dot", "#ffffff")))
        phase = 2 * pi * elapsed / self.cycle_ms
        for position, offset, speed in self._dot_pattern():
            brightness = (.5 + .5 * sin(phase * speed + offset)) ** 1.4
            painter.setOpacity(.055 + .325 * brightness)
            painter.drawEllipse(position, .9, .9)
        painter.setOpacity(1)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor("#222222"), 1.0))
        painter.drawRoundedRect(bounds.adjusted(.5, .5, -.5, -.5), 12.5, 12.5)

    def _paint_glitch(self, painter, bounds, elapsed, appearance):
        """Bounded procedural artwork driven only by the shared animation clock."""
        accent = color(appearance.get("accent", "#74fff8"))
        secondary = color(appearance.get("secondary", "#a93446"))
        painter.fillRect(bounds, color(appearance.get("background", "#100c11")))
        width, height = bounds.width(), bounds.height()
        seconds = elapsed / 1000
        # Short local displacements separated by long quiet intervals; the
        # background never flashes. Motion policy already scales/freezes time.
        pulse = elapsed % 4200
        burst = sin(pi * pulse / 720) ** 2 if pulse < 720 else 0
        random = Random(2077 + int(elapsed / 90))

        grid = QColor(secondary)
        grid.setAlpha(32)
        painter.setPen(QPen(grid, 1))
        for x in range(16, int(width), 24):
            painter.drawLine(QPointF(x, 0), QPointF(x, height))
        for y in range(16, int(height), 24):
            painter.drawLine(QPointF(0, y), QPointF(width, y))

        # Sparse digital fragments have stable positions and low brightness.
        pattern = Random(2077)
        painter.setPen(Qt.PenStyle.NoPen)
        for index in range(48):
            x, y = pattern.random() * width, pattern.random() * height
            length = pattern.randrange(4, 25)
            ink = QColor(accent if index % 3 else secondary)
            ink.setAlpha(round(16 + 18 * (.5 + .5 * sin(seconds * 1.7 + index))))
            painter.setBrush(ink)
            painter.drawRect(QRectF(x, y, length, 1 if index % 4 else 2))

        # A wireframe image symbol is cut into independently displaced slices.
        side = min(width * .44, height * .42, 150)
        frame = QRectF((width - side) / 2, (height - side * .78) / 2,
                       side, side * .78)
        glyph = QPainterPath()
        corner = side * .15
        for x, y, dx, dy in ((frame.left(), frame.top(), 1, 1),
                             (frame.right(), frame.top(), -1, 1),
                             (frame.left(), frame.bottom(), 1, -1),
                             (frame.right(), frame.bottom(), -1, -1)):
            glyph.moveTo(x, y + dy * corner)
            glyph.lineTo(x, y)
            glyph.lineTo(x + dx * corner, y)
        glyph.moveTo(frame.left() + side * .12, frame.bottom() - side * .12)
        glyph.lineTo(frame.left() + side * .36, frame.top() + side * .31)
        glyph.lineTo(frame.left() + side * .53, frame.top() + side * .49)
        glyph.lineTo(frame.left() + side * .69, frame.top() + side * .36)
        glyph.lineTo(frame.right() - side * .12, frame.bottom() - side * .12)
        glyph.addEllipse(QPointF(frame.left() + side * .68, frame.top() + side * .20),
                         side * .045, side * .045)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        slice_height = frame.height() / 7
        for index in range(7):
            shift = burst * random.uniform(-12, 12)
            painter.save()
            painter.setClipRect(QRectF(0, frame.top() + index * slice_height,
                                      width, slice_height), Qt.ClipOperation.IntersectClip)
            for ink, offset, opacity in ((secondary, shift - 2 - burst * 4, 155),
                                         (accent, shift + 1 + burst * 3, 175)):
                tint = QColor(ink)
                tint.setAlpha(opacity)
                painter.setPen(QPen(tint, 1.25))
                painter.save()
                painter.translate(offset, 0)
                painter.drawPath(glyph)
                painter.restore()
            painter.restore()

        # Narrow horizontal tearing and a dim rolling scan band complete the
        # CRT effect without changing the placeholder's real progress/status.
        painter.setPen(Qt.PenStyle.NoPen)
        for index in range(5):
            y = (height * (.13 + index * .173) + seconds * (9 + index * 3)) % height
            length = width * random.uniform(.10, .48)
            x = random.uniform(-.1, .9) * width
            tint = QColor(accent if index % 2 else secondary)
            tint.setAlpha(round(70 * burst))
            painter.setBrush(tint)
            painter.drawRect(QRectF(x, y, length, 1 + index % 2))
        scan_y = (elapsed % 6400) / 6400 * (height + 40) - 20
        scan = QLinearGradient(0, scan_y - 18, 0, scan_y + 18)
        clear, glow = QColor(accent), QColor(accent)
        clear.setAlpha(0)
        glow.setAlpha(16)
        scan.setColorAt(0, clear)
        scan.setColorAt(.5, glow)
        scan.setColorAt(1, clear)
        painter.fillRect(QRectF(0, scan_y - 18, width, 36), scan)
        line = QColor(0, 0, 0, 45)
        painter.setPen(QPen(line, 1))
        for y in range(2, int(height), 4):
            painter.drawLine(QPointF(0, y), QPointF(width, y))
        edge = QColor(secondary)
        edge.setAlpha(115)
        painter.setPen(QPen(edge, 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(bounds.adjusted(.5, .5, -.5, -.5), 12.5, 12.5)

    def _draw_status(self, painter, bounds):
        font = painter.font()
        font.setPixelSize(13)
        font.setWeight(QFont.Weight.Medium)
        metrics = QFontMetricsF(font)
        baseline = bounds.bottom() - 24 - metrics.descent()
        left = bounds.left() + 24
        text = str(ui_text(self.status))
        key = (text, bounds.width(), bounds.height(), font.key())
        if key != self._status_key:
            label = metrics.elidedText(text, Qt.TextElideMode.ElideRight,
                                      max(0, bounds.right() - 24 - left))
            self._status_path = QPainterPath()
            self._status_path.addText(QPointF(left, baseline), font, label)
            self._status_key = key
        painter.fillPath(self._status_path, QColor("#b6b9c0"))
