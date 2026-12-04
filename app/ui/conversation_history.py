"""Profile-scoped conversation picker; titles are plain text, never instructions."""
from datetime import datetime
from html import escape

from PySide6.QtCore import Qt, Signal, QSize, QPoint, QRect, QRectF, QEasingCurve, QEvent
from PySide6.QtGui import QFont, QPainter, QPixmap
from PySide6.QtWidgets import QVBoxLayout, QListWidgetItem
from app.ui.backdrop_blur import gaussian_backdrop
from app.ui.localization import QFrame, QLabel, QLineEdit, QListWidget, QWidget, ui_extra
from app.ui.motion_runtime import MotionVariantAnimation, motion_policy
from app.ui.theme_runtime import apply_theme_style
from app.ui.settings_style import settings_input_style


_SIDEBAR_BLUR_RADIUS = 36


class ConversationViewport(QWidget):
    """Clip the message view at a stable width without freezing composer layout."""

    def __init__(self, chat):
        super().__init__()
        self.chat = chat
        self._locked_width = None
        chat.setParent(self)

    def lock_width(self, width=None):
        self._locked_width = width
        self._fit()

    def _fit(self):
        width = self.width() if self._locked_width is None else self._locked_width
        # Keep the live column centered as its host changes width. Only its
        # position changes on animation frames, never text wrapping or opacity.
        self.chat.setGeometry((self.width() - width) // 2, 0, width, self.height())

    def paint_background_region(self, painter, target, source):
        self.parentWidget().paint_background_region(painter, target, source.translated(self.pos()))

    def resizeEvent(self, event):  # noqa: N802
        super().resizeEvent(event)
        self._fit()


class ConversationHistoryDock(QWidget):
    """Slide a stable live column, using the shared motion policy."""

    motion_changed = Signal(bool)

    def __init__(self, parent, *, background_surface):
        super().__init__(parent)
        self.sidebar = ConversationHistory(self, background_surface=background_surface)
        self.viewport = None
        self._moving = False
        parent.installEventFilter(self)
        self._open = False
        self.animation = MotionVariantAnimation(self)
        self.animation.setDuration(280)
        self.animation.setEasingCurve(QEasingCurve.Type.InOutSine)
        self.animation.valueChanged.connect(self._reveal)
        self.animation.finished.connect(self._settled)
        self.setFixedWidth(0)
        self.hide()

    def set_viewport(self, viewport):
        self.viewport = viewport

    def set_open(self, opened, *, animated=True):
        self.animation.stop()
        self._open = opened
        start = self.width()
        target = self.sidebar.width() if opened else 0
        if not animated or motion_policy(self).reduced_motion or start == target or self.viewport is None:
            self._settled()
            return
        self._moving = True
        self.motion_changed.emit(True)
        # Use the narrower endpoint during the slide so messages remain wholly
        # inside the host. Opening wraps once here; closing expands once at rest.
        # Reversal retains the current column and its centered position.
        width = min(self.viewport.chat.width(), self.viewport.width() + start - target)
        self.viewport.lock_width(max(1, width))
        self.show()
        self.sidebar.show()
        self.animation.setStartValue(float(start))
        self.animation.setEndValue(float(target))
        self.animation.start()

    def _reveal(self, width):
        self.setFixedWidth(round(width))

    def _settled(self):
        self.animation.stop()
        self.setFixedWidth(self.sidebar.width() if self._open else 0)
        self.setVisible(self._open)
        self.sidebar.setVisible(self._open)
        layout = self.parentWidget().layout()
        if layout is not None:
            layout.invalidate()
            layout.activate()
        if self.viewport is not None:
            self.viewport.lock_width()
        if self._moving:
            self._moving = False
            self.motion_changed.emit(False)

    def finish(self):
        if self._moving:
            self._settled()

    def eventFilter(self, watched, event):  # noqa: N802
        if event.type() == QEvent.Type.Resize:
            self.finish()
        return False

    def resizeEvent(self, event):  # noqa: N802
        super().resizeEvent(event)
        self.sidebar.setGeometry(0, 0, self.sidebar.width(), self.height())


class ConversationHistory(QFrame):
    selected = Signal(str)
    dismissed = Signal()

    def __init__(self, parent=None, *, background_surface=None):
        super().__init__(parent)
        self._background_surface = background_surface
        self._backdrop_key = self._backdrop = None
        self.setObjectName("conversationHistory")
        self._theme_selection_background_role = "surface"
        self.setFixedWidth(272)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 55, 14, 16)
        layout.setSpacing(12)
        self.search = QLineEdit()
        self.search.setPlaceholderText(ui_extra("Search conversations"))
        self.search.setAccessibleName(ui_extra("Search conversations"))
        layout.addWidget(self.search)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.list = QListWidget()
        self.list.setAccessibleName(ui_extra("Conversation history"))
        self.list.setWordWrap(True)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        layout.addWidget(self.list, 1)
        for widget in (self, self.search, self.status, self.list):
            font = widget.font()
            font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
            font.setHintingPreference(QFont.HintingPreference.PreferVerticalHinting)
            widget.setFont(font)
        self.search.textChanged.connect(self._filter)
        self.list.itemClicked.connect(self._select)
        self.list.itemActivated.connect(self._select)
        apply_theme_style(self, """
            QFrame#conversationHistory, QFrame#conversationHistory QWidget { font-family: Saira; font-weight: 400; }
            QFrame#conversationHistory { background: transparent; border: none; }
            QLabel { color: #dedee0; background: transparent; border: none; font-size: 16px; }
            QListWidget { color: #dedee0; background: transparent; border: none; outline: none; font-size: 15px; }
            QListWidget::item { padding: 8px; border-radius: 5px; }
            QListWidget::item:hover { background: rgba(185, 197, 213, 17); }
            QListWidget::item:selected { color: #ffffff; background: rgba(185, 197, 213, 17); }
            QFrame#conversationHistory QScrollBar:vertical { width: 5px; margin: 0; background: transparent; }
            QFrame#conversationHistory QScrollBar::handle:vertical { background: #657385; border-radius: 2px; min-height: 28px; }
            QFrame#conversationHistory QScrollBar::add-line:vertical,
            QFrame#conversationHistory QScrollBar::sub-line:vertical { height: 0; }
            QFrame#conversationHistory QScrollBar::add-page:vertical,
            QFrame#conversationHistory QScrollBar::sub-page:vertical { background: transparent; }
        """)
        apply_theme_style(self.search, settings_input_style("QLineEdit", font_size=15))
        self.hide()

    def paintEvent(self, event):  # noqa: N802
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setClipRect(self.rect())
        backdrop = self._blurred_background()
        if backdrop is not None:
            painter.drawPixmap(*backdrop)

    def invalidate_background(self):
        self._backdrop_key = self._backdrop = None
        self.update()

    def _blurred_background(self):
        surface = self._background_surface
        if surface is None or self.size().isEmpty():
            return None
        origin = self.mapTo(surface, QPoint())
        scale = self.devicePixelRatioF()
        key = (surface.size(), self.size(), origin, scale)
        if key == self._backdrop_key:
            return self._backdrop
        # Sample only the shared wallpaper, with spill around the glass edge.
        # Never grab the live transcript or apply an effect to sidebar controls.
        padding = _SIDEBAR_BLUR_RADIUS * 2
        region = QRect(origin, self.size()).adjusted(-padding, -padding, padding, padding).intersected(surface.rect())
        if region.isEmpty():
            return None
        source = QPixmap(region.size() * scale)
        source.setDevicePixelRatio(scale)
        source.fill(Qt.GlobalColor.transparent)
        bounds = QRectF(QPoint(), region.size())
        painter = QPainter(source)
        surface.paint_background_region(painter, bounds, QRectF(region))
        painter.end()
        result = gaussian_backdrop(source, _SIDEBAR_BLUR_RADIUS)
        self._backdrop_key = key
        self._backdrop = (region.topLeft() - origin, result)
        return self._backdrop

    def populate(self, sessions):
        self.list.clear()
        for session in sessions:
            try:
                date = datetime.fromisoformat(session["updated_at"]).astimezone().strftime("%d %b %Y · %H:%M")
            except ValueError:
                date = ""
            title = self.list.fontMetrics().elidedText(session["title"], Qt.TextElideMode.ElideRight, 212)
            item = QListWidgetItem(title + "\n" + date)
            item.setData(Qt.ItemDataRole.UserRole, session["session_id"])
            item.setData(Qt.ItemDataRole.UserRole + 1, session["title"])
            item.setToolTip("<qt>" + escape(session["title"]) + "</qt>")
            item.setSizeHint(QSize(220, 72))
            self.list.addItem(item)
            if session["current"]:
                self.list.setCurrentItem(item)
        self.status.clear()
        self.status.hide()
        self._filter()

    def set_current_session(self, session_id):
        current = self.list.currentItem()
        if current is not None and current.data(Qt.ItemDataRole.UserRole) == session_id:
            return
        for row in range(self.list.count()):
            if self.list.item(row).data(Qt.ItemDataRole.UserRole) == session_id:
                self.list.setCurrentRow(row)
                return
        self.list.setCurrentRow(-1)

    def _filter(self):
        query = self.search.text().strip().casefold()
        for index in range(self.list.count()):
            item = self.list.item(index)
            item.setHidden(query not in (item.data(Qt.ItemDataRole.UserRole + 1) + " " + item.text()).casefold())

    def _select(self, item):
        self.selected.emit(item.data(Qt.ItemDataRole.UserRole))

    def clear(self):
        self.invalidate_background()
        self.list.clear()
        self.search.clear()
        self.status.clear()
        self.hide()

    def keyPressEvent(self, event):  # noqa: N802
        if event.key() == Qt.Key.Key_Escape:
            self.dismissed.emit()
        else:
            super().keyPressEvent(event)
