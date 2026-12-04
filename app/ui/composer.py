"""Shared chat composer paint, controls and typography."""
from app.ui.localization import ui_text, QFrame, QLabel, QPushButton, QTextEdit, QWidget

from pathlib import Path

from PySide6.QtCore import QEasingCurve, QEvent, QPoint, QPointF, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QLinearGradient, QPainter, QPainterPath, QPalette, QPen, QPolygonF
from PySide6.QtWidgets import QGraphicsOpacityEffect, QHBoxLayout, QSizePolicy, QStyle, QStyledItemDelegate
from app.ui.inputs import ScrollSafeComboBox
from app.ui.motion import OpeningFade
from app.ui.motion_runtime import MotionVariantAnimation
from app.ui.theme_runtime import apply_theme_style, set_theme_icon, theme_color

ASSETS = Path(__file__).with_name("assets")
COMPOSER_WIDTH = 799
COMPOSER_HEIGHT = 54
MESSAGE_COMPOSER_HEIGHT = 110
COMPOSER_CONTROL_SIZE = 34

REASONING_LABELS = {"none": "None", "minimal": "Minimal", "low": "Low", "medium": "Medium", "high": "High", "xhigh": "Extra High", "max": "Max"}


def composer_selector(parent, name, width):
    selector = ComposerModelSelector(parent)
    selector.setObjectName("composerSelector")
    selector.setAccessibleName(name)
    selector.setFixedSize(width, COMPOSER_CONTROL_SIZE)
    return selector


class ComposerModelSelector(ScrollSafeComboBox):
    """Keep the composer's model list above its trigger and within the screen."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._placing_popup = False
        self._model_popup = None

    def showPopup(self):  # noqa: N802
        popup = self.view().window()
        if self.mapToGlobal(QPoint()).y() <= self.screen().availableGeometry().top() + 6:
            return
        if popup is not self._model_popup:
            self._model_popup = popup
            popup.setObjectName("composerModelPopup")
            view = self.view()
            view.setObjectName("composerModelList")
            view.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
            self.setItemDelegate(_ComposerModelDelegate(self))
            apply_theme_style(popup, MODEL_POPUP_STYLE)
            self.opening = OpeningFade(popup)
        popup.installEventFilter(self)
        super().showPopup()

    def eventFilter(self, watched, event):  # noqa: N802
        if watched is getattr(self, "_model_popup", None) and not self._placing_popup:
            if event.type() == QEvent.Type.Show or (
                watched.isVisible() and event.type() in (QEvent.Type.Move, QEvent.Type.Resize)
            ):
                self._position_popup(watched)
        return super().eventFilter(watched, event)

    def _position_popup(self, popup):
        bounds = self.screen().availableGeometry()
        anchor = self.mapToGlobal(QPoint(0, 0))
        height = min(popup.height(), anchor.y() - bounds.top() - 6)
        if height <= 0:
            return
        width = min(bounds.width(), max(popup.width(), self.view().minimumWidth()))
        x = max(bounds.left(), min(anchor.x() + self.width() - width, bounds.right() - width + 1))
        self._placing_popup = True
        try:
            popup.setGeometry(QRect(x, anchor.y() - height - 6, width, height))
        finally:
            self._placing_popup = False


class _ComposerModelDelegate(QStyledItemDelegate):
    def __init__(self, selector):
        super().__init__(selector.view())
        self.selector = selector

    def paint(self, painter, option, index):
        super().paint(painter, option, index)
        if index.row() != self.selector.currentIndex():
            return
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        ink = (theme_color(self.selector, "#f4f6fb", "selection_text")
               if option.state & QStyle.StateFlag.State_Selected else theme_color(self.selector, "#74b6ff", "accent"))
        painter.setPen(QPen(ink, 1.6,
                            Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        x, y = option.rect.right() - 15, option.rect.center().y()
        painter.drawPolyline(QPolygonF([QPointF(x - 4, y), QPointF(x - 1, y + 3), QPointF(x + 4, y - 3)]))
        painter.restore()


MODEL_POPUP_STYLE = """
QFrame#composerModelPopup {
    background: #262a33; border: 1px solid #4b505d; border-radius: 10px;
}
QListView#composerModelList {
    background: transparent; color: #dedee0; border: none; outline: none; padding: 5px;
    font-family: Saira; font-size: 13px;
}
QListView#composerModelList::item {
    min-height: 32px; padding: 0 28px 0 10px; border-radius: 6px;
}
QListView#composerModelList::item:hover { background: #3e4551; }
QListView#composerModelList::item:selected { background: #414753; color: #f4f6fb; }
QListView#composerModelList QScrollBar:vertical { width: 6px; margin: 5px 0; }
QListView#composerModelList QScrollBar::handle:vertical {
    background: #3f4149; border-radius: 3px; min-height: 36px; margin: 0;
}
"""


def composer_microphone(parent):
    button = QPushButton(parent)
    button.setObjectName("composerMicrophone")
    button.setFixedSize(COMPOSER_CONTROL_SIZE, COMPOSER_CONTROL_SIZE)
    set_theme_icon(button, "microphone")
    button.setIconSize(QSize(22, 22))
    button.setAccessibleName(ui_text('Microphone (coming soon)'))
    button.setToolTip(ui_text('Microphone (coming soon)'))
    button.setEnabled(False)
    return button


class MessageInput(QTextEdit):
    submit_requested = Signal()
    attachments_requested = Signal(object)
    cancelled_ptt_key = None

    def canInsertFromMimeData(self, source):  # noqa: N802
        return source.hasImage() or (source.hasUrls() and all(u.isLocalFile() for u in source.urls())) or super().canInsertFromMimeData(source)

    def insertFromMimeData(self, source):  # noqa: N802
        if source.hasImage() or (source.hasUrls() and all(u.isLocalFile() for u in source.urls())):
            self.attachments_requested.emit(source)
        else:
            super().insertFromMimeData(source)

    def keyPressEvent(self, event):  # noqa: N802
        if event.key() == self.cancelled_ptt_key:
            if event.isAutoRepeat():
                event.accept()
                return
            self.cancelled_ptt_key = None
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self.submit_requested.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event):  # noqa: N802
        if event.key() == self.cancelled_ptt_key and not event.isAutoRepeat():
            self.cancelled_ptt_key = None
        super().keyReleaseEvent(event)


class ComposerFrame(QFrame):
    """Paint the same pill in chat and image inspection."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAutoFillBackground(False)
        self._panel_visible = True

    def set_panel_visible(self, visible):
        if self._panel_visible != visible:
            self._panel_visible = visible
            self.update()

    def paintEvent(self, event):  # noqa: N802
        if not self._panel_visible:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(1., 1., -1., -1.)
        radius = min(27., rect.height() / 2)
        path = QPainterPath()
        path.addRoundedRect(rect, radius, radius)
        fill = QLinearGradient(rect.topLeft(), rect.bottomLeft())
        fill.setColorAt(0., theme_color(self, "#2c3036", "composer_top"))
        fill.setColorAt(.45, theme_color(self, "#2a2e34", "composer_middle"))
        fill.setColorAt(1., theme_color(self, "#282c32", "composer_bottom"))
        painter.setPen(theme_color(self, "#373c43", "composer_border"))
        painter.setBrush(fill)
        painter.drawPath(path)
        painter.setPen(theme_color(self, QColor(255, 255, 255, 8), "composer_highlight"))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(rect.adjusted(2., 2., -2., -2.), max(1., radius - 2), max(1., radius - 2))


class VoiceExitButton(QPushButton):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("voiceExitButton")
        self.setFixedSize(COMPOSER_CONTROL_SIZE, COMPOSER_CONTROL_SIZE)
        self.setToolTip(ui_text("Leave voice mode"))
        self.setAccessibleName(ui_text("Leave voice mode"))

    def paintEvent(self, event):  # noqa: N802
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(theme_color(self, "#dedee0", "composer_text"), 1.5)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        center = QRectF(self.rect()).center()
        for x in (-4.5, 4.5):
            diagonal = QPointF(x, 4.5)
            painter.drawLine(center - diagonal, center + diagonal)


class VoiceModelButton(QPushButton):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("voiceModelButton")
        self.setFixedSize(COMPOSER_CONTROL_SIZE, COMPOSER_CONTROL_SIZE)
        self.setToolTip(ui_text("Model settings"))
        self.setAccessibleName(ui_text("Model settings"))

    def paintEvent(self, event):  # noqa: N802
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        ink = (theme_color(self, "#cbd0da", "icon") if self.isEnabled()
               else theme_color(self, "#777d8b", "text_disabled"))
        pen = QPen(ink, 1.5)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        center = QRectF(self.rect()).center()
        for x in (-4, 0, 4):
            painter.drawLine(center + QPointF(x, -5), center + QPointF(x, 5))


class VoiceModelPanel(QFrame):
    """An in-window popover so the existing selectors can open their own menus."""

    def __init__(self, parent, anchor, voice_row):
        super().__init__(parent)
        self.setObjectName("voiceModelPanel")
        self._anchor = anchor
        self._voice_row = voice_row
        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)
        self._opacity = QGraphicsOpacityEffect(self)
        self.setGraphicsEffect(self._opacity)
        self.animation = MotionVariantAnimation(self)
        self.animation.setDuration(200)
        self.animation.setStartValue(0.0)
        self.animation.setEndValue(1.0)
        self.animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.animation.valueChanged.connect(self._place)
        self.animation.finished.connect(lambda: self._place(1.0))
        self.hide()

    def reveal(self):
        self._place(0.0)
        self.show()
        self.raise_()
        self.animation.start()

    def reposition(self):
        if self.isVisible():
            running = self.animation.state() == MotionVariantAnimation.State.Running
            self._place(self.animation.currentValue() if running else 1.0)

    def _place(self, progress):
        self.resize(self.sizeHint())
        parent = self.parentWidget()
        anchor_x = self._anchor.mapTo(parent, QPoint()).x()
        x = max(8, min(anchor_x, parent.width() - self.width() - 8))
        row_top = self._voice_row.mapTo(parent, QPoint()).y()
        y = row_top - self.height() - 8 + round(12 * (1 - progress))
        self.move(x, max(8, y))
        self._opacity.setOpacity(progress)
        self._opacity.setEnabled(progress < 1.0)

    def hideEvent(self, event):  # noqa: N802
        self.animation.stop()
        super().hideEvent(event)


def composer_tools(parent):
    tools = QWidget(parent)
    tools.setObjectName("composerTools")
    tools.setFixedHeight(COMPOSER_CONTROL_SIZE)
    layout = QHBoxLayout(tools)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(4)
    buttons = []
    for name, asset, description in (
        ("composerAddPlaceholder", "plus.svg", "Attach images or files"),
        ("composerFolderPlaceholder", "folder.svg", "Folder (placeholder)"),
    ):
        button = QPushButton(tools)
        button.setObjectName(name)
        button.setFixedSize(COMPOSER_CONTROL_SIZE, COMPOSER_CONTROL_SIZE)
        set_theme_icon(button, "attach" if asset == "plus.svg" else "folder")
        button.setIconSize(QSize(24, 24))
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        button.setToolTip(ui_text(description))
        button.setAccessibleName(ui_text(description))
        button.setAutoDefault(False)
        layout.addWidget(button)
        buttons.append(button)
    return tools, *buttons


class ComposerDirectory(QFrame):
    """A quiet, elided folder label with the full path available on hover."""

    clear_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("composerDirectory")
        self.setFixedHeight(26)
        self.setMaximumWidth(220)
        self._name = ""
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 0, 4, 0)
        layout.setSpacing(6)
        self.label = QLabel(self)
        self.label.setObjectName("composerDirectoryName")
        self.label.setTextFormat(Qt.TextFormat.PlainText)
        self.label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.clear_button = QPushButton("\u00d7", self)
        self.clear_button.setObjectName("composerDirectoryClear")
        self.clear_button.setFixedSize(20, 20)
        self.clear_button.setToolTip(ui_text('Clear working folder'))
        self.clear_button.setAccessibleName(ui_text('Clear working folder'))
        self.clear_button.clicked.connect(self.clear_requested)
        layout.addWidget(self.label, 1)
        layout.addWidget(self.clear_button)
        self.label.installEventFilter(self)

    def set_directory(self, directory):
        self._name = (directory.name or str(directory)) if directory is not None else ""
        path = str(directory) if directory is not None else ""
        self.setToolTip(path)
        self.label.setToolTip(path)
        self.label.setAccessibleName(path)
        self._fit_name()

    def _fit_name(self):
        self.setMaximumWidth(min(220, self.label.fontMetrics().horizontalAdvance(self._name) + 42))
        self._elide_name()

    def eventFilter(self, watched, event):  # noqa: N802
        if watched is self.label:
            if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
                self._fit_name()
            elif event.type() == QEvent.Type.Resize:
                self._elide_name()
        return super().eventFilter(watched, event)

    def _elide_name(self):
        self.label.setText(self.label.fontMetrics().elidedText(
            self._name, Qt.TextElideMode.ElideMiddle, max(0, self.label.width())))

    def resizeEvent(self, event):  # noqa: N802
        super().resizeEvent(event)
        self._elide_name()


def configure_input(input):
    input.setObjectName("messageInput")
    input.setPlaceholderText(ui_text('Ask O.R.S.I.'))
    input.setAcceptRichText(False)
    input.setFixedHeight(41)
    input.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    input.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    palette = input.palette()
    palette.setColor(QPalette.ColorRole.PlaceholderText, QColor("#a2a8ba"))
    input.setPalette(palette)


def configure_send(button):
    button.setObjectName("sendButton")
    button.setFixedSize(COMPOSER_CONTROL_SIZE, COMPOSER_CONTROL_SIZE)
    set_theme_icon(button, "send")
    button.setIconSize(QSize(28, 28))
    button.setToolTip(ui_text('Send'))
    button.setAccessibleName(ui_text('Send'))
    button.setAutoDefault(False)


COMPOSER_STYLE = """
QFrame#composer { background: transparent; border: none; border-radius: 27px; }
QWidget#composerTools { background: transparent; border: none; }
QFrame#composerDirectory {
    background: rgba(255, 255, 255, 8); border: 1px solid #373c43; border-radius: 13px;
}
QLabel#composerDirectoryName {
    background: transparent; color: #a2a8ba; border: none; font-family: Saira; font-size: 12px;
}
QPushButton#composerDirectoryClear {
    background: transparent; color: #a2a8ba; border: none; border-radius: 10px;
    padding: 0; font-size: 15px;
}
QPushButton#composerDirectoryClear:hover, QPushButton#composerDirectoryClear:focus {
    background: rgba(255, 255, 255, 14); color: #dedee0;
}
QPushButton#composerMicrophone { background: transparent; border: none; padding: 0; }
QPushButton#reasoningSelector {
    background: transparent; color: #dedee0; border: none; border-radius: 17px;
    padding: 3px 22px 3px 8px; font-family: Saira; font-size: 13px;
}
QPushButton#reasoningSelector:hover, QPushButton#reasoningSelector:focus { background: rgba(255, 255, 255, 14); }
QPushButton#reasoningSelector:disabled { color: #777d8b; }
QComboBox#composerSelector {
    background: transparent; color: #dedee0; border: none; border-radius: 17px; combobox-popup: 0;
    padding: 3px 8px; font-family: Saira; font-size: 13px;
}
QComboBox#composerSelector:hover, QComboBox#composerSelector:focus { background: rgba(255, 255, 255, 14); }
QComboBox#composerSelector:disabled { color: #777d8b; }
QComboBox#composerSelector::drop-down { border: none; width: 18px; }
QPushButton#composerAddPlaceholder, QPushButton#composerFolderPlaceholder,
QPushButton#sendButton, QPushButton#stopButton, QPushButton#voiceExitButton, QPushButton#voiceModelButton {
    background: transparent; border: none; border-radius: 17px; padding: 0;
}
QLabel#voiceHint { color: #a2a8ba; font-family: Saira; font-size: 16px; }
QLabel#liveCaption { color: #dedee0; font-family: Saira; font-size: 16px; }
QLabel#liveCaption[listening="true"] { color: #a2a8ba; font-size: 13px; }
QToolButton#liveVoiceOptions {
    background: rgba(255, 255, 255, 8); color: #dce2ee; border: 1px solid #373c43;
    border-radius: 12px; padding: 4px 28px 4px 12px; font-family: Saira; font-size: 13px;
}
QToolButton#liveVoiceOptions:hover, QToolButton#liveVoiceOptions:focus { background: rgba(255, 255, 255, 14); }
QToolButton#liveVoiceOptions:pressed { background: rgba(255, 255, 255, 22); }
QPushButton#composerAddPlaceholder:hover, QPushButton#composerFolderPlaceholder:hover,
QPushButton#sendButton:hover, QPushButton#stopButton:hover,
QPushButton#voiceExitButton:hover, QPushButton#voiceExitButton:focus,
QPushButton#voiceModelButton:hover, QPushButton#voiceModelButton:focus { background: rgba(255, 255, 255, 14); }
QPushButton#composerAddPlaceholder:pressed, QPushButton#composerFolderPlaceholder:pressed,
QPushButton#sendButton:pressed, QPushButton#stopButton:pressed,
QPushButton#voiceExitButton:pressed, QPushButton#voiceModelButton:pressed { background: rgba(255, 255, 255, 8); }
QPushButton#composerAddPlaceholder:disabled, QPushButton#composerFolderPlaceholder:disabled,
QPushButton#sendButton:disabled, QPushButton#stopButton:disabled, QPushButton#voiceModelButton:disabled { background: transparent; }
QFrame#voiceModelPanel { background: #202328; border: 1px solid #35393f; border-radius: 14px; }
QTextEdit#messageInput {
    color: #dedee0; background: transparent; border: none; padding: 4px 0 3px 4px;
    font-family: Saira; font-size: 17px; font-weight: 400; selection-background-color: #666666;
}
QTextEdit#messageInput:focus { border: none; }
QTextEdit#messageInput:disabled { color: #777777; background: transparent; }
"""
COMPOSER_STYLE += f'''QComboBox#composerSelector::down-arrow {{
    image: url("{(ASSETS / 'chevron-up.svg').as_posix()}"); width: 10px; height: 6px;
}}
QToolButton#liveVoiceOptions::menu-indicator {{
    image: url("{(ASSETS / 'chevron-down.svg').as_posix()}"); width: 10px; height: 6px;
    subcontrol-origin: padding; subcontrol-position: right center; right: 10px;
}}'''
