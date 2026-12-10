from __future__ import annotations
from app.ui.localization import ui_extra, ui_text, QComboBox, QDialog, QFrame, QLabel, QLineEdit, QMainWindow, QPushButton, QTextEdit, QWidget, QFileDialog, QInputDialog, QMessageBox


import logging
import os
from dataclasses import replace
from pathlib import Path
from threading import Thread
from time import monotonic
from uuid import uuid4

from PySide6.QtCore import (
    QEasingCurve,
    QEvent,
    QPoint,
    QRect,
    QRectF,
    QSize,
    Qt,
    QThread,
    QTimer,
    Signal,
    Slot,
)
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontDatabase,
    QIcon,
    QLinearGradient,
    QPainter,
    QPixmap,
    QRegion,
    QTextCharFormat,
    QTextCursor,
)
from PySide6.QtWidgets import QWidget as QtWidget
from PySide6.QtWidgets import (QApplication, QBoxLayout, QGraphicsBlurEffect, QGraphicsOpacityEffect, QGraphicsPixmapItem, QGraphicsScene, QGridLayout, QHBoxLayout, QMenu, QStackedLayout, QToolButton, QVBoxLayout)

from app.security.host_access import HostReadScope
from app.inference.engine import InferenceUnavailable
from app.inference.attachments import AttachmentError
from app.inference.completion import CompletionText
from app.inference.image_generation import image_intent
from app.ui.approvals import create_inline_approval
from app.ui.questions import QuestionComposer
from app.conversation.context import ContextBudget, estimate_composer_draft
from app.conversation.compaction import trigger_reason
from app.conversation.questions import question_chat_text
from app.ui.operation_review import OperationReviewDialog
from app.ui.backdrop_blur import gaussian_backdrop, uses_smooth_backdrop
from app.ui.chat import ChatView
from app.ui.conversation_history import ConversationHistoryDock, ConversationViewport
from app.ui.context_window import ContextGauge
from app.ui.status import ConversationStatus, StatusDisclosure, progress_sentence
from app.ui.worker import AnswerVisualizationWorker, ConversationWorker, HistoryWorker, ModelSwitchWorker, NewSessionWorker, StatusWorker
from app.ui.skill_picker import SkillPicker
from app.ui.settings_panel import SettingsPanel
from app.ui.inputs import ScrollSafeComboBox
from app.ui.notifications import NotificationManager
from app.runtime.semantic_progress import ProgressPhase, SemanticProgress, attention_event
from app.runtime.skills.activation import SkillActivationError
from app.ui.settings_motion import SettingsIconButton
from app.ui.window_frame import CAPTION_HEIGHT, DEFAULT_WINDOW_SIZE, DragStrip, WindowControls, WindowsFrame
from app.ui.attachments import AttachmentTray
from app.ui.image_viewer import ImageViewer
from app.ui.motion import create_attachment_file_dialog, create_directory_dialog
from app.ui.motion_runtime import (MotionController, MotionParallelAnimationGroup as QParallelAnimationGroup,
                                   MotionPropertyAnimation as QPropertyAnimation,
                                   MotionVariantAnimation as QVariantAnimation)
from app.ui.composer import (
    ComposerDirectory, ComposerFrame, MessageInput, COMPOSER_STYLE, COMPOSER_CONTROL_SIZE, composer_tools, configure_input, configure_send,
    VoiceExitButton, VoiceModelButton, VoiceModelPanel, composer_microphone, composer_selector,
    COMPOSER_WIDTH as _COMPOSER_WIDTH, MESSAGE_COMPOSER_HEIGHT as _COMPOSER_HEIGHT,
)
from app.conversation.attachment_processing import SUPPORTED_FILE_FILTER
from app.ui.reasoning import ReasoningSelector
from app.ui.ptt_shortcut import ptt_shortcut
from app.ui.voice_orb import VoiceOrb
from app.ui.live_caption import LiveCaption
from app.voice.ptt import PushToTalk, State as PttState
from app.voice.models import ENGLISH_PACK, GPT_TRANSCRIBE, LIVE_MODELS
from app.voice.skills import resolve_spoken_skill
from app.settings.personality import PersonalitySettings
from app.settings.response_language import ResponseLanguageSettings
from app.ui.theme_runtime import (ThemeController, apply_theme_style, paint_theme_background,
                                 paint_composer_shadow, set_theme_icon, controller_for, color, theme_color)
from app.ui.themes import ORIGINAL_FALLBACK_COLORS


log = logging.getLogger(__name__)


def shutdown_composition(service, inference):
    """Release the conversation and close any inference it does not own."""
    shutdown = getattr(service, "shutdown", None)
    close = getattr(inference, "close", None)
    inference_released = False
    try:
        if callable(shutdown):
            shutdown()
            inference_released = getattr(service, "inference", None) is inference
    finally:
        if not inference_released and callable(close):
            close()


_ICON_DIRECTORY = Path(__file__).with_name("assets")
_FONT_DIRECTORY = _ICON_DIRECTORY / "fonts"
_TOP_BUTTON_WIDTH = 32
_TOP_BUTTON_HEIGHT = 28
_TOP_ICON_SIZE = 22
_CHAT_TOP_INSET = 44
_COMPOSER_BOTTOM_MARGIN = 42
_COMPOSER_ROW_MARGINS = (18, 10, 16, 10)
_VOICE_DETAIL_HEIGHT = 64
_VOICE_DETAIL_MARGINS = (18, 8, 16, 0)
_VOICE_EXIT_FADE_MS = 240
_DEFAULT_GREETING_TEXT = "Lets Roll."
_GREETING_MAX_LENGTH = 80
_STARTUP_GREETING_HEIGHT = 64
_STARTUP_GREETING_GAP = 24
_STARTUP_TRANSITION_MS = 340
_APPROVAL_TRANSITION_MS = 240
_BOTTOM_GLASS_BLUR_RADIUS = 18.0
_BOTTOM_GLASS_BLUR_PADDING = 80
_BOTTOM_GLASS_TOP_FEATHER = 34
_MIDDLE_PANEL_WIDTH = 1120
_BACKGROUND_TOP_CROP = 68
_FONT_LOADED = False
_UI_FONT_FAMILY = ""


def _normalize_greeting_message(value: object) -> str:
    if not isinstance(value, str):
        return _DEFAULT_GREETING_TEXT
    message = " ".join(value.split())
    if not message:
        return _DEFAULT_GREETING_TEXT
    return message[:_GREETING_MAX_LENGTH]


def _load_ui_font() -> None:
    global _FONT_LOADED, _UI_FONT_FAMILY
    if not _FONT_LOADED:
        _FONT_LOADED = True
        font_path = _FONT_DIRECTORY / "Saira.ttf"
        if font_path.is_file():
            font_id = QFontDatabase.addApplicationFont(str(font_path))
            families = QFontDatabase.applicationFontFamilies(font_id)
            if families:
                _UI_FONT_FAMILY = families[0]
    if _UI_FONT_FAMILY:
        font = QFont(_UI_FONT_FAMILY)
        font.setWeight(QFont.Weight.Normal)
        app = QApplication.instance()
        if app is not None:
            app.setFont(font)


def _apply_ui_font(widget: QWidget) -> None:
    if not _UI_FONT_FAMILY:
        return
    font = widget.font()
    font.setFamily(_UI_FONT_FAMILY)
    font.setWeight(QFont.Weight.Normal)
    widget.setFont(font)


def _apply_greeting_font(widget: QWidget) -> None:
    _apply_ui_font(widget)
    font = widget.font()
    font.setWeight(QFont.Weight.Light)
    widget.setFont(font)


class BottomGlassPane(QWidget):
    """Composer backdrop with live blur when chat is idle."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAutoFillBackground(False)
        self._backdrop_surface = None
        self._chat_view = None
        self._reuse_blur = False
        self._transition_blur = None
        self._reply_active = False
        self._reply_backdrop = None

    def set_backdrop_widgets(self, surface: QWidget, chat_view: ChatView) -> None:
        self._backdrop_surface = surface
        self._chat_view = chat_view

    def backdrop_widgets(self) -> tuple[QWidget | None, ChatView | None]:
        return self._backdrop_surface, self._chat_view

    def set_reply_active(self, active: bool) -> None:
        if active != self._reply_active:
            self._reply_active = active
            self.invalidate_reply_backdrop()

    def invalidate_reply_backdrop(self) -> None:
        self._reply_backdrop = None
        self._transition_blur = None
        self.update()

    def transcript_moved(self, *_):
        if not self._reply_active:
            self.update()

    def reuse_transition_blur(self, enabled: bool) -> None:
        # Reuse the blur only during a short composer/sidebar handoff. Normal
        # scrolling and painting outside that transition stay live.
        self._reuse_blur = enabled
        self._transition_blur = None
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API name
        del event
        backdrop = self._blurred_backdrop()
        if backdrop.isNull():
            return
        painter = QPainter(self)
        painter.drawPixmap(self.rect(), backdrop)
        composer = getattr(self.window(), "composer", None)
        if composer is not None and composer.isVisible() and composer._panel_visible:
            effect = composer.graphicsEffect()
            if isinstance(effect, QGraphicsOpacityEffect):
                painter.setOpacity(effect.opacity())
            rect = QRectF(composer.geometry()).translated(-self.x(), -self.y())
            paint_composer_shadow(self, painter, rect)

    def _blurred_backdrop(self) -> QPixmap:
        surface = self._backdrop_surface
        chat_view = self._chat_view
        if surface is None or chat_view is None or self.width() <= 0 or self.height() <= 0:
            return QPixmap()

        source_in_surface = self.geometry()
        key = (source_in_surface, surface.size(), surface.devicePixelRatioF())
        if self._reply_active and self._reply_backdrop is not None and self._reply_backdrop[0] == key:
            return self._reply_backdrop[1]

        scale = self.devicePixelRatioF() if uses_smooth_backdrop(self) else 1.0
        backdrop = QPixmap(self.size() * scale)
        backdrop.setDevicePixelRatio(scale)
        backdrop.fill(Qt.GlobalColor.transparent)
        chat_content = chat_view.widget()
        if chat_content is None:
            return backdrop

        content_top_left = chat_content.mapTo(surface, QPoint(0, 0))
        content_rect = QRect(content_top_left, chat_content.size())
        overlap = source_in_surface if self._reply_active else source_in_surface.intersected(content_rect)
        if overlap.isEmpty():
            return backdrop

        target_rect = QRect(
            overlap.topLeft() - source_in_surface.topLeft(),
            overlap.size(),
        )
        render_background = getattr(surface, "paint_background_region", None)
        if callable(render_background):
            background_painter = QPainter(backdrop)
            render_background(background_painter, QRectF(target_rect), QRectF(overlap))
            background_painter.end()
        else:
            surface.render(
                backdrop,
                target_rect.topLeft() - overlap.topLeft(),
                QRegion(overlap),
                QWidget.RenderFlag.DrawWindowBackground,
            )

        if self._reply_active:
            backdrop = self._feather_top(backdrop)
            self._reply_backdrop = (key, backdrop)
            return backdrop

        chat_source = QRect(
            overlap.x() - content_rect.x(),
            overlap.y() - content_rect.y(),
            overlap.width(),
            overlap.height(),
        )
        blur_bounds = QRect(QPoint(0, 0), chat_content.size())
        # Composer clearance is empty layout space. Keep enough padding for
        # blur spill, but don't snapshot and blur that growing blank area.
        blur_bounds.setBottom(min(blur_bounds.bottom(),
            chat_content.layout().contentsRect().bottom() + _BOTTOM_GLASS_BLUR_PADDING))
        expanded_source = chat_source.adjusted(
            -_BOTTOM_GLASS_BLUR_PADDING,
            -_BOTTOM_GLASS_BLUR_PADDING,
            _BOTTOM_GLASS_BLUR_PADDING,
            _BOTTOM_GLASS_BLUR_PADDING,
        ).intersected(blur_bounds)
        if not expanded_source.isEmpty():
            if self._reuse_blur:
                # The sidebar moves the column horizontally. Blur the full
                # stable-width strip once, then sample it at the current origin.
                expanded_source.setLeft(0)
                expanded_source.setRight(blur_bounds.right())
            key = (expanded_source, chat_content.width(), chat_content.devicePixelRatioF())
            cached = self._transition_blur
            if cached is not None and cached[0] == key:
                blurred_fragment = cached[1]
            else:
                blurred_fragment = self._soften(chat_content.grab(expanded_source))
                if self._reuse_blur:
                    self._transition_blur = (key, blurred_fragment)
            fragment_offset = chat_source.topLeft() - expanded_source.topLeft()
            text_painter = QPainter(backdrop)
            text_painter.setClipRect(target_rect)
            text_painter.drawPixmap(target_rect.topLeft() - fragment_offset, blurred_fragment)
            text_painter.end()
        return self._feather_top(backdrop)

    @staticmethod
    def _feather_top(pixmap: QPixmap) -> QPixmap:
        if pixmap.isNull():
            return pixmap
        size = pixmap.deviceIndependentSize()
        fade_height = min(_BOTTOM_GLASS_TOP_FEATHER, size.height())
        if fade_height <= 1:
            return pixmap
        mask = QLinearGradient(0, 0, 0, fade_height)
        mask.setColorAt(0.0, QColor(255, 255, 255, 0))
        mask.setColorAt(0.38, QColor(255, 255, 255, 90))
        mask.setColorAt(1.0, QColor(255, 255, 255, 255))
        painter = QPainter(pixmap)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_DestinationIn)
        painter.fillRect(QRectF(0, 0, size.width(), fade_height), mask)
        painter.fillRect(
            QRectF(0, fade_height, size.width(), size.height() - fade_height),
            QColor(255, 255, 255, 255),
        )
        painter.end()
        return pixmap

    def _soften(self, pixmap: QPixmap) -> QPixmap:
        if uses_smooth_backdrop(self):
            return gaussian_backdrop(pixmap, _BOTTOM_GLASS_BLUR_RADIUS)
        if pixmap.isNull():
            return pixmap

        scene = QGraphicsScene()
        scene.setSceneRect(QRectF(pixmap.rect()))

        item = QGraphicsPixmapItem(pixmap)
        blur = QGraphicsBlurEffect()
        blur.setBlurRadius(_BOTTOM_GLASS_BLUR_RADIUS)
        blur.setBlurHints(QGraphicsBlurEffect.BlurHint.QualityHint)
        item.setGraphicsEffect(blur)
        scene.addItem(item)

        softened = QPixmap(pixmap.size())
        softened.fill(Qt.GlobalColor.transparent)
        painter = QPainter(softened)
        scene.render(painter, QRectF(softened.rect()), QRectF(pixmap.rect()))
        painter.end()
        return softened


class ChatSurface(QWidget):
    """Paint the quiet gradient and centered conversation panel."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("mainContent")
        self._background = QPixmap(str(_ICON_DIRECTORY / "o.r.s.i_gui_bck.png"))
        self._background_cache = None
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, not self._background.hasAlphaChannel())

    def refresh_background_opacity(self) -> None:
        controller = controller_for(self)
        background = controller.current.background if controller is not None else {}
        kind = background.get("type")
        if kind == "solid":
            opaque = color(background["color"]).alpha() == 255
        elif kind == "gradient":
            opaque = all(color(value).alpha() == 255 for value in background["colors"])
        elif kind == "image":
            opaque = theme_color(self, "#101214", "surface").alpha() == 255
        else:
            opaque = not self._background.hasAlphaChannel()
        # These surfaces paint their whole background. Prevent Qt from painting
        # the same fullscreen pixels again through every ancestor behind them.
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, opaque)

    def middle_panel_rect(self) -> QRect:
        width = min(_MIDDLE_PANEL_WIDTH, max(0, self.width()))
        x = max(0, (self.width() - width) // 2)
        return QRect(x, 0, width, self.height())

    def paint_background_region(
        self,
        painter: QPainter,
        target: QRectF,
        source: QRectF,
    ) -> None:
        parent = self.parentWidget()
        if isinstance(parent, ChatSurface):
            parent.paint_background_region(painter, target, source.translated(self.pos()))
            return
        if paint_theme_background(self, painter, target, source):
            return

        scale = self.devicePixelRatioF()
        key = (self.size(), scale)
        if self._background_cache is None or self._background_cache[0] != key:
            # Draw once at display resolution so moving child panels sample the same pixels.
            rendered = QPixmap(self.size() * scale)
            rendered.setDevicePixelRatio(scale)
            canvas = QPainter(rendered)
            bounds = QRectF(self.rect())
            if self._background.isNull():
                gradient = QLinearGradient(bounds.topLeft(), bounds.bottomRight())
                for position, value in zip((0.0, 0.5, 1.0), ORIGINAL_FALLBACK_COLORS):
                    gradient.setColorAt(position, QColor(value))
                canvas.fillRect(bounds, gradient)
            else:
                source_y = min(_BACKGROUND_TOP_CROP, max(0, self._background.height() - 1))
                full_background = QRectF(0, source_y, self._background.width(), self._background.height() - source_y)
                canvas.drawPixmap(bounds, self._background, full_background)
            canvas.end()
            self._background_cache = (key, rendered)
        pixels = QRectF(source.x() * scale, source.y() * scale,
                        source.width() * scale, source.height() * scale)
        painter.drawPixmap(target, self._background_cache[1], pixels)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API name
        del event
        painter = QPainter(self)
        self.paint_background_region(painter, QRectF(self.rect()), QRectF(self.rect()))


class MainWindow(QMainWindow):
    approval_requested = Signal(object)
    gui_language_changed = Signal(str)

    def __init__(
        self,
        service,
        hostname: str,
        startup_error: str | None = None,
        inference=None,
        preferences_store=None,
        semantic_progress_enabled=None,
    ):
        super().__init__()
        _load_ui_font()
        del hostname
        self.service = service
        self._semantic_progress_enabled = (os.environ.get("ORSI_ENABLE_SEMANTIC_PROGRESS", "1").lower()
            in {"1", "true", "yes", "on"}) if semantic_progress_enabled is None else semantic_progress_enabled
        self._progress = None
        self._progress_timer = QTimer(self)
        self._progress_timer.setSingleShot(True)
        self._progress_timer.timeout.connect(self._flush_progress)
        self._operation_review_dialog = None
        self.setAcceptDrops(True)
        self.inference = inference
        self.startup_error = startup_error
        self._preferences_store = preferences_store
        self.motion_controller = MotionController(self, preferences_store)
        from app.settings.gui_language import GuiLanguageSettings
        from app.ui.localization import language_runtime
        self.gui_language_settings = GuiLanguageSettings.for_preferences(preferences_store)
        self.language_runtime = language_runtime()
        self._gui_language_unavailable = False
        try:
            prepared = self.language_runtime.prepare(self.gui_language_settings.code)
        except ValueError:
            self._gui_language_unavailable = True
            prepared = self.language_runtime.prepare("en")
        self.language_runtime.apply(prepared)
        self.theme_controller = ThemeController(self, preferences_store)
        self._greeting_message = self._load_greeting_message()
        self._tool_approval_required = self._load_tool_approval_required()
        configure_approval = getattr(service, "set_tool_approval_required", None)
        if callable(configure_approval):
            configure_approval(self._tool_approval_required)
        self.notifications = NotificationManager(self, preferences_store)
        self.thread = None
        self._closing = False
        self._profile_view_stopped = False
        self._close_started = None
        self._close_reported_delay = False
        self._close_worker = None
        self._close_complete = False
        self._shutdown_failed = False
        self._close_timer = QTimer(self, interval=20)
        self._close_timer.timeout.connect(self._advance_close)
        self._visualization_band = None
        self._settings_busy = False
        self._voice_view_active = False
        self._live_selected = False
        self._live_voice = None
        self._voice_draft = ""
        self._ptt_held = None
        self._image_viewer = None
        self._attachment_picker = None
        self._directory_picker = None
        self._pending_image_reply = None
        self._image_request_draft = None
        self._image_in_flight = False
        self._image_stopping = False
        self.worker = None
        self._history_list_thread = None
        self._history_list_worker = None
        self._history_loaded = False
        self._history_refresh_pending = False
        self._history_open_draft = None
        self._pending_new_chat = False
        self._new_chat_transcript = None
        self._new_chat_live_task_id = None
        self._history_notice = None
        self._view_session_id = getattr(getattr(service, "store", None), "session_id", None)
        self._view_directory = None
        self._view_directory_changed = False
        self._view_latest = None
        self._view_paged = False
        self._history_cursor = None
        self._history_rendered_keys = set()
        self._history_oldest_key = None
        self._active_user_message_band = None
        self._approval_panel = None
        self._approval_transition = None
        self._question_panel = None
        self._question_key = None
        self._question_submission = False
        self._question_exit = False
        self._question_context_pending = False
        self.approval_requested.connect(self._show_approval, Qt.ConnectionType.QueuedConnection)
        bind_approval = getattr(service, "set_approval_requester", None)
        if callable(bind_approval):
            bind_approval(self.approval_requested.emit)

        self.setObjectName("mainWindow")
        self.setWindowTitle(ui_text('O.R.S.I'))
        from app.ui.branding import app_icon
        self.setWindowIcon(app_icon())
        self._window_frame = WindowsFrame(self)
        self.setWindowFlags(Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowMinMaxButtonsHint | Qt.WindowType.WindowCloseButtonHint)
        self.resize(*DEFAULT_WINDOW_SIZE)
        self.setMinimumSize(760, 600)

        root = QWidget()
        self._root = root
        root.setObjectName("root")
        root.installEventFilter(self)
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        self.drag_strip = DragStrip(root)
        self.window_controls = WindowControls(self, root)

        self.app_controls = QWidget(root)
        self.app_controls.setObjectName("appControls")
        controls_layout = QHBoxLayout(self.app_controls)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        controls_layout.setSpacing(6)

        self.new_session_button = QPushButton()
        self.new_session_button.setObjectName("topBarButton")
        self.new_session_button.setFixedSize(_TOP_BUTTON_WIDTH, _TOP_BUTTON_HEIGHT)
        set_theme_icon(self.new_session_button, "new_message")
        self.new_session_button.setIconSize(QSize(_TOP_ICON_SIZE, _TOP_ICON_SIZE))
        self.new_session_button.setToolTip(ui_extra('New conversation — keeps this conversation in history'))
        self.new_session_button.setAccessibleName(ui_text('New session'))
        self.new_session_button.setEnabled(service is not None)

        self.settings_button = SettingsIconButton(svg=_ICON_DIRECTORY / "top_settings.svg")
        self.settings_button.setObjectName("topBarButton")
        self.settings_button.setFixedSize(_TOP_BUTTON_WIDTH, _TOP_BUTTON_HEIGHT)
        set_theme_icon(self.settings_button, "settings")
        self.settings_button.setIconSize(QSize(_TOP_ICON_SIZE, _TOP_ICON_SIZE))
        self.settings_button.setToolTip(ui_text('Settings'))
        self.settings_button.setAccessibleName(ui_text('Settings'))

        controls_layout.addWidget(self.new_session_button)
        self.app_controls_separator = QFrame(self.app_controls)
        self.app_controls_separator.setObjectName("appControlsSeparator")
        self.app_controls_separator.setFixedSize(1, 14)
        self.app_controls_separator.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        controls_layout.addWidget(self.app_controls_separator, 0, Qt.AlignmentFlag.AlignVCenter)
        controls_layout.addWidget(self.settings_button)
        self.history_controls_separator = QFrame(self.app_controls)
        self.history_controls_separator.setObjectName("appControlsSeparator")
        self.history_controls_separator.setFixedSize(1, 14)
        self.history_controls_separator.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        controls_layout.addWidget(self.history_controls_separator, 0, Qt.AlignmentFlag.AlignVCenter)
        self.history_button = QPushButton()
        self.history_button.setObjectName("topBarButton")
        self.history_button.setFixedSize(_TOP_BUTTON_WIDTH, _TOP_BUTTON_HEIGHT)
        self.history_button.setCheckable(True)
        self.history_button.setToolTip(ui_extra("Conversation history"))
        self.history_button.setAccessibleName(ui_extra("Conversation history"))
        set_theme_icon(self.history_button, "history")
        self.history_button.setIconSize(QSize(_TOP_ICON_SIZE, _TOP_ICON_SIZE))
        self.history_button.setEnabled(callable(getattr(service, "list_sessions", None)))
        controls_layout.addWidget(self.history_button)
        self.app_controls.setFixedSize(3 * _TOP_BUTTON_WIDTH + 26, _TOP_BUTTON_HEIGHT)
        self._conversation_drafts = {}

        content = ChatSurface()
        self._content = content
        content.installEventFilter(self)
        content_layout = QVBoxLayout(content)
        self._content_layout = content_layout
        content_layout.setContentsMargins(0, _CHAT_TOP_INSET, 0, 0)
        content_layout.setSpacing(0)
        workspace = ChatSurface()
        workspace.setObjectName("conversationWorkspace")
        workspace_layout = QHBoxLayout(workspace)
        workspace_layout.setContentsMargins(0, 0, 0, 0)
        workspace_layout.setSpacing(0)
        self.history_dock = ConversationHistoryDock(workspace, background_surface=workspace)
        self.history_sidebar = self.history_dock.sidebar
        self.theme_controller.changed.connect(self.history_sidebar.invalidate_background)
        self.theme_controller.changed.connect(self.history_dock.finish)
        workspace_layout.addWidget(self.history_dock)
        workspace_layout.addWidget(content, 1)
        root_layout.addWidget(workspace, 1)
        for surface in (workspace, content):
            surface.refresh_background_opacity()
            self.theme_controller.changed.connect(surface.refresh_background_opacity)

        attachment_store = getattr(getattr(service, "store", None), "attachment_store", None)
        self.operation_review_banner = QFrame(content)
        self.operation_review_banner.setObjectName("operationReviewBanner")
        review_layout = QHBoxLayout(self.operation_review_banner)
        review_layout.setContentsMargins(24, 6, 24, 6)
        self.operation_review_label = QLabel(self.operation_review_banner)
        self.operation_review_label.setWordWrap(True)
        self.operation_review_label.setTextFormat(Qt.TextFormat.PlainText)
        review_layout.addWidget(self.operation_review_label, 1)
        self.operation_review_button = QPushButton(ui_text('Review interrupted operations'), self.operation_review_banner)
        self.operation_review_button.clicked.connect(self._show_operation_review)
        review_layout.addWidget(self.operation_review_button)
        apply_theme_style(self.operation_review_banner,
            "QFrame#operationReviewBanner { background: #292d3c; } "
            "QLabel { color: #f0c78b; } "
            "QPushButton { background: #323747; color: #eeeeef; padding: 8px; "
            "border: 1px solid #555b70; border-radius: 6px; } "
            "QPushButton:hover { background: #41485b; } "
            "QPushButton:disabled { color: #8c90a0; }")
        self.operation_review_banner.hide()
        content_layout.addWidget(self.operation_review_banner)
        self.chat = ChatView(attachment_store=attachment_store)
        self.chat.irui_enabled = bool(getattr(getattr(service, "interactive_settings", None), "irui_enabled", False))
        self.chat.semantic_progress_enabled = self._semantic_progress_enabled
        self.chat.image_activated.connect(self._open_image_viewer)
        self.chat.visualization_requested.connect(self._visualize_answer)
        self.chat.set_visualization_available(callable(getattr(service, "visualize_answer", None)))
        self.chat_host = ConversationViewport(self.chat)
        content_layout.addWidget(self.chat_host, 1)
        self.history_dock.set_viewport(self.chat_host)
        self.earlier_messages = QPushButton(ui_extra("Load earlier messages"), content)
        self.earlier_messages.setFlat(True)
        self.earlier_messages.setMaximumHeight(28)
        apply_theme_style(self.earlier_messages, "QPushButton { color: #b1b8c8; background: transparent; border: none; font-size: 14px; }")
        self.earlier_messages.clicked.connect(self._load_earlier_history)
        content_layout.insertWidget(content_layout.indexOf(self.chat_host), self.earlier_messages)
        self.earlier_messages.hide()

        # Settings is a sibling of the chat root, so its controls never inherit blur.
        self.settings_panel = SettingsPanel(self)

        self.model_selector = ScrollSafeComboBox()
        self.model_selector.setObjectName("modelSelector")
        self.model_selector.setFixedHeight(38)
        if inference is None:
            self.model_selector.addItem(ui_text('Local'), "local")
            self.model_selector.setEnabled(False)
        else:
            for mode in inference.available_modes:
                label = ui_text("Local")
                if mode == "cloud":
                    label = ui_text("Cloud · {provider}", provider=inference.cloud_provider_name)
                self.model_selector.addItem(label, mode)
            self._sync_inference_selector()
            self.model_selector.currentIndexChanged.connect(self._select_inference_mode)

        self.local_model_label = QLabel(ui_text('Local Model'))
        self.local_model_label.setObjectName("settingsLabel")
        self.local_model_selector = ScrollSafeComboBox()
        self.local_model_selector.setObjectName("modelSelector")
        self.local_model_selector.setAccessibleName(ui_text('Local model'))
        self.local_model_selector.setFixedHeight(38)
        self.local_model_selector.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.local_model_selector.setMinimumContentsLength(20)
        catalog = getattr(inference, "model_catalog", None)
        for model in getattr(catalog, "models", ()):
            label = f"Experimental · {model.name}" if model.text_only else model.name
            self.local_model_selector.addItem(label, model.id)
            self.local_model_selector.setItemData(
                self.local_model_selector.count() - 1,
                f"{model.path.name}\n{model.compatibility_note}",
                Qt.ItemDataRole.ToolTipRole,
            )
        if self.local_model_selector.count() == 0:
            self.local_model_selector.addItem(ui_text('No supported local models found'), None)
        self.local_model_details = QLabel()
        self.local_model_details.setObjectName("settingsLabel")
        self.local_model_details.setWordWrap(True)
        self.local_model_details.setMinimumHeight(36)
        self.local_model_selector.currentIndexChanged.connect(self._select_local_model)

        self.cloud_model_label = QLabel(ui_text('Cloud Model'))
        self.cloud_model_label.setObjectName("settingsLabel")
        self.cloud_model_selector = ScrollSafeComboBox()
        self.cloud_model_selector.setObjectName("modelSelector")
        self.cloud_model_selector.setAccessibleName(ui_text('Cloud model'))
        self.cloud_model_selector.setFixedHeight(38)
        cloud_catalog = getattr(inference, "cloud_model_catalog", None)
        from app.settings.model_capabilities import model_label
        for profile in getattr(cloud_catalog, "profiles", ()):
            label = model_label(profile.id)
            self.cloud_model_selector.addItem(label, profile.id)
        self.cloud_model_details = QLabel()
        self.cloud_model_details.setObjectName("settingsLabel")
        self.cloud_model_details.setWordWrap(True)
        self.cloud_model_selector.currentIndexChanged.connect(self._select_cloud_model)

        self.greeting_input = QLineEdit()
        self.greeting_input.setObjectName("greetingInput")
        self.greeting_input.setFixedHeight(38)
        self.greeting_input.setMaxLength(_GREETING_MAX_LENGTH)
        self.greeting_input.setText(self._greeting_message)

        self.activity = ConversationStatus(
            self._ready_status() if not startup_error else "Model unavailable"
        )
        self.settings_panel.populate(self)
        self._sync_local_model_selector()
        self._sync_cloud_model_selector()
        self.settings_panel.hide()

        self.bottom_glass = BottomGlassPane(content)
        self.bottom_glass.setObjectName("bottomGlass")
        self.bottom_glass.set_backdrop_widgets(content, self.chat)
        self.history_dock.motion_changed.connect(self.bottom_glass.reuse_transition_blur)
        self.chat.thinking_changed.connect(self.bottom_glass.set_reply_active)
        self.theme_controller.changed.connect(self.bottom_glass.invalidate_reply_backdrop)

        self.startup_greeting = QLabel(self._greeting_message, content)
        self.startup_greeting.setObjectName("startupGreeting")
        self.startup_greeting.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.startup_greeting.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.startup_greeting_opacity = QGraphicsOpacityEffect(self.startup_greeting)
        self.startup_greeting_opacity.setOpacity(1.0)
        self.startup_greeting.setGraphicsEffect(self.startup_greeting_opacity)

        self.composer = ComposerFrame(content)
        self.composer.setObjectName("composer")
        self.composer.setFixedHeight(_COMPOSER_HEIGHT)
        self.composer.installEventFilter(self)
        self._voice_exit_fade = QVariantAnimation(self)
        self._voice_exit_fade.setDuration(_VOICE_EXIT_FADE_MS)
        self._voice_exit_fade.setStartValue(0.0)
        self._voice_exit_fade.setEndValue(1.0)
        self._voice_exit_fade.setEasingCurve(QEasingCurve.Type.InOutCubic)
        self._voice_exit_fade.valueChanged.connect(self._set_voice_exit_opacity)
        self._voice_exit_fade.finished.connect(lambda: self._set_voice_exit_opacity(None))
        self._composer_stack = QStackedLayout(self.composer)
        self._composer_stack.setContentsMargins(0, 0, 0, 0)
        self._message_composer = QWidget(self.composer)
        self._message_composer.setObjectName("messageComposer")
        self._composer_stack.addWidget(self._message_composer)
        message_layout = QVBoxLayout(self._message_composer)
        message_layout.setContentsMargins(0, 0, 0, 0)
        message_layout.setSpacing(0)
        self.questions_back = QPushButton(ui_text('Back to questions'), self._message_composer)
        self.questions_back.setFixedHeight(28)
        self.questions_back.hide()
        self.questions_back.clicked.connect(self._show_questions)
        message_layout.addWidget(self.questions_back)
        store = getattr(getattr(service, "store", None), "attachment_store", None)
        self.attachment_tray = AttachmentTray(store, lambda: getattr(self.inference, "mode", "local"), self._message_composer,
            conversation_id=self._attachment_conversation_id)
        message_layout.addWidget(self.attachment_tray)
        self.attachment_hint = QLabel(self._message_composer)
        self._source_selection_notice = False
        self.attachment_hint.setObjectName("attachmentHint")
        self.attachment_hint.setTextFormat(Qt.TextFormat.PlainText)
        self.attachment_hint.setFixedHeight(26)
        self.attachment_hint.hide()
        message_layout.addWidget(self.attachment_hint)
        self._composer_row = composer_row = QWidget(self._message_composer)
        composer_row.setFixedHeight(_COMPOSER_HEIGHT)
        message_layout.addWidget(composer_row)
        composer_layout = QVBoxLayout(composer_row)
        composer_layout.setContentsMargins(*_COMPOSER_ROW_MARGINS)
        composer_layout.setSpacing(6)

        self.composer_tools, self.add_placeholder, self.folder_placeholder = composer_tools(self._message_composer)

        self.input = MessageInput()
        configure_input(self.input)

        self.action_slot = QWidget()
        self.action_slot.setObjectName("composerActionSlot")
        self.action_slot.setFixedSize(COMPOSER_CONTROL_SIZE, COMPOSER_CONTROL_SIZE)

        self.send = QPushButton(self.action_slot)
        configure_send(self.send)

        self.stop = QPushButton(self.action_slot)
        self.stop.setObjectName("stopButton")
        self.stop.setFixedSize(COMPOSER_CONTROL_SIZE, COMPOSER_CONTROL_SIZE)
        set_theme_icon(self.stop, "stop")
        self.stop.setIconSize(QSize(14, 14))
        self.stop.setToolTip(ui_text('Stop'))
        self.stop.setAccessibleName(ui_text('Stop'))
        self.stop.setEnabled(False)
        self.stop.hide()
        self.voice_exit = VoiceExitButton(self.action_slot)
        self.voice_exit.clicked.connect(self._close_voice_view)
        self.voice_exit.hide()

        self._voice_row = QWidget(self._message_composer)
        self._voice_controls = QGridLayout(self._voice_row)
        self._voice_controls.setContentsMargins(0, 0, 0, 0)
        self._voice_controls.setHorizontalSpacing(10)
        self._voice_controls.setColumnStretch(2, 1)
        self._voice_tools_layout = QHBoxLayout()
        self._voice_tools_layout.setSpacing(6)
        self._voice_tools_layout.addStretch()
        self._voice_controls.addLayout(self._voice_tools_layout, 0, 0)
        self.voice_orb = VoiceOrb(self._voice_row)
        self._voice_controls.addWidget(self.voice_orb, 0, 1)
        self._voice_row.setFixedHeight(self.voice_orb.height())
        self._voice_actions = QHBoxLayout()
        self._voice_actions.setSpacing(self._voice_controls.horizontalSpacing())
        self._voice_model_button = VoiceModelButton(self._voice_row)
        self._voice_model_button.clicked.connect(self._toggle_voice_model_panel)
        self._voice_actions.addWidget(self._voice_model_button, 0, Qt.AlignmentFlag.AlignVCenter)
        self._live_actions = QToolButton(self._voice_row)
        self._live_actions.setObjectName("liveVoiceOptions")
        self._live_actions.setFixedHeight(COMPOSER_CONTROL_SIZE)
        self._live_actions.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self._live_menu = QMenu(self._live_actions)
        self._live_task_menus = []
        self._live_menu.aboutToShow.connect(self._populate_live_menu)
        self._live_actions.setMenu(self._live_menu)
        self._live_actions.hide()
        self._voice_actions.addWidget(self._live_actions, 0, Qt.AlignmentFlag.AlignVCenter)
        self._voice_actions.addStretch(1)
        self._voice_controls.addLayout(self._voice_actions, 0, 2)
        message_layout.insertWidget(message_layout.indexOf(composer_row), self._voice_row)
        self._voice_row.hide()
        self._voice_model_panel = VoiceModelPanel(content, self._voice_model_button, self._voice_row)

        input_layout = QHBoxLayout()
        input_layout.setContentsMargins(0, 0, 0, 0)
        input_layout.setSpacing(6)
        transcript_layout = QGridLayout()
        transcript_layout.addWidget(self.input, 0, 0)
        self._voice_hint = QLabel(composer_row)
        self._voice_hint.setObjectName("voiceHint")
        self._voice_hint.setTextFormat(Qt.TextFormat.PlainText)
        self._voice_hint.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
        self._voice_hint.setWordWrap(True)
        self._voice_hint.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._voice_hint_opacity = QGraphicsOpacityEffect(self._voice_hint)
        self._voice_hint_opacity.setOpacity(1.0)
        self._voice_hint.setGraphicsEffect(self._voice_hint_opacity)
        self._voice_hint_fade = QPropertyAnimation(self._voice_hint_opacity, b"opacity", self._voice_hint)
        self._voice_hint_fade.setDuration(240)
        self._voice_hint_fade.setEasingCurve(QEasingCurve.Type.InOutCubic)
        self._voice_hint_fade.setStartValue(1.0)
        self._voice_hint_fade.setEndValue(0.0)
        self._voice_hint_fade.finished.connect(self._voice_hint.hide)
        self._voice_hint.hide()
        transcript_layout.addWidget(self._voice_hint, 0, 0)
        self._live_caption = LiveCaption(composer_row)
        self._live_caption.visibility_changed.connect(self._refresh_live_voice)
        transcript_layout.addWidget(self._live_caption, 0, 0)
        input_layout.addLayout(transcript_layout, 1)
        composer_layout.addLayout(input_layout, 1)
        self._composer_toolbar = toolbar = QHBoxLayout()
        toolbar.setContentsMargins(0, 0, 0, 0)
        toolbar.setSpacing(6)
        self.microphone_placeholder = composer_microphone(composer_row)
        self.microphone_placeholder.setEnabled(self._voice_available())
        self.microphone_placeholder.setToolTip("Enter voice mode")
        self.microphone_placeholder.setAccessibleName("Enter voice mode")
        self.microphone_placeholder.clicked.connect(self._toggle_voice)
        self._ptt = PushToTalk(self, self._submit_transcript, recognizer_factory=self._voice_recognizer)
        self._ptt.changed.connect(self._update_voice_transcript)
        self._ptt.input_level.connect(self.voice_orb.set_input_level)
        self._ptt.input_level.connect(self._fade_voice_hint_on_speech)
        self.voice_settings_page.changed.connect(self._reload_voice_preferences)
        self.composer_model_selector = composer_selector(composer_row, "Model", 190)
        self.composer_model_selector.setToolTip(ui_text('Model for your next message'))
        self.composer_model_selector.view().setMinimumWidth(300)
        self.reasoning_selector = ReasoningSelector(composer_row)
        toolbar.addWidget(self.composer_tools, 0, Qt.AlignmentFlag.AlignVCenter)
        self.directory_badge = ComposerDirectory(composer_row)
        toolbar.addWidget(self.directory_badge, 1, Qt.AlignmentFlag.AlignVCenter)
        self.directory_badge.hide()
        toolbar.addStretch(1)
        self.voice_status = QLabel(composer_row)
        self.voice_status.setTextFormat(Qt.TextFormat.PlainText)
        self.voice_status.hide()
        toolbar.addWidget(self.voice_status)
        toolbar.addWidget(self.composer_model_selector, 0, Qt.AlignmentFlag.AlignVCenter)
        toolbar.addWidget(self.reasoning_selector, 0, Qt.AlignmentFlag.AlignVCenter)
        toolbar.addWidget(self.microphone_placeholder, 0, Qt.AlignmentFlag.AlignVCenter)
        self.context_window = ContextGauge(composer_row)
        self.theme_controller.changed.connect(self.context_window.update)
        toolbar.addWidget(self.context_window, 0, Qt.AlignmentFlag.AlignVCenter)
        toolbar.addWidget(self.action_slot, 0, Qt.AlignmentFlag.AlignVCenter)
        composer_layout.addLayout(toolbar)
        self.composer_model_selector.currentIndexChanged.connect(self._select_composer_model)
        self.reasoning_selector.effort_selected.connect(self._select_composer_reasoning)
        self._sync_composer_models()
        self.skill_picker = SkillPicker(self.input, self.composer,
                                        getattr(service, "skill_registry", None),
                                        input_layout=input_layout, send_button=self.send)

        self.setCentralWidget(root)
        apply_theme_style(self, _STYLE)
        _apply_ui_font(self.input)
        self.send.clicked.connect(self.submit)
        QApplication.instance().applicationStateChanged.connect(self._voice_application_state)
        self.stop.clicked.connect(self.cancel_current_task)
        self.new_session_button.clicked.connect(self.create_new_session)
        self.settings_button.clicked.connect(self._toggle_settings)
        self.history_button.toggled.connect(self._toggle_history)
        self.history_sidebar.dismissed.connect(lambda: self.history_button.setChecked(False))
        self.history_sidebar.selected.connect(self._open_conversation)
        self.input.submit_requested.connect(self.submit)
        self._context_base = None
        self._context_draft_timer = QTimer(self)
        self._context_draft_timer.setSingleShot(True)
        self._context_draft_timer.setInterval(150)
        self._context_draft_timer.timeout.connect(self._refresh_context_draft)
        self.input.textChanged.connect(self._schedule_context_draft)
        self.input.textChanged.connect(self._clear_source_selection_notice)
        self.attachment_tray.changed.connect(self._schedule_context_draft)
        self.add_placeholder.clicked.connect(self._pick_attachments)
        self.folder_placeholder.setToolTip(ui_text('Choose working folder'))
        self.folder_placeholder.setAccessibleName(ui_text('Choose working folder'))
        self.folder_placeholder.clicked.connect(self._pick_directory)
        self.directory_badge.clear_requested.connect(lambda: self._select_directory(None))
        self.add_placeholder.setEnabled(store is not None)
        self.input.attachments_requested.connect(self.attachment_tray.add_mime)
        self.attachment_tray.changed.connect(self._refresh_attachment_composer)
        self.attachment_tray.notice.connect(self._attachment_notice)
        self.attachment_tray.idle.connect(self._attachment_idle)
        self.chat.verticalScrollBar().valueChanged.connect(self.bottom_glass.transcript_moved)
        self.chat.verticalScrollBar().rangeChanged.connect(self.bottom_glass.transcript_moved)
        self._greeting_save_timer = QTimer(self)
        self._greeting_save_timer.setSingleShot(True)
        self._greeting_save_timer.timeout.connect(self._save_greeting_message)
        self.greeting_input.textChanged.connect(self._greeting_text_changed)
        self.greeting_input.editingFinished.connect(self._finish_greeting_edit)
        self._intro_active = not startup_error and not self._agent_error()
        self._intro_transition = None
        _apply_greeting_font(self.startup_greeting)
        visible_history = getattr(getattr(service, "store", None), "visible_messages", None)
        if callable(visible_history):
            self._render_conversation()
            if self.chat._messages:
                self._intro_active = False
        self._refresh_directory_composer()
        self._update_context_window()
        self._position_overlays()
        if startup_error:
            self.chat.add_message("Agent", startup_error, True)
        elif self._agent_error():
            self.chat.add_message("Agent", self._agent_error(), True)
        self._refresh_operation_review()
        self._sync_question_form()
        self.theme_controller.apply_tree(self)
        self.chat.refresh_theme()
        for surface in (workspace, content):
            surface.refresh_background_opacity()

        if getattr(service, "pending_task", None) is not None:
            QTimer.singleShot(0, self, self._resume_checkpoint_task)

    def _resume_checkpoint_task(self):
        if (self.thread is not None or self._settings_busy or getattr(self, "_closing", False)
                or self.input.toPlainText().strip() or getattr(self.service, "pending_task", None) is None):
            return
        if self.inference is not None and self.inference.mode == "cloud" and not self._ensure_cloud_ready():
            return
        self._leave_intro_mode()
        self._set_busy(True)
        self._start_conversation_worker(ConversationWorker(self.service, "", resume_task=True,
            narrative_enabled=self._semantic_progress_enabled))

    def _voice_available(self):
        return getattr(self.service, "voice_settings", None) is not None and not self.startup_error

    def _toggle_voice(self):
        if self._voice_view_active:
            self._close_voice_view()
        else:
            self._open_voice()

    def _open_voice(self):
        if (self._voice_view_active or not self._voice_available() or self.thread is not None
                or self._settings_busy or self._approval_panel is not None or getattr(self, "_closing", False)):
            return
        self._voice_view_active = True
        self.chat.set_user_messages_visible(False)
        self._voice_exit_fade.stop()
        self._set_voice_exit_opacity(None)
        self._voice_draft = self.input.toPlainText()
        self._voice_placeholder = self.input.placeholderText()
        self.input.setPlaceholderText("")
        self._voice_text_option = self.input.document().defaultTextOption()
        voice_text = self.input.document().defaultTextOption()
        voice_text.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self.input.document().setDefaultTextOption(voice_text)
        self.input.setReadOnly(True)
        self._composer_row.setFixedHeight(_VOICE_DETAIL_HEIGHT)
        self._composer_row.layout().setContentsMargins(*_VOICE_DETAIL_MARGINS)
        self._voice_tools_layout.addWidget(self.composer_tools, 0, Qt.AlignmentFlag.AlignVCenter)
        self._voice_actions.insertWidget(0, self.action_slot, 0, Qt.AlignmentFlag.AlignVCenter)
        self._voice_actions.insertWidget(self._voice_actions.indexOf(self._voice_model_button) + 1,
                                         self.context_window, 0, Qt.AlignmentFlag.AlignVCenter)
        self.context_window.show()
        for selector in (self.composer_model_selector, self.reasoning_selector):
            self._voice_model_panel.layout().addWidget(selector)
            selector.show()
        self._voice_row.show()
        self.composer_tools.show()
        self.action_slot.show()
        self._sync_composer_models()
        self.voice_exit.show()
        self.microphone_placeholder.hide()
        self.send.hide()
        self.questions_back.hide()
        self.skill_picker.popup.hide()
        self._composer_stack.setCurrentWidget(self._message_composer)
        self.composer.setProperty("questions", False)
        self._animate_composer_height(self._message_composer_height(), animated=False)
        self._leave_intro_mode()
        self.input.setFocus()
        QApplication.instance().installEventFilter(self)
        self._reload_voice_preferences()
        self._schedule_context_draft()

    def _fit_voice_controls(self, target):
        center_x = self._content.mapFrom(self, self.rect().center()).x() - target.x()
        gap = self._voice_controls.horizontalSpacing()
        left = center_x - self.voice_orb.rect().center().x() - gap
        self._voice_controls.setColumnMinimumWidth(0, left)
        tools = self.composer_tools.layout()
        tools_width = 2 * COMPOSER_CONTROL_SIZE + tools.spacing()
        tools_inline = left >= tools_width
        tools.setDirection(QBoxLayout.Direction.LeftToRight if tools_inline else QBoxLayout.Direction.TopToBottom)
        self.composer_tools.setFixedHeight(tools.sizeHint().height())
        # Leave room for the folder name when History narrows the space left of the circle.
        badge_width = self.directory_badge.minimumSizeHint().width() + 24
        self._place_directory_badge(beside_voice_tools=left >= tools_width + self._voice_tools_layout.spacing() + badge_width)

    def _toggle_voice_model_panel(self):
        if self._voice_model_panel.isVisible():
            self._voice_model_panel.hide()
            self.input.setFocus()
        elif self._showing_voice_controls() and self._voice_model_button.isEnabled():
            self._cancel_voice_capture()
            self._voice_model_panel.reveal()
            self.composer_model_selector.setFocus()

    def _place_directory_badge(self, *, beside_voice_tools):
        if beside_voice_tools:
            layout, position = self._voice_tools_layout, 1
        else:
            layout = self._composer_toolbar
            position = layout.indexOf(self.composer_tools) + 1
        if layout.indexOf(self.directory_badge) < 0:
            visible = not self.directory_badge.isHidden()
            layout.insertWidget(position, self.directory_badge, 1, Qt.AlignmentFlag.AlignVCenter)
            self.directory_badge.setVisible(visible)

    def _voice_recognizer(self, model):
        if model == GPT_TRANSCRIBE:
            from app.security.confidentiality import bind_recipient, capture_recipient
            from app.voice.gpt_transcribe import GptTranscribeRecognizer
            cloud = getattr(self.inference, "cloud", None)
            transcribe = getattr(cloud, "transcribe_voice", None)
            self._transcription_recipient = capture_recipient(cloud)
            if not self._voice_cloud_ready or not callable(transcribe):
                return GptTranscribeRecognizer(None)
            recipient = self._transcription_recipient

            def transcribe_recording(wav, *, cancellation=None):
                with bind_recipient(recipient):
                    return transcribe(wav, cancellation=cancellation)

            return GptTranscribeRecognizer(transcribe_recording)
        self._transcription_recipient = None
        from app.voice.recognizer import VoskRecognizer
        return VoskRecognizer(model)

    def _reload_voice_preferences(self):
        if self._voice_view_active:
            self._ptt_held = None
            prefs = self.service.voice_settings.current
            from app.security.confidentiality import restricted_local
            if restricted_local() and (prefs.model in LIVE_MODELS or prefs.model == GPT_TRANSCRIBE):
                prefs = prefs.model_copy(update={"model": ENGLISH_PACK})
            self._ptt_key, self._ptt_label = ptt_shortcut(prefs.push_to_talk_shortcut)
            if prefs.model in LIVE_MODELS:
                self._start_live_voice(prefs)
                return
            self._leave_live_voice()
            self._voice_cloud_ready = False
            if prefs.model == GPT_TRANSCRIBE and callable(
                getattr(getattr(self.inference, "cloud", None), "transcribe_voice", None)
            ):
                self._ptt.disable()
                self._update_voice_transcript(PttState.LOADING, "")
                self._voice_cloud_ready = self._ensure_cloud_ready()
            if self._voice_view_active and not getattr(self, "_closing", False):
                self._ptt.enable(prefs)

    def _live_backend(self):
        cloud = getattr(self.inference, "cloud", None)
        if getattr(self.inference, "mode", None) == "cloud" and callable(getattr(cloud, "open_live_voice", None)):
            return cloud
        return None

    def _start_live_voice(self, prefs):
        if getattr(self, "_closing", False) or not self._voice_view_active:
            return
        self._ptt.disable()
        self._live_selected = True
        if self._live_voice is None:
            from app.ui.live_voice import LiveVoiceController
            self._live_voice = LiveVoiceController(self)
            self._live_voice.changed.connect(self._refresh_live_voice)
            self._live_voice.caption.connect(self._live_caption.append_fragment)
            self._live_voice.activity_level.connect(self.voice_orb.set_input_level)
            self._live_voice.dispatch.connect(self._run_live_voice_task)
            self._live_voice.stop_agent.connect(self._stop_live_agent)
        live = self._live_voice
        backend = self._live_backend()
        self.input.clear()
        self._live_caption.reset()
        if backend is None:
            live.unavailable("Select OpenAI Cloud to use Live, or choose push-to-talk.")
        elif not self._ensure_cloud_ready():
            live.unavailable("Connect an OpenAI account to use Live, or choose push-to-talk.")
        elif self._voice_view_active and not getattr(self, "_closing", False):
            live.start(backend, prefs, personality=self.service.personality_settings.current,
                       language_code=self.service.response_language_settings.current_code)

    def _leave_live_voice(self):
        self._live_selected = False
        self._live_actions.hide()
        self._live_caption.reset()
        if self._live_voice is not None:
            self._live_voice.stop(immediate=getattr(self, "_closing", False))

    def _refresh_live_voice(self):
        if not self._voice_view_active or not self._live_selected or self._live_voice is None:
            return
        live = self._live_voice
        pending = live.tasks.pending()
        recent = live.tasks.recent()
        actions_label = f"Tasks ({len(pending)})" if pending else "Voice options"
        if recent and not pending:
            actions_label = f"Task · {recent[-1].state}"
        self._live_actions.setText(actions_label)
        self._live_actions.show()
        self._voice_hint_fade.stop()
        self._voice_hint_opacity.setOpacity(1.0)
        status = live.status
        if status and self._live_caption.property("listening"):
            self._live_caption.reset()
        else:
            self._live_caption.set_listening(not status and live.connected and not live.speaking)
        self._voice_hint.setText(status)
        caption_visible = not self._live_caption.isHidden()
        self._voice_hint.setVisible(bool(status) and not caption_visible)
        self.voice_status.setText(status)
        self.voice_status.setVisible(bool(status) and caption_visible)
        self._voice_row.setToolTip(status)
        self.input.setAccessibleDescription(status or ("OpenAI Live connected" if live.connected else ""))

    def _populate_live_menu(self):
        menu = self._live_menu
        menu.clear()
        for item in self._live_task_menus:
            item.deleteLater()
        self._live_task_menus.clear()
        live = self._live_voice
        if live.transport is None:
            menu.addAction("Reconnect Live", lambda: self._start_live_voice(self.service.voice_settings.current))
        else:
            menu.addAction("Disconnect Live", self._close_voice_view)
        menu.addAction("Use push-to-talk", self._use_live_ptt_fallback)
        for task in live.tasks.pending():
            request = task.request[:36] + ("…" if len(task.request) > 36 else "")
            item = QMenu(f"{task.label} · {request}", menu)
            self._live_task_menus.append(item)
            menu.addMenu(item)
            item.addAction("Stop task", lambda checked=False, task_id=task.id: live.cancel(task_id))
            item.addAction("Revise task…", lambda checked=False, task_id=task.id: self._revise_live_task(task_id))
        for task in reversed(live.tasks.recent()):
            if not live.can_readback(task.id):
                menu.addAction(task.label).setEnabled(False)
            else:
                item = QMenu(task.label, menu)
                self._live_task_menus.append(item)
                menu.addMenu(item)
                label = ("Review excerpt for spoken readback…" if self._tool_approval_required
                         else "Send excerpt to OpenAI Live")
                item.addAction(label,
                    lambda checked=False, task_id=task.id: self._approve_live_readback(task_id))

    def _approve_live_readback(self, task_id):
        preview = self._live_voice.readback_preview(task_id)
        if preview is None:
            return
        if self._tool_approval_required:
            dialog = QMessageBox(self)
            dialog.setWindowTitle("Send excerpt to OpenAI Live?")
            dialog.setTextFormat(Qt.TextFormat.PlainText)
            dialog.setText("OpenAI Live will receive and speak this exact excerpt.\n\n" + preview[2])
            send = dialog.addButton("Send this excerpt", QMessageBox.ButtonRole.AcceptRole)
            cancel = dialog.addButton(QMessageBox.StandardButton.Cancel)
            dialog.setDefaultButton(cancel)
            dialog.exec()
            if dialog.clickedButton() is not send:
                return
        if not self._live_voice.send_approved_readback(preview):
            self._attachment_notice("Live changed before the excerpt was sent. Review the task again.")

    def _use_live_ptt_fallback(self):
        self._leave_live_voice()
        self._ptt.enable(self.service.voice_settings.current.model_copy(update={"model": ENGLISH_PACK}))

    def _revise_live_task(self, task_id):
        live = self._live_voice
        task = live.tasks.tasks.get(task_id)
        if task is None or not task.request:
            return
        live.unavailable("Live microphone disconnected while editing. Reconnect when ready.")
        request, accepted = QInputDialog.getMultiLineText(self, "Revise voice task",
            "Enter the updated request. Running work must stop before the revision can run. Earlier changes may remain.", task.request)
        if accepted and not live.revise(task_id, request):
            self._attachment_notice("The revision could not be queued. Check the current task and try again.")

    def _run_live_voice_task(self):
        backend = self._live_backend()
        if (self.thread is not None or self._settings_busy or self._approval_panel is not None
                or getattr(self, "_closing", False) or backend is None):
            return
        live = self._live_voice
        task = live.begin_task()
        if task is None:
            return
        worker_model = getattr(backend, "active_model", None)
        if self.submit(transcript=task.request, live_task_id=task.id):
            live.handoff(task, worker_model)
        else:
            live.settle(task.id, None, error=True)
            QTimer.singleShot(0, self, live.pump)

    def _stop_live_agent(self, task_id):
        if getattr(self.worker, "voice_task_id", None) == task_id:
            self.worker.voice_cancellation.cancel("The response was stopped.")
            self._cancel_worker_task()
        elif self._new_chat_live_task_id == task_id:
            from app.agent.contracts import AgentRunStatus
            self._live_voice.settle(task_id, AgentRunStatus.CANCELLED)

    def _voice_application_state(self, state):
        if state != Qt.ApplicationState.ApplicationActive:
            self._cancel_voice_capture()
        if (state == Qt.ApplicationState.ApplicationSuspended and self._live_selected
                and self._live_voice.transport is not None):
            self._live_voice.unavailable("Live disconnected while the system was suspended. Reconnect to keep talking.")

    def _cancel_voice_capture(self):
        self._ptt_held = None
        if self._voice_view_active:
            self._ptt.cancel()

    def _close_voice_view(self):
        if not self._voice_view_active:
            return
        self._voice_view_active = False
        self._leave_live_voice()
        self._voice_model_panel.hide()
        if self._ptt_held is not None:
            self.input.cancelled_ptt_key = self._ptt_held
        self._ptt_held = None
        QApplication.instance().removeEventFilter(self)
        self._ptt.disable()
        self.input.setReadOnly(False)
        self._composer_row.setFixedHeight(_COMPOSER_HEIGHT)
        self._composer_row.layout().setContentsMargins(*_COMPOSER_ROW_MARGINS)
        self.input.document().setDefaultTextOption(self._voice_text_option)
        self.input.setPlaceholderText(self._voice_placeholder)
        self.input.setToolTip("")
        self.input.setAccessibleDescription("")
        self.input.setPlainText(self._voice_draft)
        self._voice_draft = ""
        self.composer_tools.layout().setDirection(QBoxLayout.Direction.LeftToRight)
        self.composer_tools.setFixedHeight(COMPOSER_CONTROL_SIZE)
        self._composer_toolbar.insertWidget(0, self.composer_tools, 0, Qt.AlignmentFlag.AlignVCenter)
        self._place_directory_badge(beside_voice_tools=False)
        for selector in (self.composer_model_selector, self.reasoning_selector):
            self._composer_toolbar.insertWidget(self._composer_toolbar.indexOf(self.microphone_placeholder),
                                                selector, 0, Qt.AlignmentFlag.AlignVCenter)
            selector.show()
        self._composer_toolbar.addWidget(self.context_window, 0, Qt.AlignmentFlag.AlignVCenter)
        self._composer_toolbar.addWidget(self.action_slot, 0, Qt.AlignmentFlag.AlignVCenter)
        self.composer_tools.show()
        self.action_slot.show()
        self._voice_row.hide()
        self._voice_hint_fade.stop()
        self._voice_hint.hide()
        self.voice_status.hide()
        self.voice_exit.hide()
        self.microphone_placeholder.show()
        self.context_window.show()
        self.send.setVisible(self.thread is None)
        if self._approval_panel is None:
            self._animate_composer_height(self._message_composer_height(), animated=False)
            if self._question_panel is not None:
                self._show_questions()
        if self.isVisible() and not self._closing and not self.motion_controller.reduced_motion:
            self._set_voice_exit_opacity(0.0)
            self._voice_exit_fade.start()
        self.chat.set_user_messages_visible(True)
        self.input.setFocus()

    def _set_voice_exit_opacity(self, opacity: float | None) -> None:
        for widget in (self.composer, *self.chat.user_message_bands()):
            effect = widget.graphicsEffect()
            # The question composer already has its own reveal animation.
            if opacity is None or (widget is self.composer and self._questions_visible()):
                if effect is not None:
                    widget.setGraphicsEffect(None)
                continue
            if effect is not None:
                effect.setOpacity(opacity)
            elif opacity == 0.0:
                effect = QGraphicsOpacityEffect(widget)
                effect.setOpacity(opacity)
                widget.setGraphicsEffect(effect)
        if self.theme_controller.current.paper_shadow is not None:
            self.bottom_glass.update()

    def _refresh_voice_hint(self, busy):
        if self._live_selected:
            self._refresh_live_voice()
            return
        show = not busy and not self._ptt.transcript
        if show and self._ptt.state is PttState.RECORDING:
            return  # Keep the ready hint until the microphone hears speech.
        self._voice_hint_fade.stop()
        self._voice_hint_opacity.setOpacity(1.0)
        self._voice_hint.setVisible(show)

    def _fade_voice_hint_on_speech(self, level):
        if (level >= 0.1 and self._voice_hint.isVisible()
                and self._voice_hint_fade.state() != QPropertyAnimation.State.Running):
            self._voice_hint_fade.start()

    def _update_voice_transcript(self, state, transcript):
        if not self._voice_view_active or self._live_selected:
            return
        if state is not PttState.RECORDING:
            self.voice_orb.reset_input_level()
        ready = f"Ready - Hold {self._ptt_label} to talk"
        prompt = {
            PttState.LOADING: "Connecting",
            PttState.IDLE: ready,
            PttState.RECORDING: "Listening…",
            PttState.FINALIZING: "Transcribing…",
            PttState.SUBMITTING: "Sending…",
            PttState.CANCELLED: "Recording cancelled",
            PttState.ERROR: self._ptt.error,
        }[state]
        if state is PttState.IDLE and self._ptt.error:
            prompt = self._ptt.error + " " + prompt
        self._voice_hint.setText(ready if state is PttState.RECORDING else prompt)
        self._refresh_voice_hint(busy=not self.stop.isHidden())
        self.voice_status.setText("Could not send" if state is PttState.ERROR else prompt)
        self.voice_status.setVisible(bool(transcript))
        self._voice_row.setToolTip(prompt)
        self.input.setToolTip(prompt)
        self.input.setAccessibleDescription(prompt)
        self.input.blockSignals(True)
        try:
            self.input.clear()
            if transcript:
                cursor = self.input.textCursor()
                style = QTextCharFormat()
                if state in (PttState.RECORDING, PttState.FINALIZING):
                    style.setForeground(theme_color(self, "#a2a8ba", "muted"))
                cursor.insertText(transcript, style)
                self.input.moveCursor(QTextCursor.MoveOperation.End)
        finally:
            self.input.blockSignals(False)
        self._schedule_context_draft()

    def _submit_transcript(self, transcript):
        from app.security.confidentiality import capture_recipient
        recipient = getattr(self, "_transcription_recipient", None)
        if recipient is not None and recipient != capture_recipient(recipient[0]):
            self._attachment_notice("The OpenAI connection changed. Reopen voice to record again.")
            return False
        return bool(self.submit(transcript=transcript))

    def _voice_key_event(self, watched, event):
        if not self._voice_view_active:
            return False
        kind = event.type()
        if watched is self and kind in (QEvent.Type.WindowDeactivate, QEvent.Type.Hide):
            self._cancel_voice_capture()
        panel = self._voice_model_panel
        if kind == QEvent.Type.MouseButtonPress:
            if (panel.isVisible() and isinstance(watched, QtWidget) and QtWidget.window(watched) is self
                    and watched not in (panel, self._voice_model_button) and not panel.isAncestorOf(watched)):
                panel.hide()
            return False
        if kind not in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease, QEvent.Type.ShortcutOverride):
            return False
        if (not isinstance(watched, QtWidget) or QtWidget.window(watched) is not self
                or self.settings_panel.isVisible() or QApplication.activeModalWidget() is not None
                or QApplication.activePopupWidget() is not None or self._composer_stack.currentWidget() is not self._message_composer):
            return False
        key = event.key()
        if panel.isVisible():
            if key == Qt.Key.Key_Escape and kind == QEvent.Type.KeyPress:
                panel.hide()
                self.input.setFocus()
                event.accept()
                return True
            return False
        if self._live_selected:
            if key == Qt.Key.Key_Escape and kind == QEvent.Type.KeyPress:
                self._close_voice_view()
                return True
            return False
        held = self._ptt_held
        if watched is self._voice_model_button and held is None:
            return False
        if key == Qt.Key.Key_Escape and self._ptt.state in (PttState.RECORDING, PttState.FINALIZING):
            if kind == QEvent.Type.KeyPress:
                self._cancel_voice_capture()
            event.accept()
            return True
        if kind == QEvent.Type.KeyRelease:
            if held is None or key != held:
                return False
            if not event.isAutoRepeat():
                self._ptt_held = None
                self._ptt.release()
        else:
            if event.keyCombination() != self._ptt_key and key != held:
                return False
            if (kind == QEvent.Type.KeyPress and held is None and not event.isAutoRepeat()
                    and self.thread is None and not self._settings_busy and not getattr(self, "_closing", False)):
                self._ptt_held = key
                self._ptt.press()
        event.accept()
        return True

    def _render_conversation(self, messages=None, *, prepend=False, message_start=None):
        values = self.service.store.visible_messages() if messages is None else messages
        pairs = [(message, (self._view_session_id, message_start + index) if message_start is not None
            else (message.timestamp, message.turn_id, message.role)) for index, message in enumerate(values)]
        for message, key in reversed(pairs) if prepend else pairs:
            if prepend and key in self._history_rendered_keys:
                continue
            value = CompletionText(message.content, message.completion,
                tuple(message.completion_history) if message.completion_history else None, office_failure=message.office_failure,
                interactive_response=getattr(message, "interactive_response", None),
                generated_files=getattr(message, "generated_files", ()),
                interactive_issue=getattr(message, "interactive_issue", None))
            if message.role == "assistant":
                value = question_chat_text(value, getattr(message, "question_batch", None))
            if not value and not getattr(message, "generated_images", ()) and not getattr(message, "attachments", ()):
                continue
            self.chat.add_message("User" if message.role == "user" else "Agent", value, message.stopped,
                skill_name=getattr(message, "skill_name", None), attachments=getattr(message, "attachments", ()),
                images=getattr(message, "generated_images", ()),
                message_key=(message.timestamp, message.turn_id), sent_at=message.timestamp, prepend=prepend)
            self._history_rendered_keys.add(key)
            if prepend or self._history_oldest_key is None:
                self._history_oldest_key = key

    def _refresh_operation_review(self, *, busy=False):
        if getattr(self, "_closing", False):
            self.operation_review_banner.hide()
            return
        getter = getattr(self.service, "operation_review", None)
        try:
            snapshot = getter() if callable(getter) else None
        except Exception:
            log.warning("Operation review could not be refreshed.")
            self.operation_review_label.setText(ui_text('Operation review is unavailable. Restart O.R.S.I before making changes.'))
            self.operation_review_banner.show()
            self.operation_review_button.setEnabled(False)
            return
        required = snapshot is not None and snapshot.required
        self.operation_review_banner.setVisible(required)
        self.operation_review_button.setEnabled(required and not busy and self.thread is None
            and not self._settings_busy and not getattr(self, "_closing", False))
        if required:
            count = len(snapshot.operations)
            summary = (ui_text("1 interrupted operation needs") if count == 1 else
                       ui_text("{count} interrupted operations need", count=count))
            self.operation_review_label.setText(
                ui_text('An operation could not be saved safely. Restart O.R.S.I before reviewing it.')
                if snapshot.restart_required else
                ui_text('{value_0} review before further changes. Chat and read-only checks remain available.', value_0=summary))

    def _show_operation_review(self):
        if self.thread is not None or self._settings_busy or self._operation_review_dialog is not None:
            return
        try:
            snapshot = self.service.operation_review()
        except Exception:
            self._refresh_operation_review()
            return
        if not snapshot.required:
            self._refresh_operation_review()
            return
        dialog = OperationReviewDialog(self, self.service, snapshot)
        self._operation_review_dialog = dialog

        def finished():
            self._operation_review_dialog = None
            dialog.deleteLater()
            self._refresh_operation_review()

        dialog.finished.connect(finished)
        dialog.open()

    def bind_profile(self, session):
        self._profile_session = session
        unregister = session.register(stop=self._stop_profile_view, drain=self._drain_profile_view,
                                      clear=self._clear_profile_view)
        self.destroyed.connect(unregister)

    def _stop_profile_view(self):
        if QThread.currentThread() != QWidget.thread(self):
            raise RuntimeError("Close the personal profile on the interface thread.")
        self._closing = True
        self._profile_view_stopped = True
        self._context_draft_timer.stop()
        self._context_base = None
        self.context_window.clear()
        self._close_voice_view()
        if self._live_voice is not None:
            self._live_voice.reset_chat()
        self.voice_settings_page.revoke()
        self._ptt.shutdown()
        self.history_dock.set_open(False, animated=False)
        if self._history_list_worker is not None:
            self._history_list_worker.cancel()
        if isinstance(self.worker, HistoryWorker):
            self.worker.cancel()
        self.api_models_panel.revoke()
        self.hide()
        self.setEnabled(False)
        self.skill_settings_page.revoke_profile()
        self._greeting_save_timer.stop()
        self.attachment_tray.shutdown()
        for dialog in (self._attachment_picker, self._directory_picker, self._image_viewer, self._approval_panel):
            if dialog is not None:
                dialog.reject()
        for dialog in self.findChildren(QDialog):
            dialog.reject()

    def _drain_profile_view(self):
        self._ptt.drain()
        for thread in (self.thread, self._history_list_thread, self.attachment_tray.thread, self.skill_settings_page.thread):
            if thread is not None and thread.isRunning():
                thread.quit()
                if not thread.wait(30000):
                    raise RuntimeError("Profile work is still stopping.")

    def _clear_profile_view(self):
        self._close_voice_view()
        self._pending_new_chat = False
        self._new_chat_transcript = None
        self._new_chat_live_task_id = None
        self.image_generation_toggle.blockSignals(True)
        self.image_generation_toggle.setChecked(False)
        self.image_generation_toggle.blockSignals(False)
        self.image_generation_toggle.setEnabled(False)
        self.history_dock.set_open(False, animated=False)
        if self._history_list_worker is not None:
            self._history_list_worker.cancel()
        self._history_open_draft = None
        self._history_notice = None
        self._view_session_id = self._view_latest = self._view_directory = self._history_cursor = None
        self._history_loaded = False
        self._view_paged = self._view_directory_changed = False
        self._history_rendered_keys.clear()
        self._history_oldest_key = None
        self.earlier_messages.hide()
        self.history_sidebar.clear()
        self.history_button.setChecked(False)
        self.history_button.setEnabled(False)
        self._conversation_drafts.clear()
        self.api_models_panel.revoke()
        self.cloud_model_selector.blockSignals(True)
        self.composer_model_selector.blockSignals(True)
        self.cloud_model_selector.clear()
        self.composer_model_selector.clear()
        self._clear_question_form()
        self.operation_review_label.clear()
        self.operation_review_banner.hide()
        self._preferences_store = None
        self.chat.clear_messages()
        self.input.clear()
        self.greeting_input.clear()
        self.directory_badge.set_directory(None)
        self.directory_badge.hide()
        self.personality_selector.blockSignals(True)
        self.personality_selector.setCurrentIndex(-1)
        self.personality_selector.blockSignals(False)
        self.personality_selector.setEnabled(False)
        self.personality_hint.clear()
        self.response_language_selector.blockSignals(True)
        self.response_language_selector.setCurrentIndex(-1)
        self.response_language_selector.blockSignals(False)
        self.response_language_selector.setEnabled(False)
        self.response_language_hint.clear()
        self.gui_language_settings.close()
        self.gui_language_selector.setCurrentIndex(-1)
        self.gui_language_selector.setEnabled(False)
        self.gui_language_hint.clear()
        self.startup_greeting.clear()
        self._greeting_message = ""
        self._image_request_draft = None
        self._greeting_save_timer.stop()
        self.skill_settings_page.prepared = None
        self.skill_settings_page.source.clear()
        self.skill_settings_page.installed.clear()
        self.settings_panel.hide()
        self.notifications.shutdown()
        self.notification_sound.shutdown()
        self.theme_controller.clear()
        self.motion_controller.release()
        self.theme_selector.clear()
        self.font_selector.clear()
        self.font_selector.setEnabled(False)
        self.settings_panel.font_controls.status.clear()
        self.settings_panel.theme_controls.status.clear()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API name
        super().resizeEvent(event)
        if getattr(self, "_question_panel", None) is not None and self._questions_visible():
            if self._question_exit and self._approval_transition is not None:
                self._approval_transition.setCurrentTime(self._approval_transition.duration())
            else:
                self._animate_composer_height(self._question_height(), animated=False)
        self._position_overlays()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._window_frame.configure()

    def nativeEvent(self, event_type, message):  # noqa: N802
        frame = getattr(self, "_window_frame", None)
        if frame is not None:
            handled, result = frame.handle(message)
            if handled:
                return True, result
        return super().nativeEvent(event_type, message)

    def changeEvent(self, event) -> None:  # noqa: N802
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowStateChange and hasattr(self, "window_controls"):
            self.window_controls.refresh()
            if self.isMinimized():
                self._cancel_voice_capture()

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API name
        if self._voice_key_event(watched, event):
            return True
        if watched is getattr(self, "composer", None) and event.type() in {
            QEvent.Type.Move, QEvent.Type.Resize, QEvent.Type.Show, QEvent.Type.Hide,
        } and self.theme_controller.current.paper_shadow is not None:
            # The sibling pane paints beyond the composer's dirty rectangle.
            # Refresh it when the composer moves so old shadows cannot survive
            # between animation frames or after the transition has settled.
            self.bottom_glass.update()
        if watched in {
            getattr(self, "_root", None),
            getattr(self, "_content", None),
        } and event.type() == QEvent.Type.Resize:
            self._position_overlays()
        return super().eventFilter(watched, event)

    def _sync_personality_selector(self, *, busy=None):
        settings = getattr(self.service, "personality_settings", None)
        available = isinstance(settings, PersonalitySettings)
        selected = "original"
        if available:
            try:
                selected = settings.current_id
            except Exception:
                available = False
        self.personality_selector.blockSignals(True)
        self.personality_selector.setCurrentIndex(self.personality_selector.findData(selected))
        self.personality_selector.blockSignals(False)
        if busy is None:
            busy = self.thread is not None or self._settings_busy
        self.personality_selector.setEnabled(bool(available and not busy and not settings.load_error
                                                  and not getattr(self, "_closing", False)))
        self.personality_hint.setText(
            ui_text('Saved personality could not be loaded. Original is active; your saved preference is preserved.')
            if available and settings.load_error else
            " · ".join(filter(None, (
                settings.current.name + (" " + settings.current.version if settings.current.version else ""),
                settings.current.description))) if available else "")
        self.personality_hint.setVisible(bool(available and settings.load_error))
        self.personality_selector.setToolTip(
            self.personality_hint.text() or self.personality_selector.accessibleDescription())

    def _select_personality(self, index):
        requested = self.personality_selector.itemData(index)
        if self.thread is not None or self._settings_busy or self.service is None or not requested:
            self._sync_personality_selector()
            return
        try:
            self.service.select_personality(requested)
        except Exception:
            self.chat.add_message("Agent", ui_text('Could not change personality. Your previous choice is still active.'), True)
        self._sync_personality_selector()

        self._update_context_window()

    def _sync_response_language_selector(self, *, busy=None):
        settings = getattr(self.service, "response_language_settings", None)
        available = isinstance(settings, ResponseLanguageSettings)
        selected = "auto"
        if available:
            try:
                selected = settings.current_code
            except Exception:
                available = False
        self.response_language_selector.blockSignals(True)
        self.response_language_selector.setCurrentIndex(self.response_language_selector.findData(selected))
        self.response_language_selector.blockSignals(False)
        if busy is None:
            busy = self._settings_busy or self.thread is not None
        self.response_language_selector.setEnabled(bool(available and not busy and not settings.load_error
                                                        and not getattr(self, "_closing", False)))
        self.response_language_hint.setText(
            ui_text('Saved response language could not be loaded. Auto is active; your saved preference is preserved.')
            if available and settings.load_error else "")
        self.response_language_hint.setVisible(bool(self.response_language_hint.text()))

    def _sync_gui_language_selector(self):
        settings = self.gui_language_settings
        self.gui_language_selector.blockSignals(True)
        self.gui_language_selector.setCurrentIndex(self.gui_language_selector.findData(settings.code))
        self.gui_language_selector.blockSignals(False)
        self.gui_language_selector.setEnabled(not settings.closed and not settings.load_error)
        if settings.load_error:
            self.gui_language_hint.setText(ui_text("Saved GUI language could not be loaded. English is active; your saved preference is preserved."))
        elif self._gui_language_unavailable:
            self.gui_language_hint.setText(ui_text("The saved GUI translation is unavailable. English is active; your saved preference is preserved."))

    def _select_gui_language(self, index):
        if getattr(self, "_closing", False) or getattr(self, "_profile_locked", False):
            return
        code = self.gui_language_selector.itemData(index)
        prepared = None
        try:
            prepared = self.language_runtime.prepare(code)
            self.gui_language_settings.select(code)
        except (OSError, ValueError, TypeError):
            if prepared is not None and prepared[1] is not None:
                prepared[1].deleteLater()
            self.gui_language_hint.setText(ui_text("Could not change GUI language. Your previous choice is still active."))
            self._sync_gui_language_selector()
            return
        self._gui_language_unavailable = False
        self.language_runtime.apply(prepared)
        self.gui_language_hint.clear()
        self._sync_gui_language_selector()
        self.gui_language_changed.emit(code)

    def _select_response_language(self, index):
        requested = self.response_language_selector.itemData(index)
        if self.thread is not None or self._settings_busy or self.service is None or not isinstance(requested, str):
            self._sync_response_language_selector()
            return
        try:
            self.service.select_response_language(requested)
        except (OSError, ValueError, RuntimeError):
            self.chat.add_message("Agent", ui_text('Could not change response language. Your previous choice is still active.'), True)
        self._sync_response_language_selector()
        self._update_context_window()

    def _load_tool_approval_required(self) -> bool:
        try:
            payload = self._preferences_store.load({}) if self._preferences_store is not None else {}
            value = payload.get("tool_approval_required", True) if isinstance(payload, dict) else True
            return value if type(value) is bool else True
        except Exception:
            log.warning("Tool approval preferences could not be loaded.")
            return True

    def _set_tool_approval_required(self, required: bool) -> None:
        configure = getattr(self.service, "set_tool_approval_required", None)
        if callable(configure):
            configure(required)
        self._tool_approval_required = required
        if self.thread is None:
            self.activity.set_activity(self._ready_status())
        if self._preferences_store is not None:
            try:
                payload = self._preferences_store.load({})
                if not isinstance(payload, dict):
                    raise ValueError("Invalid UI preferences")
                payload["tool_approval_required"] = required
                self._preferences_store.save(payload)
            except Exception:
                # Preserve unreadable preferences instead of replacing user settings.
                log.warning("Tool approval preferences could not be saved.")

    def _load_greeting_message(self) -> str:
        store = self._preferences_store
        if store is None:
            return _DEFAULT_GREETING_TEXT
        try:
            payload = store.load({})
        except Exception:
            log.warning("UI preferences could not be loaded.", exc_info=True)
            return _DEFAULT_GREETING_TEXT
        if not isinstance(payload, dict):
            return _DEFAULT_GREETING_TEXT
        return _normalize_greeting_message(payload.get("greeting_message"))

    def _save_greeting_message(self) -> None:
        store = self._preferences_store
        if store is None:
            return
        try:
            payload = store.load({})
        except Exception:
            log.warning("UI preferences could not be loaded before saving.", exc_info=True)
            payload = {}
        if not isinstance(payload, dict):
            payload = {}
        payload["greeting_message"] = self._greeting_message
        try:
            store.save(payload)
        except Exception:
            log.warning("UI preferences could not be saved.", exc_info=True)

    def _greeting_text_changed(self, text: str) -> None:
        self._greeting_message = _normalize_greeting_message(text)
        self.startup_greeting.setText(self._greeting_message)
        if self._preferences_store is not None:
            self._greeting_save_timer.start(450)

    def _finish_greeting_edit(self) -> None:
        normalized = _normalize_greeting_message(self.greeting_input.text())
        if self.greeting_input.text() != normalized:
            self.greeting_input.setText(normalized)
        self._greeting_message = normalized
        self.startup_greeting.setText(normalized)
        if self._greeting_save_timer.isActive():
            self._greeting_save_timer.stop()
        self._save_greeting_message()

    def _position_overlays(self) -> None:
        if not hasattr(self, "composer"):
            return
        target = self._position_composer()
        self._position_startup_greeting(target)
        self.bottom_glass.raise_()
        self.startup_greeting.raise_()
        self.composer.raise_()
        if self._voice_model_panel.isVisible():
            self._voice_model_panel.reposition()
            self._voice_model_panel.raise_()
        self.skill_picker.reposition()
        self.drag_strip.setGeometry(7, 7,
            max(0, self._root.width() - self.window_controls.width() - 16), CAPTION_HEIGHT - 7)
        self.drag_strip.raise_()
        self.app_controls.move(8, 8)
        self.app_controls.raise_()
        self.window_controls.move(self._root.width() - self.window_controls.width() - 8, 8)
        self.window_controls.raise_()
        self.settings_panel.fit_to_parent()
        if self.settings_panel.isVisible():
            self.settings_panel.raise_()
        login = getattr(self, "login_panel", None)
        if login is not None:
            login.fit_to_parent()
            login.raise_()

    def _showing_voice_controls(self):
        return self._voice_view_active and self._composer_stack.currentWidget() is self._message_composer

    def _position_bottom_glass(self, target: QRect) -> None:
        top = target.y()
        if self._showing_voice_controls():
            top += (target.height() - self._voice_row.height() - self._composer_row.height()
                    - _BOTTOM_GLASS_TOP_FEATHER)
        top = max(0, top)
        self.bottom_glass.setGeometry(0, top, self._content.width(), self._content.height() - top)
    def _position_composer(self) -> QRect:
        content = self.composer.parentWidget()
        target = self._composer_target_geometry()
        voice = self._showing_voice_controls()
        self.composer.set_panel_visible(not voice)
        if voice:
            self._fit_voice_controls(target)
        else:
            self._voice_model_panel.hide()
        clearance = content.height() - target.y() if voice else target.height() + _COMPOSER_BOTTOM_MARGIN
        self.chat.set_composer_clearance(clearance + 18)
        self._position_bottom_glass(target)
        if self._intro_transition is None:
            self.composer.setGeometry(target)
        return target


    def _composer_target_geometry(self) -> QRect:
        content = self.composer.parentWidget()
        height = self.composer.height()
        bottom_y = max(16, content.height() - _COMPOSER_BOTTOM_MARGIN - height)
        if self._showing_voice_controls():
            center_x = content.mapFrom(self, self.rect().center()).x()
            width = min(_COMPOSER_WIDTH, content.width())
            x = max(0, min(center_x - width // 2, content.width() - width))
            return QRect(x, bottom_y, width, height)
        width = min(_COMPOSER_WIDTH, max(320, content.width() - 32))
        x = max(16, (content.width() - width) // 2)
        if self._intro_active or getattr(self, "_profile_locked", False):
            y = max(24, (content.height() - height) // 2)
        else:
            y = bottom_y
        return QRect(x, y, width, height)

    def _position_startup_greeting(self, composer_geometry: QRect) -> None:
        content = self.composer.parentWidget()
        width = min(760, max(320, content.width() - 64))
        x = max(16, (content.width() - width) // 2)
        y = max(24, composer_geometry.y() - _STARTUP_GREETING_GAP - _STARTUP_GREETING_HEIGHT)
        self.startup_greeting.setGeometry(x, y, width, _STARTUP_GREETING_HEIGHT)
        self.startup_greeting.setVisible(self._intro_active or self._intro_transition is not None)

    def _leave_intro_mode(self) -> None:
        if not self._intro_active:
            return
        if self._intro_transition is not None:
            self._intro_transition.stop()
            self._intro_transition.deleteLater()
            self._intro_transition = None
        self._intro_active = False
        target = self._composer_target_geometry()
        self._position_startup_greeting(self.composer.geometry())
        self.startup_greeting.show()
        self._position_bottom_glass(target)

        group = QParallelAnimationGroup(self)
        geometry = QPropertyAnimation(self.composer, b"geometry", group)
        geometry.setDuration(_STARTUP_TRANSITION_MS)
        geometry.setStartValue(self.composer.geometry())
        geometry.setEndValue(target)
        geometry.setEasingCurve(QEasingCurve.Type.InOutCubic)
        group.addAnimation(geometry)

        opacity = QPropertyAnimation(self.startup_greeting_opacity, b"opacity", group)
        opacity.setDuration(max(180, _STARTUP_TRANSITION_MS - 70))
        opacity.setStartValue(self.startup_greeting_opacity.opacity())
        opacity.setEndValue(0.0)
        opacity.setEasingCurve(QEasingCurve.Type.OutCubic)
        group.addAnimation(opacity)

        def finish() -> None:
            self._intro_transition = None
            self.composer.setGeometry(self._composer_target_geometry())
            self.startup_greeting.hide()
            self.startup_greeting_opacity.setOpacity(0.0)
            group.deleteLater()

        group.finished.connect(finish)
        self._intro_transition = group
        group.start()

    def _activate_intro_mode(self) -> None:
        self._close_voice_view()
        self._animate_composer_height(_COMPOSER_HEIGHT, animated=False)
        if self._intro_transition is not None:
            self._intro_transition.stop()
            self._intro_transition.deleteLater()
            self._intro_transition = None
        self._intro_active = True
        target = self._composer_target_geometry()
        self._position_startup_greeting(target)
        self.startup_greeting.show()
        self.startup_greeting.raise_()
        self.composer.raise_()
        if not self.isVisible():
            self.startup_greeting_opacity.setOpacity(1.0)
            self._position_overlays()
            return

        self._position_bottom_glass(target)
        group = QParallelAnimationGroup(self)
        geometry = QPropertyAnimation(self.composer, b"geometry", group)
        geometry.setDuration(_STARTUP_TRANSITION_MS)
        geometry.setStartValue(self.composer.geometry())
        geometry.setEndValue(target)
        geometry.setEasingCurve(QEasingCurve.Type.InOutCubic)
        group.addAnimation(geometry)

        opacity = QPropertyAnimation(self.startup_greeting_opacity, b"opacity", group)
        opacity.setDuration(_STARTUP_TRANSITION_MS)
        opacity.setStartValue(0.0)
        opacity.setEndValue(1.0)
        opacity.setEasingCurve(QEasingCurve.Type.OutCubic)
        group.addAnimation(opacity)

        def finish() -> None:
            self._intro_transition = None
            self.composer.setGeometry(self._composer_target_geometry())
            self._position_startup_greeting(self.composer.geometry())
            self.startup_greeting_opacity.setOpacity(1.0)
            group.deleteLater()

        self.startup_greeting_opacity.setOpacity(0.0)
        group.finished.connect(finish)
        self._intro_transition = group
        group.start()

    @Slot()
    def _toggle_settings(self) -> None:
        login = getattr(self, "login_panel", None)
        if login is not None:
            login.show()
            login.raise_()
            login.focus_password()
            return
        visible = not self.settings_panel.isVisible()
        if visible and self._live_selected:
            self._close_voice_view()
        self.settings_panel.setVisible(visible)
        if visible:
            self._voice_model_panel.hide()
            self.settings_button.pulse(180.0)
            self.settings_panel.raise_()
            self.settings_panel.navigation[self.settings_panel.pages.currentIndex()].setFocus()

    def _manage_skills(self) -> None:
        self.settings_panel.show_section("Skills")
        self.settings_panel.show()
        self.settings_panel.raise_()

    def _settings_worker_busy(self, busy):
        if busy:
            self._cancel_voice_capture()
        self._settings_busy = busy
        available = not busy and self.thread is None and not getattr(self, "_closing", False)
        self.earlier_messages.setEnabled(available)
        self.chat.set_visualization_available(available and not self._browsing_history
            and callable(getattr(self.service, "visualize_answer", None)))
        self.send.setEnabled(available)
        self.input.setEnabled(available)
        if self._question_panel is not None:
            self._question_panel.setEnabled(available)
            self._question_panel.refresh()
        self.questions_back.setEnabled(available)
        self.new_session_button.setEnabled(available and self.service is not None)
        self.history_sidebar.list.setEnabled(available)
        self._set_directory_editable(available)
        self._refresh_operation_review(busy=busy)
        self.model_selector.setEnabled(available and self.inference is not None)
        self._sync_personality_selector(busy=not available)
        self._sync_response_language_selector(busy=not available)
        self._sync_local_model_selector()
        self._sync_cloud_model_selector()

    def _settings_worker_idle(self):
        if getattr(self, "_closing", False):
            QTimer.singleShot(0, self.close)

    def _set_directory_editable(self, available):
        enabled = available and callable(getattr(self.service, "select_directory", None))
        self.folder_placeholder.setEnabled(enabled)
        self.directory_badge.clear_button.setEnabled(enabled)

    def _refresh_directory_composer(self):
        directory = self._view_directory if self._browsing_history else getattr(self.service, "selected_directory", None)
        self.directory_badge.set_directory(directory)
        self.directory_badge.setVisible(directory is not None)
        self._set_directory_editable(self.thread is None and not self._settings_busy)

    def _select_directory(self, directory):
        self._cancel_voice_capture()
        if self.thread is not None or self._settings_busy or getattr(self, "_closing", False):
            return
        displayed = self._view_directory if self._browsing_history else self.service.selected_directory
        if directory == displayed:
            return
        draft = self._voice_draft if self._voice_view_active else self.input.toPlainText()
        if (self.attachment_tray.count or self.attachment_tray.is_processing
                or draft.strip() and not self._pending_new_chat):
            self._attachment_notice("Send or clear the draft before changing workspaces.")
            return
        try:
            if directory is not None:
                directory = directory.resolve(strict=True)
                if not directory.is_dir():
                    raise ValueError("Choose an existing folder.")
            if self._pending_new_chat:
                self._close_voice_view()
                if self._live_voice is not None:
                    self._live_voice.reset_chat()
                self._view_directory = directory
            elif self._browsing_history:
                settings = getattr(self.service, "workspace_switch_settings", None)
                if getattr(settings, "keep_chat_on_workspace_change", False):
                    self._view_directory = directory
                    self._view_directory_changed = True
                    self._refresh_after_workspace_switch(deferred=True)
                else:
                    self.service.new_session(preserve_history=True, directory=directory)
                    self._show_new_scope(keep_ptt=True)
            else:
                previous_session = self.service.store.session_id
                previous_directory = self.service.selected_directory
                self.service.select_directory(directory)
                if previous_session != self.service.store.session_id:
                    self._show_new_scope(keep_ptt=True)
                elif previous_directory != self.service.selected_directory:
                    self._refresh_after_workspace_switch()
        except (OSError, ValueError, RuntimeError) as exc:
            self._attachment_notice(str(exc))
            return
        self._refresh_directory_composer()
        self._update_context_window()
        self.input.setFocus()

    def _refresh_after_workspace_switch(self, *, deferred=False):
        if self._live_selected:
            self._close_voice_view()
        if self._live_voice is not None:
            self._live_voice.reset_chat()
        self._clear_question_form()
        self.skill_picker.clear_selection()
        self._refresh_attachment_composer()
        if deferred:
         return

        if self._view_paged:
         self._view_directory = self.service.selected_directory
         self._view_latest = None
         self._history_cursor = self.service.store.history_cursor_before(self._history_oldest_key)
         self.earlier_messages.setVisible(self._history_cursor is not None)
    def _pick_directory(self):
        if (self.thread is not None or self._settings_busy
                or getattr(self, "_closing", False)):
            return
        if self._directory_picker is not None:
            self._directory_picker.raise_()
            return
        self._cancel_voice_capture()
        dialog = create_directory_dialog(self, getattr(self.service, "selected_directory", None))
        self._directory_picker = dialog

        def finished(result):
            self._directory_picker = None
            if result == QFileDialog.DialogCode.Accepted and not getattr(self, "_closing", False):
                paths = dialog.selectedFiles()
                if paths:
                    self._select_directory(Path(paths[0]))
            dialog.deleteLater()

        dialog.finished.connect(finished)
        dialog.open()

    def _attachment_conversation_id(self):
        if self._pending_new_chat:
            return self._new_chat_id
        return self._view_session_id or getattr(getattr(self.service, "store", None), "session_id", None)

    def _pick_attachments(self):
        if self.thread is not None or self.attachment_tray.store is None:
            return
        self._cancel_voice_capture()
        if self._attachment_picker is not None:
            self._attachment_picker.raise_()
            return
        dialog = create_attachment_file_dialog(self, cloud=getattr(self.inference, "mode", "local") == "cloud",
                                               name_filter=SUPPORTED_FILE_FILTER)
        manager = getattr(self, "_profile_manager", None)
        if manager is not None and manager.guidance():
            dialog.setWindowTitle(ui_text('Import a copy into profile · Recommended'))
            dialog.setLabelText(QFileDialog.DialogLabel.Accept, ui_text('Import into profile'))
            dialog.setLabelText(QFileDialog.DialogLabel.FileName,
                ui_text('Your saved copy is encrypted while locked. External originals remain unchanged.'))
        self._attachment_picker = dialog

        def finished(result):
            self._attachment_picker = None
            if result == QFileDialog.DialogCode.Accepted and not getattr(self, "_closing", False):
                self.attachment_tray.add_paths(dialog.selectedFiles())
            dialog.deleteLater()

        dialog.finished.connect(finished)
        dialog.open()

    def _open_image_viewer(self, references, index):
        if getattr(self, "_closing", False):
            return
        if self._image_viewer is not None:
            self._image_viewer.raise_()
            return
        viewer = ImageViewer(self.attachment_tray.store, references, index,
                             cloud=getattr(self.inference, "mode", "local") == "cloud", parent=self)
        self._image_viewer = viewer
        viewer.set_reply_available(self.thread is None and self.service is not None)
        viewer.reply_requested.connect(self._reply_from_image_viewer)
        viewer.finished.connect(self._image_viewer_closed)
        viewer.show()

    def _image_viewer_closed(self, *_):
        # Closing during preparation cancels automatic submission. The staged
        # prompt remains in the main composer for an explicit manual retry.
        self._pending_image_reply = None
        self._image_viewer = None

    def _reply_from_image_viewer(self, references, prompt):
        viewer = self._image_viewer
        if viewer is None or getattr(self, "_closing", False):
            return
        if self.thread is not None or self.attachment_tray.is_processing:
            viewer.status.setText(ui_text('Wait for the current operation to finish.'))
            return
        if self.input.toPlainText().strip() or self.attachment_tray.count:
            viewer.status.setText(ui_text('Your main composer has a draft. Close this viewer to finish it, or clear it before sending.'))
            return
        viewer.set_preparing()
        self._pending_image_reply = viewer
        self._close_voice_view()
        self.input.setPlainText(prompt)
        self.attachment_tray.add_references(references)
        if not self.attachment_tray.is_processing:
            self._attachment_idle()

    def _message_composer_height(self):
        return (self._composer_row.height() + (76 if self.attachment_tray.count else 0)
                + (26 if not self.attachment_hint.isHidden() else 0)
                + (self._voice_row.height() if self._voice_view_active else 0)
                + (28 if not self.questions_back.isHidden() else 0))

    def _refresh_attachment_composer(self):
        if not self.attachment_tray.count:
            self.attachment_hint.hide()
        height = self._message_composer_height()
        if self._approval_panel is None and not self._questions_visible() and self.composer.height() != height:
            self._animate_composer_height(height, animated=False)

    def _attachment_notice(self, text, *, source_selection=False):
        self._source_selection_notice = source_selection
        self.attachment_hint.setToolTip(text)
        self.attachment_hint.setText(self.attachment_hint.fontMetrics().elidedText(
            text, Qt.TextElideMode.ElideRight, max(150, self.composer.width() - 44)))
        self.attachment_hint.show()
        if self._approval_panel is None and not self._questions_visible():
            self._animate_composer_height(self._message_composer_height(), animated=False)

    def _clear_source_selection_notice(self):
        if self._source_selection_notice:
            self._source_selection_notice = False
            self.attachment_hint.hide()
            self._refresh_attachment_composer()

    def _attachment_idle(self):
        if getattr(self, "_closing", False):
            self.close()
            return
        viewer = self._pending_image_reply
        if viewer is not None:
            self._pending_image_reply = None
            # The established send path handles model support, API readiness,
            # admission, draft recovery and manual skill selection.
            viewer.accept()
            if self.attachment_tray.count and self.attachment_tray.ready:
                self.submit()

    def dragEnterEvent(self, event):  # noqa: N802
        mime = event.mimeData()
        if self.thread is None and self.attachment_tray.store is not None and (
                mime.hasImage() or mime.hasUrls() and all(u.isLocalFile() for u in mime.urls())):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):  # noqa: N802
        if self.thread is None and self.attachment_tray.store is not None:
            self.attachment_tray.add_mime(event.mimeData())
            event.acceptProposedAction()
        else:
            event.ignore()

    def _skills_changed(self) -> None:
        name = self.skill_picker.selected_name
        if name is not None and self.service.skill_registry.get(name) is None:
            self.skill_picker.clear_selection()
        self._update_context_window()

    def submit(self, *, question_answer=None, first_send=False, transcript=None, live_task_id=None):
        voice_submission = transcript is not None
        if live_task_id is not None and (self._live_voice.tasks.active_id != live_task_id or self._live_backend() is None):
            return
        if (voice_submission and not self._voice_view_active and live_task_id is None
                or self._voice_view_active and not voice_submission and question_answer is None):
            return
        form_answer = question_answer is not None
        if form_answer:
            if not self._questions_visible() or self._question_exit:
                return
            if self._question_key is None or self._latest_questions()[0] != self._question_key:
                self._sync_question_form()
                return
        message = question_answer if form_answer else (
            transcript.strip() if voice_submission else self.input.toPlainText().strip())
        attachments = () if form_answer else self.attachment_tray.references
        attachment_count = 0 if form_answer else self.attachment_tray.count
        if (not message and not attachment_count) or self.thread is not None or self._settings_busy or self._approval_panel is not None:
            return
        if not form_answer and message == "/status":
            if not voice_submission:
                self.input.clear()
            return self._open_status_dashboard()
        if not form_answer and not voice_submission and not first_send and self.skill_picker.accept_current():
            return
        from app.conversation.orchestrator import source_selection
        try:
            _, submitted_only = source_selection(message, attachments)
        except ValueError as exc:
            self._attachment_notice(str(exc), source_selection=True)
            return
        self._clear_source_selection_notice()
        spoken_skill = None
        if voice_submission:
            try:
                spoken_skill = resolve_spoken_skill(message, getattr(self.service, "skill_registry", None))
            except SkillActivationError as exc:
                self._voice_submission_notice(ui_extra(str(exc)), live_task_id)
                return
            if image_intent(message).reason == "visual_creation":
                backend = getattr(self.service, "inference", self.inference)
                if getattr(backend, "supports_image_generation", False) is not True:
                    self._voice_submission_notice(ui_extra("Select an OpenAI Cloud chat model that supports image generation."),
                                                  live_task_id)
                    return
                if not self.service.image_generation_enabled:
                    self._voice_submission_notice(ui_extra("Enable Image generation in Settings → General."), live_task_id)
                    return
        if attachment_count:
            if not self.attachment_tray.ready:
                self._attachment_notice(ui_text('Wait for preparation, remove failed attachments, or keep only one attachment in local mode.'))
                return
            # Do this before clearing text/skill/draft or asking for an API key.
            try:
                admit = getattr(self.service, "_admit_attachments", None)
                if not callable(admit):
                    raise ValueError("Image and file sending is not enabled for this model yet.")
                if not self._browsing_history:
                    if submitted_only:
                        admit(attachments, include_history=False)
                    else:
                        admit(attachments)
            except AttachmentError as exc:
                self._attachment_notice(str(exc))
                return
            except Exception:
                self._attachment_notice(ui_text('Attachments are ready. Sending images and files will be available in the next updates.'))
                return
        if self.startup_error:
            self.chat.add_message("Agent", self.startup_error, True)
            return
        if self.inference is not None and self.inference.mode == "cloud" and not self._ensure_cloud_ready():
            return
        if getattr(self, "_closing", False) or (voice_submission and not self._voice_view_active and live_task_id is None):
            return

        if self._pending_new_chat:
            self._materialize_new_chat(transcript=message if voice_submission else None, live_task_id=live_task_id)
            return True

        selected_skill = None if form_answer else self.skill_picker.selected_name
        skill_name = spoken_skill or selected_skill
        self._question_submission = form_answer
        draft = self._voice_draft if voice_submission and self._voice_view_active else self.input.toPlainText()
        self._image_request_draft = None if form_answer else (draft, attachments)
        check_image = getattr(self.service, "will_generate_images", None)
        self._image_in_flight = bool(not self._browsing_history and callable(check_image) and
            check_image(message, attachments=attachments, skill_name=skill_name))
        self._image_stopping = False
        self._submitted_draft = (draft, selected_skill) if not form_answer and (
            attachments or first_send or self._question_panel is not None or self._browsing_history) else None
        if not form_answer:
            if spoken_skill is None:
                self.skill_picker.clear_selection()
            if live_task_id is None or self._voice_view_active:
                self.input.clear()
        self._leave_intro_mode()
        self._active_user_message_band = self.chat.add_message("User", message, attachments=attachments)
        if not form_answer and (not attachments or getattr(self.service, 'supports_admission_reporting', False) is not True):
            self.attachment_tray.clear()
        self._set_busy(True, refresh_controls=not form_answer)
        if form_answer:
            self._collapse_questions()
        self.worker = ConversationWorker(self.service, message, skill_name=skill_name, attachments=attachments,
                                         report_admission=first_send or self._question_panel is not None or self._browsing_history,
                                         narrative_enabled=self._semantic_progress_enabled or live_task_id is not None,
                                         resume_session_id=self._view_session_id if self._view_paged or self._browsing_history else None,
                                         working_directory=self._view_directory,
                                         working_directory_changed=self._view_directory_changed,
                                         history_anchor=self._history_oldest_key, voice_task_id=live_task_id,
                                         voice_context=self._live_voice.tasks.tasks[live_task_id].context
                                         if live_task_id is not None else ())
        self._start_conversation_worker(self.worker)
        return True

    def _voice_submission_notice(self, notice, live_task_id):
        self._attachment_notice(notice)
        if live_task_id is not None:
            self._live_voice.settle(live_task_id, None, notice, needs_input=True)

    def _open_status_dashboard(self, *, band=None):
        if self.thread is not None or self._settings_busy or getattr(self, "_closing", False):
            return
        if band is not None and band not in self.chat._message_bands:
            return
        if not callable(getattr(self.service, "status_dashboard", None)):
            self._attachment_notice("Runtime status is unavailable.")
            return
        context = None
        if self._context_base is not None:
            context = (self._context_base[0], "Estimated context from the existing composer gauge; includes reserves, excludes draft.")
        self._leave_intro_mode()
        self._status_review_enabled = self.operation_review_button.isEnabled()
        self._status_refresh_band = band
        self._set_busy(True, thinking=False, refresh_controls=False)
        self.stop.setEnabled(False)
        self.thread = QThread()
        self.worker = StatusWorker(self.service, context=context, fresh=self._pending_new_chat)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.finished.connect(self._status_succeeded)
        self.worker.failed.connect(self._status_failed)
        self.thread.finished.connect(self._thread_finished)
        self.thread.start()
        return True

    @Slot(object)
    def _status_succeeded(self, document):
        if getattr(self, "_closing", False):
            return
        from app.ui.interactive import button
        from app.ui.theme_runtime import apply_theme_tree
        from app.conversation.status_dashboard import CACHE_HELP
        band = self._status_refresh_band
        opening = band is None
        selection = "overview"
        if opening:
            self.chat.reserve_status_scrollbar_space()
            self.chat._follow_tail = True
            band = self.chat.add_message("Agent", "Local runtime dashboard.")
            self._status_band = band
            toggle = QToolButton(band.message)
            toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            toggle.setCheckable(True)
            toggle.setChecked(True)
            toggle.setCursor(Qt.CursorShape.PointingHandCursor)
            toggle.setToolTip(ui_text("Expand or collapse status dashboard"))
            toggle.setAccessibleName(ui_text("Expand or collapse status dashboard"))
            apply_theme_style(toggle, "QToolButton { color: #dce2ee; background: #243247; border: 1px solid #40536d; border-radius: 6px; padding: 6px 10px; } QToolButton:hover { background: #2d4059; } QToolButton:focus { border: 2px solid #91bfe0; }")
            band.status_toggle = toggle
            layout = band.message.layout()
            layout.addSpacing(layout.spacing())
            layout.setSpacing(0)
            layout.addWidget(toggle, alignment=Qt.AlignmentFlag.AlignLeft)
            disclosure = band.message.status_disclosure = StatusDisclosure(band.message)
            layout.addWidget(disclosure)
            disclosure.height_changed.connect(lambda: self.chat.relayout_message(band.message))
            toggle.toggled.connect(lambda expanded: self._toggle_status_dashboard(band, expanded))
        else:
            if band not in self.chat._message_bands:
                return
            panel = band.message.interactive_response
            if panel is not None:
                selection = panel.state.get("section")
                band.message.interactive_response = None
        band.show_visualization(document)
        panel = band.message.interactive_response
        combo = panel.controls["section"][1]
        combo.setCurrentIndex(max(0, combo.findData(selection)))
        panel.widgets["cache"].setToolTip(CACHE_HELP)
        refresh = button("Refresh")
        refresh.setAccessibleName("Refresh runtime status locally")
        refresh.clicked.connect(lambda _checked=False: self._open_status_dashboard(band=band))
        panel.layout().insertWidget(1, refresh, 0, Qt.AlignmentFlag.AlignLeft)
        apply_theme_tree(band.message)
        band.set_available_width(band.width())
        if opening:
            self._toggle_status_dashboard(band, True)

    def _toggle_status_dashboard(self, band, expanded):
        band.status_toggle.setText(ui_text("Collapse status") if expanded else ui_text("Expand status"))
        band.status_toggle.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
        band.message.status_disclosure.set_expanded(expanded)

    @Slot(object)
    def _status_failed(self, reason):
        if not getattr(self, "_closing", False):
            self._attachment_notice(reason)

    def _start_conversation_worker(self, worker):
        self.thread = QThread()
        self.worker = worker
        self._progress = SemanticProgress(self.worker.task_id, self.worker.run_id)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.finished.connect(self._worker_succeeded)
        self.worker.failed.connect(self._worker_failed)
        self.worker.activity.connect(self._set_working_activity)
        self.worker.progress.connect(self._receive_progress, Qt.ConnectionType.QueuedConnection)
        self.worker.narrative.connect(self._receive_narrative, Qt.ConnectionType.QueuedConnection)
        self.worker.history_cursor.connect(self._continued_history_cursor)
        self.worker.context_updated.connect(self._receive_context_budget, Qt.ConnectionType.QueuedConnection)
        self.worker.text_updated.connect(self._stream_preview)
        self.worker.skill_used.connect(self._set_user_message_skill)
        self.worker.admitted.connect(self._attachment_admitted)
        self.worker.draft_rejected.connect(self._restore_attachment_draft)
        self.worker.finished.connect(self.thread.quit)
        self.worker.failed.connect(self.thread.quit)
        self.thread.finished.connect(self._thread_finished)
        if getattr(self.service, "supports_context_reporting", False) is True:
            self._context_base = None
            self.context_window.set_preparing()
        self.thread.start()
        return True

    @Slot()
    def _attachment_admitted(self):
        if self._stale_worker_callback():
            return
        if self._question_submission and self._question_exit:
            # Keep the widget until the fade ends, but retire its submission key.
            self._question_key = None
            self.bottom_glass.reuse_transition_blur(False)
            return
        self._clear_question_form()
        if self._question_submission:
            return  # The ordinary draft, attachments and skill belong to a later message.
        self._submitted_draft = None
        self.attachment_tray.clear()

    @Slot()
    def _restore_attachment_draft(self):
        if self._stale_worker_callback():
            return
        if self._question_submission:
            self.chat.remove_message(self._active_user_message_band)
            self._active_user_message_band = None
            if not getattr(self, "_closing", False):
                self._show_questions()
            return
        submitted = getattr(self, '_submitted_draft', None)
        if submitted is None or getattr(self, '_closing', False):
            return
        message, skill_name = submitted
        if self._voice_view_active:
            self._voice_draft = message
        else:
            self.input.setPlainText(message)
        if skill_name is not None:
            self.skill_picker.select_name(skill_name)
        self.chat.remove_message(self._active_user_message_band)
        self._active_user_message_band = None
        self._submitted_draft = None

    def _latest_questions(self):
        if self._view_directory_changed:
            return None, None
        store = getattr(self.service, "store", None)
        history = getattr(store, "visible_messages", None)
        messages = [] if self._browsing_history else history(current_workspace_only=True) if callable(history) else []
        latest = self._view_latest if self._browsing_history else messages[-1] if messages else None
        batch = getattr(latest, "question_batch", None)
        if batch is None or latest.role != "assistant" or latest.stopped:
            return None, None
        return (self._view_session_id if self._browsing_history else store.session_id, latest.turn_id), batch

    def _questions_visible(self):
        return self._question_panel is not None and self._composer_stack.currentWidget() is self._question_panel

    def _question_height(self):
        available = min(720, self.composer.parentWidget().height() - 140)
        return self._question_panel.desired_height(available)

    def _sync_question_form(self):
        key, batch = self._latest_questions()
        if key == self._question_key:
            return
        self._clear_question_form()
        if batch is not None:
            self._question_key = key
            self._question_panel = QuestionComposer(batch, self.composer)
            self._question_panel.send_requested.connect(self._send_question_answers)
            self._question_panel.chat_requested.connect(self._answer_in_chat)
            self._composer_stack.addWidget(self._question_panel)
            self._show_questions()

    def _show_questions(self):
        if self._voice_view_active or self._question_panel is None or self._approval_panel is not None:
            return
        if self._intro_transition is not None:
            self._intro_transition.stop()
            self._intro_transition.deleteLater()
            self._intro_transition = None
        self._intro_active = False
        self.startup_greeting.hide()
        self.skill_picker.popup.hide()
        self.questions_back.hide()
        height = self._question_height()
        opacity = self._question_panel.reveal_effect.opacity() if self._question_exit else 0.
        self._question_exit = False
        self._question_panel.setMinimumHeight(height)
        self._question_panel.reveal_effect.setEnabled(True)
        self._question_panel.reveal_effect.setOpacity(opacity)
        self._composer_stack.setCurrentWidget(self._question_panel)
        self.composer.setProperty("questions", True)
        self.composer.update()
        self._animate_composer_height(height, reveal=self._question_panel.reveal_effect)
        self._question_panel.setEnabled(self.thread is None and not self._settings_busy)
        self._question_panel.refresh()
        self._question_panel.setFocus()

    def _answer_in_chat(self):
        if self._approval_panel is not None or self.thread is not None:
            return
        self._composer_stack.setCurrentWidget(self._message_composer)
        self.questions_back.show()
        self.composer.setProperty("questions", False)
        self.composer.update()
        self._animate_composer_height(self._message_composer_height())
        self.input.setFocus()

    def _collapse_questions(self):
        panel = self._question_panel
        if not self._questions_visible():
            return
        self._question_exit = True
        panel.setMinimumHeight(panel.height())
        panel.reveal_effect.setEnabled(True)

        def finish():
            self._question_exit = False
            if self._question_key is None:
                self._clear_question_form()
            else:
                self._composer_stack.setCurrentWidget(self._message_composer)
                self.composer.setProperty("questions", False)
                self.composer.update()

        self._animate_composer_height(self._message_composer_height(), reveal=panel.reveal_effect,
                                      opacity=0., on_finished=finish)

    def _clear_question_form(self):
        panel = self._question_panel
        self._question_panel = None
        self._question_key = None
        self._question_exit = False
        if panel is None and self.questions_back.isHidden():
            return
        if panel is not None:
            self._composer_stack.removeWidget(panel)
            panel.hide()
            panel.deleteLater()
        self.questions_back.hide()
        self.composer.setProperty("questions", False)
        self.composer.update()
        if self._approval_panel is None:
            self._composer_stack.setCurrentWidget(self._message_composer)
            self._animate_composer_height(self._message_composer_height())

    def _send_question_answers(self):
        if self._question_panel is None:
            return
        try:
            answer = self._question_panel.answer_text()
        except ValueError:
            self._question_panel.refresh()
            return
        self.submit(question_answer=answer)

    @Slot(object)
    def _show_approval(self, record) -> None:
        if self._approval_panel is not None:
            self.service.resolve_approval(record.approval_id, False)
            return
        panel = create_inline_approval(
            self.composer, self.service, record, self._approval_finished,
        )
        if panel is None:
            return
        if self._question_exit:
            self._approval_transition.setCurrentTime(self._approval_transition.duration())
        self._approval_panel = panel
        voice_task_id = getattr(self.worker, "voice_task_id", None)
        if voice_task_id is not None:
            self._live_voice.approval(voice_task_id, True)
        self._cancel_voice_capture()
        self.composer.setProperty("questions", False)
        self.composer.update()
        # A fast tool call can arrive during the intro animation. Finish it before
        # expanding the composer so its old geometry cannot overwrite the review.
        if self._intro_transition is not None:
            self._intro_transition.stop()
            self._intro_transition.deleteLater()
            self._intro_transition = None
        self._intro_active = False
        self.startup_greeting.hide()
        self.settings_panel.hide()
        self.skill_picker.popup.hide()
        height = 154 if record.capability == "filesystem.mkdir" else 280
        # Reveal the review at its natural size instead of squeezing its text
        # fields into thin strips while the outer composer is growing.
        panel.setMinimumHeight(height)
        self._composer_stack.addWidget(panel)
        self._composer_stack.setCurrentWidget(panel)
        self._animate_composer_height(height)
        panel.setFocus()
        self._set_working_activity("Waiting for your approval…")
        if self._semantic_progress_enabled:
            if self._progress is not None:
                self._progress.waiting = True
                self._progress_timer.stop()
            self._display_progress(ui_extra("I need your approval to continue."))
        self.notifications.notify("approval")

    def _approval_finished(self) -> None:
        panel = self._approval_panel
        self._approval_panel = None
        voice_task_id = getattr(self.worker, "voice_task_id", None)
        if voice_task_id is not None:
            self._live_voice.approval(voice_task_id, False)
        if self._semantic_progress_enabled and self._progress is not None and not self._progress.closed:
            self._progress.waiting = False
            self._display_progress(self._progress.phase)
        if panel is not None:
            self._composer_stack.removeWidget(panel)
            panel.hide()
        self._composer_stack.setCurrentWidget(self._message_composer)
        self._animate_composer_height(self._message_composer_height())
        if self._question_panel is not None and not self._voice_view_active:
            self._show_questions()
        if self.input.isEnabled():
            self.input.setFocus()

    def _animate_composer_height(self, height: int, *, animated: bool = True, reveal=None,
                                 opacity: float = 1., on_finished=None) -> None:
        self.bottom_glass.reuse_transition_blur(False)
        if self._approval_transition is not None:
            self._approval_transition.stop()
            self._approval_transition.deleteLater()
            self._approval_transition = None

        def resize(value: int) -> None:
            self.composer.setFixedHeight(value)
            self.chat.set_composer_clearance(value + _COMPOSER_BOTTOM_MARGIN + 18)
            # Recompute the top edge on every frame, keeping the bottom anchored
            # and adapting to window resizes during the transition.
            if reveal is None:
                self._position_overlays()
            else:
                self._position_composer()

        def finish_reveal():
            if on_finished is not None:
                on_finished()
            if self._question_panel is not None:
                self._question_panel.setMinimumHeight(0)
                self._question_panel.reveal_effect.setOpacity(1.)
                self._question_panel.reveal_effect.setEnabled(False)
            if self._question_context_pending:
                QTimer.singleShot(0, self, self._refresh_question_context)

        if (not animated or not self.isVisible() or getattr(self, "_closing", False)
                or self.composer.height() == height):
            resize(height)
            finish_reveal()
            return
        animation = QVariantAnimation(self)
        animation.setDuration(_APPROVAL_TRANSITION_MS)
        animation.setStartValue(self.composer.height())
        animation.setEndValue(height)
        curve = QEasingCurve.Type.OutCubic if reveal is not None else QEasingCurve.Type.InOutCubic
        animation.setEasingCurve(curve)
        animation.valueChanged.connect(resize)
        transition = animation
        if reveal is not None:
            transition = QParallelAnimationGroup(self)
            transition.addAnimation(animation)
            fade = QPropertyAnimation(reveal, b"opacity", transition)
            fade.setDuration(_APPROVAL_TRANSITION_MS)
            fade.setStartValue(reveal.opacity())
            fade.setEndValue(opacity)
            fade.setEasingCurve(curve)
            transition.addAnimation(fade)

        def finish() -> None:
            self._approval_transition = None
            self.bottom_glass.reuse_transition_blur(False)
            resize(height)
            finish_reveal()
            transition.deleteLater()

        transition.finished.connect(finish)
        self._approval_transition = transition
        self.bottom_glass.reuse_transition_blur(
            self._question_panel is not None and self._approval_panel is None and self.thread is None)
        self._position_overlays()
        transition.start()

    @Slot(object)
    def _visualize_answer(self, band):
        if (self._browsing_history or self.thread is not None or self._settings_busy or getattr(self, "_closing", False)
                or band not in self.chat._message_bands or band.message_key is None or not band.can_visualize):
            return
        if getattr(band.message._content, "interactive_response", None) is not None:
            band.show_visualization()
            self.chat.refresh_theme()
            return
        if not callable(getattr(self.service, "visualize_answer", None)):
            return
        self._visualization_band = band
        band.set_visualization_status("Visualizing this answer…")
        self._set_busy(True)
        self.chat.set_thinking(False)
        self._preview_active = False
        self.thread = QThread()
        self.worker = AnswerVisualizationWorker(self.service, band.message_key)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.finished.connect(self._visualization_succeeded)
        self.worker.failed.connect(self._visualization_failed)
        self.worker.finished.connect(self.thread.quit)
        self.worker.failed.connect(self.thread.quit)
        self.thread.finished.connect(self._thread_finished)
        self.thread.start()

    @Slot(object)
    def _visualization_succeeded(self, document):
        if not getattr(self, "_closing", False) and self._visualization_band in self.chat._message_bands:
            self._visualization_band.show_visualization(document)
            self.chat.refresh_theme()

    @Slot(object)
    def _visualization_failed(self, reason):
        if not getattr(self, "_closing", False) and self._visualization_band in self.chat._message_bands:
            self._visualization_band.set_visualization_status(reason)
            self.chat.refresh_theme()

    @Slot(object)
    def _worker_succeeded(self, text: str) -> None:
        self._done(text, False)

    @Slot(str)
    def _stream_preview(self, text: str) -> None:
        if self._stale_worker_callback() or self._progress is not None and self._progress.closed:
            return
        if not getattr(self, "_closing", False) and getattr(self, "_preview_active", False):
            self.chat.set_stream_preview(text)

    @Slot(object)
    def _worker_failed(self, text: str) -> None:
        self._done(text, True)

    def _done(self, text: str, error: bool) -> None:
        if getattr(self, "_closing", False):
            return
        if self._stale_worker_callback():
            return
        if self._progress is not None and not self._progress.finish():
            return
        voice_task_id = getattr(self.worker, "voice_task_id", None)
        self._progress_timer.stop()
        self.chat.record_activity(ui_extra("Reply worker finished."))
        self.chat.record_request_timings(text)
        images = getattr(text, "generated_images", ())
        cancelled = self._image_stopping or getattr(getattr(text, "completion", None), "finish_reason", None) == "cancelled"
        event = (self.worker.attention if isinstance(self.worker, ConversationWorker)
            else attention_event(text, error=error, cancelled=cancelled))
        if cancelled:
            event = None
        if (error or cancelled) and self._image_in_flight and self._image_request_draft is not None:
            prompt, references = self._image_request_draft
            if self._voice_view_active:
                self._voice_draft = self._voice_draft or prompt
            elif not self.input.toPlainText().strip():
                self.input.setPlainText(prompt)
            if references and not self.attachment_tray.count:
                self.attachment_tray.add_references(references)
        self._image_in_flight = False
        self._image_stopping = False
        self._image_request_draft = None
        notice = None
        defer_context = self._question_exit or getattr(text, "question_batch", None) is not None
        self._question_context_pending = defer_context
        try:
            if self.inference is not None:
                notice = self.inference.consume_notice()
                self._sync_inference_selector()
            if not defer_context:
                self._update_context_window()
        except Exception:
            log.warning("Could not refresh response controls or context meter.")
        # Context measurement can wait on inference. Keep the streamed answer
        # visible until the final bubble is ready to replace it in this slot.
        duration_seconds = self.chat.response_duration()
        display = question_chat_text(text) if not error else CompletionText(text)
        message_key = None
        image_ready = False
        visible = getattr(getattr(self.service, "store", None), "visible_messages", None)
        if not error and callable(visible):
            try:
                saved = visible()
            except Exception:
                log.exception("The saved message could not be linked to the reply view.")
                saved = ()
            if saved and saved[-1].role == "assistant" and saved[-1].content == str(text):
                message_key = (saved[-1].timestamp, saved[-1].turn_id)
                image_ready = bool(images and getattr(saved[-1], "generated_images", ()) == images)
                # Replace the optimistic click time with the admitted send
                # time so the live bubble and reopened history agree.
                band = self._active_user_message_band
                user = next((item for item in reversed(saved[:-1]) if item.role == "user"), None)
                if band is not None and user is not None and user.content == str(band.message._content):
                    band.set_sent_at(user.timestamp)
                    band.set_available_width(self.chat._message_area_width())
        generation_frame = self.chat.take_generation_frame(images,
            status="Image generation failed" if error and not cancelled else "Image generation stopped")
        if display or images:
            self.chat.add_message(
                "Agent",
                display,
                error,
                duration_seconds=duration_seconds,
                images=images,
                generation_frame=generation_frame,
                message_key=message_key,
                sent_at=message_key[0] if message_key is not None else None,
            )
        if voice_task_id is not None:
            from app.agent.contracts import AgentRunStatus
            status = self.worker.status
            if status is None and self.worker.voice_cancellation.token.is_cancelled:
                status = AgentRunStatus.CANCELLED
            self._live_voice.settle(voice_task_id, status, question_chat_text(text), error=error,
                                    needs_input=getattr(text, "question_batch", None) is not None,
                                    image_ready=image_ready)
        self.chat.record_activity(ui_extra("Final reply ready."))
        self._set_busy(False)
        if notice:
            self.chat.add_message("Agent", notice)
        if event is not None:
            self.notifications.notify(event)

    @Slot()
    def _thread_finished(self) -> None:
        status_work = isinstance(self.worker, StatusWorker)
        history_open = isinstance(self.worker, HistoryWorker)
        new_session = isinstance(self.worker, NewSessionWorker)
        if isinstance(self.worker, ConversationWorker) and not self._browsing_history:
            self._view_directory_changed = False
        if self.thread is not None:
            self.thread.deleteLater()
        self.thread = None
        self.worker = None
        self._visualization_band = None
        self._active_user_message_band = None
        self._question_submission = False
        if self._closing:
            return
        self._set_busy(False, thinking=not new_session and not status_work, refresh_controls=not status_work)
        if status_work:
            self._status_refresh_band = None
            self.operation_review_button.setEnabled(self._status_review_enabled)
            if self._context_base is not None:
                self._show_context_estimate(0)
            return
        if new_session:
            transcript = self._new_chat_transcript
            live_task_id = self._new_chat_live_task_id
            self._new_chat_transcript = None
            self._new_chat_live_task_id = None
            if (not self._pending_new_chat
                    and (live_task_id is None or self._live_voice.tasks.active_id == live_task_id)):
                self.submit(first_send=True, transcript=transcript, live_task_id=live_task_id)
                if self.thread is not None:
                    return
            if live_task_id is not None:
                self._live_voice.settle(live_task_id, None, error=True)
            self._update_context_window()
        self._refresh_directory_composer()
        if history_open or new_session:
            self.input.setFocus()
        if history_open and self._history_loaded:
            # Reading a page does not change the loaded archive catalog.
            self.history_sidebar.set_current_session(self._view_session_id)
        else:
            self._refresh_history()
        self._sync_question_form()
        if self._question_context_pending:
            QTimer.singleShot(0, self, self._refresh_question_context)
        if self._live_voice is not None:
            self._live_voice.pump()

    def _refresh_question_context(self):
        if (not self._question_context_pending or self.thread is not None
                or self._approval_transition is not None or getattr(self, "_closing", False)):
            return
        self._question_context_pending = False
        try:
            self._update_context_window()
        except Exception:
            log.warning("Could not refresh the context meter after a question transition.")

    def _set_busy(self, busy: bool, *, thinking=True, refresh_controls=True) -> float | None:
        if busy:
            self._cancel_voice_capture()
            self._context_draft_timer.stop()
        self.earlier_messages.setEnabled(not busy and not self._settings_busy)
        self.history_sidebar.list.setEnabled(not busy and not self._settings_busy)
        self.chat.set_visualization_available(not busy and not self._settings_busy
            and not self._browsing_history and callable(getattr(self.service, "visualize_answer", None)))
        if refresh_controls:
            self._refresh_operation_review(busy=busy)
        else:
            self.operation_review_button.setEnabled(False)
        if self._image_viewer is not None:
            self._image_viewer.set_reply_available(not busy and self.service is not None)
        self._preview_active = busy
        self.send.setEnabled(not busy and not self._settings_busy)
        self.stop.setEnabled(busy and self.service is not None)
        self.send.setVisible(not busy and not self._voice_view_active)
        self.stop.setVisible(busy)
        self.voice_exit.setVisible(self._voice_view_active and not busy)
        if self._voice_view_active:
            self._refresh_voice_hint(busy)
            if not self._live_selected:
                self.voice_status.setVisible(not busy and bool(self._ptt.transcript))
        self.input.setEnabled(not busy and not self._settings_busy)
        if self._question_panel is not None:
            self._question_panel.setEnabled(not busy and self.thread is None and not self._settings_busy
                                            and not self._question_exit)
            self._question_panel.refresh()
        self.questions_back.setEnabled(not busy and not self._settings_busy)
        self.add_placeholder.setEnabled(not busy and self.attachment_tray.store is not None)
        self._set_directory_editable(not busy and not self._settings_busy)
        self.attachment_tray.set_editable(not busy)
        self.model_selector.setEnabled(not busy and not self._settings_busy and self.inference is not None)
        self.local_model_selector.setEnabled(
            not busy and not self._settings_busy and self.service is not None and self.inference is not None
            and self.inference.mode == "local"
            and bool(getattr(getattr(self.inference, "model_catalog", None), "models", ()))
        )
        self.new_session_button.setEnabled(not busy and not self._settings_busy and self.service is not None)
        self.cloud_model_selector.setEnabled(
            not busy and not self._settings_busy and self.service is not None and self.inference is not None
            and self.inference.mode == "cloud"
            and getattr(self.inference, "cloud_model_catalog", None) is not None
        )
        self.skill_settings_page.set_available(not busy and not getattr(self, "_closing", False))
        if refresh_controls:
            self._sync_image_settings(busy=busy or self._settings_busy)
            self._sync_composer_models(busy=busy or self._settings_busy)
            self._sync_personality_selector(busy=busy or self._settings_busy)
            self._sync_response_language_selector(busy=busy or self._settings_busy)
        else:
            # New chat only needs a UI guard here. Reading protected preferences
            # or rebuilding catalogs can wait on the vault before its worker starts.
            for control in (self.interactive_response_toggle, self.web_search_toggle,
                            self.image_generation_toggle, self.composer_model_selector,
                            self.reasoning_selector, self.personality_selector,
                            self.response_language_selector, *self.image_settings_page.choices.values(),
                            self.image_settings_page.save_button, self.image_settings_page.reset_button):
                control.setEnabled(False)
        duration_seconds = self.chat.set_thinking(busy) if thinking else None
        self.activity.set_activity("" if busy else self._ready_status())
        return duration_seconds

    def cancel_current_task(self) -> None:
        voice_task_id = getattr(self.worker, "voice_task_id", None) or self._new_chat_live_task_id
        if voice_task_id is not None:
            self._live_voice.cancel(voice_task_id)
        else:
            self._cancel_worker_task()

    def _cancel_worker_task(self):
        if self._approval_panel is not None:
            self._approval_panel.reject()
        cancel = getattr(self.service, "cancel_current_task", None)
        if callable(cancel):
            if cancel():
                self._image_stopping = True
            self.stop.setEnabled(False)
            self._set_working_activity("Stopping…")

    @Slot(str)
    def _set_user_message_skill(self, name: str) -> None:
        if self.thread is not None and self._active_user_message_band is not None:
            self.chat.set_message_skill(self._active_user_message_band, name)

    @Slot(str)
    def _set_working_activity(self, text: str) -> None:
        if self.thread is None or self._stale_worker_callback() or self._progress is not None and self._progress.closed:
            return
        if text == "Generating image…" and self._image_stopping:
            return
        if self._semantic_progress_enabled:
            self.chat.record_activity(text)
            if text == "Preparing questions…":
                self._display_progress(ui_extra("Preparing questions…"))
            elif text == "Stopping…":
                self._progress_timer.stop()
                self._display_progress(ui_extra("I'm stopping the task."))
        else:
            self.activity.set_activity(text)
            self.chat.set_activity(text)
        if text == "Generating image…":
            self._image_in_flight = True
            cloud = getattr(self.inference, "cloud", self.inference)
            settings = getattr(cloud, "image_settings", None)
            size = settings.current.size if settings is not None else "1024x1024"
            width, height = map(int, size.split("x"))
            self.chat.start_image_generation(width / height)
        elif text == "Stopping…" and self.chat.generation_frame is not None:
            self.chat.generation_frame.stop("Stopping image generation…")

    def _stale_worker_callback(self):
        sender = self.sender()
        return isinstance(sender, ConversationWorker) and sender is not self.worker

    @Slot(object)
    def _receive_narrative(self, event):
        if (self._progress is None or self._progress.closed
                or self.thread is None or self._image_stopping or getattr(self, "_closing", False)
                or (event.task_id, event.run_id) != (self._progress.task_id, self._progress.run_id)):
            return
        if self._semantic_progress_enabled:
            self.chat.append_narrative(event.item)
        voice_task_id = getattr(self.worker, "voice_task_id", None)
        item = event.item
        if voice_task_id is not None and item.operation is None:
            live_text = item.text if item.live_text is None else item.live_text
            if live_text:
                self._live_voice.narrate(voice_task_id, live_text)

    @Slot(object)
    def _receive_progress(self, event):
        voice_task_id = getattr(self.worker, "voice_task_id", None)
        if (voice_task_id is not None and (event.task_id, event.run_id) == (self.worker.task_id, self.worker.run_id)):
            self._live_voice.progress(voice_task_id, event.phase)
        if (not self._semantic_progress_enabled or self._progress is None
                or self.thread is None or self._image_stopping or getattr(self, "_closing", False)):
            return
        sentence = self._progress.advance(event)
        if sentence is not None:
            self._display_progress(sentence)
        self._schedule_progress()

    def _schedule_progress(self):
        if self._progress.pending:
            self._progress_timer.start(self._progress.delay_ms())
        else:
            self._progress_timer.stop()

    @Slot()
    def _flush_progress(self):
        if self._progress is None or self.thread is None or self._image_stopping or getattr(self, "_closing", False):
            return
        sentence = self._progress.flush()
        if sentence is not None:
            self._display_progress(sentence)
        self._schedule_progress()

    def _display_progress(self, sentence):
        copy = progress_sentence(sentence) if isinstance(sentence, ProgressPhase) else sentence
        self.activity.set_activity(copy)
        self.chat.set_activity(copy)
        if self.chat.generation_frame is None and self.chat._active_timeline is not None:
            self.chat.activity_label.setVisible(not isinstance(sentence, ProgressPhase))

    def _show_new_scope(self, notice=None, *, keep_ptt=False):
        # Use the ordinary new-chat UI, then adopt the already created session.
        preserve_ptt = keep_ptt and self._voice_view_active and not self._live_selected
        if not preserve_ptt:
            self._close_voice_view()
        self.create_new_session(preserve_ptt=preserve_ptt)
        self._pending_new_chat = False
        self._view_session_id = self.service.store.session_id
        self._refresh_directory_composer()
        if notice:
            self._attachment_notice(notice)
    def create_new_session(self, *, preserve_ptt=False) -> None:
        if self.thread is not None or self._settings_busy or getattr(self, "_closing", False):
            return
        if self._image_viewer is not None:
            self._image_viewer.reject()
        reset = getattr(self.service, "new_session", None)
        if not callable(reset):
            return
        if self.attachment_tray.count:
            self._attachment_notice(ui_extra("Send or remove draft attachments before changing conversations."))
            return
        resume_voice = self._voice_view_active and not preserve_ptt
        if preserve_ptt:
            self._cancel_voice_capture()
        else:
            self._close_voice_view()
        if self._live_voice is not None:
            self._live_voice.reset_chat()
        previous = self._view_session_id
        if previous is not None:
            self._conversation_drafts[previous] = self.input.toPlainText()
        self._pending_new_chat = True
        self._new_chat_id = str(uuid4())
        self._view_session_id = None
        self._view_paged = self._view_directory_changed = False
        self._view_latest = self._view_directory = self._history_cursor = None
        self._history_rendered_keys.clear()
        self._history_oldest_key = None
        self.earlier_messages.hide()
        self.history_sidebar.list.setCurrentRow(-1)
        self.chat.clear_messages()
        self._refresh_directory_composer()
        self._clear_question_form()
        self.attachment_hint.hide()
        self.skill_picker.clear_selection()
        self.input.clear()
        if not preserve_ptt:
            self._activate_intro_mode()
        self._context_base = None
        self.context_window.set_estimate(0, int(getattr(self.inference, "context_length", 0)))
        self.input.setFocus()
        if resume_voice:
            self._open_voice()

    def _materialize_new_chat(self, *, transcript=None, live_task_id=None):
        self._new_chat_transcript = transcript
        self._new_chat_live_task_id = live_task_id
        self._set_busy(True, thinking=False, refresh_controls=False)
        self.stop.setEnabled(False)
        self.context_window.clear(ui_extra("Opening conversation…"))
        self.thread = QThread()
        self.worker = NewSessionWorker(self.service, directory=self._view_directory, session_id=self._new_chat_id)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.finished.connect(self._new_session_ready)
        self.worker.failed.connect(self._new_session_failed)
        self.thread.finished.connect(self._thread_finished)
        self.thread.start()

    @Slot(object)
    def _new_session_failed(self, error):
        if getattr(self, "_closing", False) or self.sender() is not self.worker:
            return
        self._attachment_notice(error)

    @Slot(object)
    def _new_session_ready(self, session_id):
        if getattr(self, "_closing", False) or self.sender() is not self.worker:
            return
        self._pending_new_chat = False
        self._view_session_id = session_id
        self._view_directory_changed = False

    def prepare_conversation_history(self):
        """Populate the hidden sidebar during composition, under the loading cover.

        The cover animates in its own process while startup reads the catalog.
        Later changes use the cancellable background worker instead.
        """
        if not self.history_button.isEnabled() or self._history_loaded:
            return
        try:
            self._populate_history(self.service.list_sessions())
        except Exception as exc:
            log.warning("Conversation history read failed (%s).", type(exc).__name__)
            self._history_list_failed()

    def _toggle_history(self, visible):
        self.history_dock.set_open(visible, animated=not getattr(self, "_closing", False))
        if visible:
            if not self._history_loaded and self._history_list_thread is None:
                self._refresh_history()
            self.history_sidebar.search.setFocus()

    def _refresh_history(self):
        if getattr(self, "_closing", False) or not self.history_button.isEnabled():
            return
        if self._history_list_thread is not None:
            self._history_refresh_pending = True
            return
        if not self.history_button.isChecked():
            # A hidden archive list should not contend with the next agent turn.
            self._history_loaded = False
            return
        if self.thread is not None:
            return  # The normal worker's terminal handoff refreshes the list.
        self.history_sidebar.status.setText(ui_extra("Loading conversations…"))
        self.history_sidebar.status.show()
        self.history_sidebar.list.setEnabled(False)
        self._history_list_thread = QThread(self)
        self._history_list_worker = HistoryWorker(self.service)
        self._history_list_worker.moveToThread(self._history_list_thread)
        self._history_list_thread.started.connect(self._history_list_worker.run)
        self._history_list_worker.finished.connect(self._history_list_loaded)
        self._history_list_worker.failed.connect(self._history_list_failed)
        self._history_list_thread.finished.connect(self._history_list_finished)
        self._history_list_thread.start()

    @Slot(object)
    def _history_list_loaded(self, sessions):
        if (getattr(self, "_closing", False) or not self.history_button.isEnabled()
                or self.sender() is not self._history_list_worker):
            return
        self._populate_history(sessions)

    def _populate_history(self, sessions):
        if self.thread is not None:
            return
        if not any(item["current"] and item["session_id"] == self.service.store.session_id for item in sessions):
            self._history_refresh_pending = True
            return
        self.history_sidebar.populate([dict(item, current=item["session_id"] == self._view_session_id) for item in sessions])
        self._history_loaded = True
        if self._history_notice is not None:
            self.history_sidebar.status.setText(self._history_notice)
            self.history_sidebar.status.show()
        self.history_sidebar.list.setEnabled(self.thread is None and not self._settings_busy)

    @Slot()
    def _history_list_failed(self):
        if getattr(self, "_closing", False) or not self.history_button.isEnabled():
            return
        self._history_loaded = False
        self.history_sidebar.status.setText(ui_extra("Conversation history is unavailable. Saved conversations were preserved."))
        self.history_sidebar.status.show()

    @Slot()
    def _history_list_finished(self):
        self._history_list_thread.deleteLater()
        self._history_list_thread = self._history_list_worker = None
        self.history_sidebar.list.setEnabled(self.thread is None and not self._settings_busy)
        refresh, self._history_refresh_pending = self._history_refresh_pending, False
        if getattr(self, "_closing", False):
            self.close()
        elif refresh:
            self._refresh_history()

    @property
    def _browsing_history(self):
        return self._pending_new_chat or self._view_session_id is not None and self._view_session_id != getattr(getattr(self.service, "store", None), "session_id", None)

    def _load_earlier_history(self):
        if self._history_cursor is not None:
            self._open_conversation(self._view_session_id, cursor=self._history_cursor)

    @Slot(object)
    def _continued_history_cursor(self, page):
        if page["session_id"] == self._view_session_id:
            self._history_cursor = page["next_cursor"]
            self.earlier_messages.setVisible(self._history_cursor is not None)
            end = page["message_start"] + len(page["messages"])
            self._history_rendered_keys.update((page["session_id"], index) for index in range(max(0, end - 2), end))

    def _open_conversation(self, session_id, *, cursor=None):
        if self.thread is not None or self._settings_busy or getattr(self, "_closing", False):
            return
        store = getattr(self.service, "store", None)
        if store is None or (session_id == self._view_session_id and cursor is None and self._history_notice is None):
            return
        if self.attachment_tray.count and cursor is None:
            self._refresh_history()
            self.history_sidebar.status.setText(ui_extra("Send or remove draft attachments before changing conversations."))
            self.history_sidebar.status.show()
            return
        if self._history_list_thread is not None:
            return
        if self._voice_view_active:
            self._close_voice_view()
        if cursor is None and self._live_voice is not None:
            self._live_voice.reset_chat()
        self._history_open_draft = (self._view_session_id, self.input.toPlainText())
        self._history_notice = None
        self._set_busy(True)
        self.stop.setEnabled(False)
        self.chat.set_thinking(False)
        self.thread = QThread()
        self.worker = HistoryWorker(self.service, session_id, cursor=cursor)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.finished.connect(self._history_opened)
        self.worker.failed.connect(self._history_open_failed)
        self.thread.finished.connect(self._thread_finished)
        self.thread.start()

    @Slot()
    def _history_open_failed(self):
        if getattr(self, "_closing", False):
            return
        self._history_open_draft = None
        self._history_notice = ui_extra("Could not open this conversation. Saved conversations were preserved.")
        self.history_sidebar.status.setText(self._history_notice)
        self.history_sidebar.status.show()

    @Slot(object)
    def _history_opened(self, result):
        if getattr(self, "_closing", False) or not self.history_button.isEnabled() or self.sender() is not self.worker:
            return
        previous, draft = self._history_open_draft
        self._history_open_draft = None
        self.history_sidebar.status.clear()
        self.history_sidebar.status.hide()
        if result.get("prepend"):
            self.chat._follow_tail = False
            self._render_conversation(result["messages"], prepend=True, message_start=result["message_start"])
            self._history_cursor = result["next_cursor"]
            self.earlier_messages.setVisible(self._history_cursor is not None)
            QTimer.singleShot(0, lambda: self.chat.verticalScrollBar().setValue(0))
            return
        self._conversation_drafts[previous] = draft
        self._pending_new_chat = False
        self._view_session_id = result["session_id"]
        self._view_paged = True
        self._view_directory_changed = False
        self._view_latest = (
            result["messages"][-1]
            if result["messages"] and result.get("latest_in_current_workspace", False)
            else None
        )
        directory = result.get("working_directory")
        self._view_directory = Path(directory) if isinstance(directory, str) and directory else None
        self._history_cursor = result["next_cursor"]
        self._history_rendered_keys.clear()
        self._history_oldest_key = None
        if self._image_viewer is not None:
            self._image_viewer.reject()
        self.chat.setUpdatesEnabled(False)
        try:
            self.chat.clear_messages()
            self._clear_question_form()
            self.skill_picker.clear_selection()
            self._render_conversation(result["messages"], message_start=result["message_start"])
        finally:
            self.chat.setUpdatesEnabled(True)
        self.input.setPlainText(self._conversation_drafts.pop(self._view_session_id, ""))
        self.earlier_messages.setVisible(self._history_cursor is not None)
        self._refresh_directory_composer()
        if self._intro_transition is not None:
            self._intro_transition.stop()
            self._intro_transition.deleteLater()
            self._intro_transition = None
        self._intro_active = not bool(self.chat._messages)
        self._position_overlays()
        self._sync_question_form()
        self._context_base = None
        self.context_window.clear(ui_extra("Context calculated when continuing"))
        self._refresh_operation_review()
        self.input.setFocus()

    def _ready_status(self) -> str:
        if self._agent_error() and not self._agent_enabled():
            return ui_text('Agent unavailable · Chat only')
        if self.inference is None:
            return ui_text('Ready · Chat only')
        if self._agent_enabled():
            listing_enabled = self._filesystem_list_enabled()
            find_enabled = self._filesystem_find_enabled()
            text_read_enabled = self._filesystem_read_text_enabled()
            search_enabled = self._filesystem_search_enabled()
            parts = ["Metadata"]
            if find_enabled:
                parts.append("find")
            if listing_enabled:
                parts.append("listing")
            if text_read_enabled:
                parts.append("text")
            if search_enabled:
                parts.append("search")
            read_capabilities = "Metadata only" if parts == ["Metadata"] else " + ".join(parts)
            read_status = (
                f"Full local read · {read_capabilities}"
                if self._host_read_scope() == HostReadScope.FULL_LOCAL
                else f"Portable-root read · {read_capabilities}"
            )
            approval_mode = "approval" if self._tool_approval_required else "automatic"
            if "filesystem.mkdir" in getattr(self.service, "agent_capabilities", ()):
                read_status += f" · Folder {approval_mode}"
            if "filesystem.write_text" in getattr(self.service, "agent_capabilities", ()):
                read_status += f" · Text-write {approval_mode}"
            if "filesystem.edit_text" in getattr(self.service, "agent_capabilities", ()):
                read_status += f" · Text-edit {approval_mode}"
            if "filesystem.copy" in getattr(self.service, "agent_capabilities", ()):
                read_status += f" · Copy {approval_mode}"
            if "filesystem.move" in getattr(self.service, "agent_capabilities", ()):
                read_status += f" · Move {approval_mode}"
            if "filesystem.trash" in getattr(self.service, "agent_capabilities", ()):
                read_status += f" · Trash {approval_mode}"
            if self.inference.mode == "cloud":
                return (
                    ui_text('Cloud key needed · Agent · {value_0}', value_0=f'{read_status}')
                    if not self.inference.cloud_has_api_key
                    else ui_text('Ready · Cloud · Agent · {value_0}', value_0=f'{read_status}')
                )
            return ui_text('Ready · Local · Agent · {value_0}', value_0=f'{read_status}')
        if self.inference.mode == "cloud":
            return (
                ui_text('Cloud key needed · Chat only')
                if not self.inference.cloud_has_api_key
                else ui_text('Ready · Cloud · Chat only')
            )
        return ui_text('Ready · Local · Chat only')

    @Slot(int)
    def _select_inference_mode(self, index: int) -> None:
        if self.inference is None or self._settings_busy or index < 0:
            return
        requested = self.model_selector.itemData(index)
        keep_local_draft = requested == "local" and getattr(self.service, "can_keep_local_draft", False) is True
        draft = self._voice_draft if self._voice_view_active else self.input.toPlainText()
        if requested != self.inference.mode and (self.attachment_tray.is_processing or not keep_local_draft and (
                self.attachment_tray.count or draft.strip())):
            self._attachment_notice("Send or clear the draft before changing processing mode.")
            self._sync_inference_selector()
            return
        if requested == "cloud" and not self._ensure_cloud_ready():
            if not getattr(self, "_closing", False):
                self._sync_inference_selector()
            return
        select_mode = getattr(self.service, "select_inference_mode", None)
        previous = self.inference.mode
        store = getattr(self.service, "store", None)
        previous_session = getattr(store, "session_id", None)
        try:
            if callable(select_mode):
                select_mode(requested)
            else:
                self.inference.set_mode(requested)
        except (InferenceUnavailable, OSError, ValueError, RuntimeError) as exc:
            self.chat.add_message("Agent", str(exc), True)
            if not callable(select_mode):
                self.inference.set_mode(previous)
        if self.inference.mode != previous:
            if store is not None and store.session_id != previous_session:
                self._show_new_scope("Processing mode changed. To use earlier material here, attach a reviewed copy.")
            elif self._live_voice is not None:
                self._close_voice_view()
                self._live_voice.reset_chat()
        self._sync_inference_selector()
        self._sync_local_model_selector()
        self._sync_cloud_model_selector()
        self._refresh_attachment_composer()
        if requested == "local" and self.attachment_tray.count > 1:
            self._attachment_notice(ui_text('Local mode allows one attachment per message. Remove the extra attachments to continue.'))
        self._update_context_window()
        self.activity.set_activity(self._ready_status())

    def _sync_cloud_model_selector(self):
        self._sync_image_settings(busy=self.thread is not None or self._settings_busy)
        catalog = getattr(self.inference, "cloud_model_catalog", None)
        available = catalog is not None
        self.api_models_panel.setVisible(bool(available and self.inference.mode == "cloud"
            and self.api_models_panel.discovery is not None))
        for widget in (self.cloud_model_row, self.cloud_model_label, self.cloud_model_selector):
            widget.setVisible(available and self.inference.mode == "cloud")
        self.cloud_model_details.hide()
        self.cloud_model_selector.blockSignals(True)
        self.cloud_model_selector.clear()
        if available:
            from app.settings.model_capabilities import model_label
            for profile in catalog.profiles:
                self.cloud_model_selector.addItem(model_label(profile.id), profile.id)
        self.cloud_model_selector.setCurrentIndex(
            self.cloud_model_selector.findData(catalog.current_id) if available else -1
        )
        self.cloud_model_selector.blockSignals(False)
        self.cloud_model_selector.setEnabled(bool(
            available and self.service is not None and self.inference.mode == "cloud"
            and self.thread is None and not self._settings_busy
        ))
        if available:
            profile = catalog.current_profile
            status = "Verified" if profile.qualified else "Verification pending"
            self.cloud_model_details.setText(
                ui_text('{value_0} context · {value_1} reply limit\n{value_2}', value_0=format(profile.effective_context_length,','), value_1=format(profile.max_output_tokens,','), value_2=status)
            )

            self.cloud_model_selector.setToolTip(self.cloud_model_details.text())
        self._sync_composer_models()

    def _sync_image_settings(self, *, busy=False):
        interactive = getattr(self.service, "interactive_settings", None)
        self.interactive_response_toggle.blockSignals(True)
        self.interactive_response_toggle.setChecked(bool(interactive is not None and interactive.irui_enabled))
        self.interactive_response_toggle.blockSignals(False)
        self.interactive_response_toggle.setEnabled(not busy and interactive is not None)
        web_settings = getattr(self.service, "web_settings", None)
        self.web_search_toggle.blockSignals(True)
        self.web_search_toggle.setChecked(bool(web_settings is not None and web_settings.enabled))
        self.web_search_toggle.blockSignals(False)
        self.web_search_toggle.setEnabled(not busy and web_settings is not None)
        cloud = getattr(self.inference, "cloud", self.inference)
        store = getattr(cloud, "image_settings", None)
        image_preference_available = store is not None and not getattr(self, "_closing", False)
        self.image_generation_toggle.blockSignals(True)
        self.image_generation_toggle.setChecked(bool(image_preference_available and store.enabled))
        self.image_generation_toggle.blockSignals(False)
        self.image_generation_toggle._animate(self.image_generation_toggle.isChecked())
        self.image_generation_toggle.setEnabled(not busy and image_preference_available and callable(
            getattr(self.service, "select_image_generation", None)))
        apply_settings = getattr(self.service, "select_image_settings", None)
        available = getattr(self.inference, "supports_image_generation", False) is True
        self.image_settings_page.set_context(store, apply_settings, available=available, busy=busy)
        self.image_settings_page.set_catalog(getattr(cloud, "catalog", None))
        self.settings_panel.image_hint.setText(
            "" if available and store is not None else
            ui_text('Image generation is unavailable in the current mode. Choose a supported cloud model in Models.'))

    def _open_image_settings(self):
        self.settings_panel.show_section("Image Generation")
        self.settings_panel.show()
        self.settings_panel.raise_()

    def _select_cloud_model(self, index):
        catalog = getattr(self.inference, "cloud_model_catalog", None)
        if self.thread is not None or self._settings_busy or self.service is None or catalog is None or index < 0:
            self._sync_cloud_model_selector()
            return
        requested = self.cloud_model_selector.itemData(index)
        if requested == catalog.current_id:
            return
        try:
            self.service.select_cloud_model(requested)
        except (InferenceUnavailable, RuntimeError, ValueError, OSError):
            self.chat.add_message("Agent", ui_text('Could not switch cloud models. Your previous selection is still active.'), True)
        self._sync_cloud_model_selector()
        self._update_context_window()
        self.activity.set_activity(self._ready_status())

    def _sync_local_model_selector(self):
        catalog = getattr(self.inference, "model_catalog", None)
        local_mode = self.inference is None or self.inference.mode == "local"
        for widget in (self.local_model_row, self.local_model_label, self.local_model_selector):
            widget.setVisible(local_mode)
        self.local_model_details.setVisible(local_mode and catalog is None)
        self.local_model_selector.blockSignals(True)
        index = self.local_model_selector.findData(catalog.current_id) if catalog else -1
        if index >= 0:
            self.local_model_selector.setCurrentIndex(index)
        elif catalog and catalog.models:
            self.local_model_selector.setCurrentIndex(-1)
        self.local_model_selector.blockSignals(False)
        enabled = bool(catalog and catalog.models and self.service is not None
                       and self.inference.mode == "local" and self.thread is None and not self._settings_busy)
        self.local_model_selector.setEnabled(enabled)
        if catalog:
            config = catalog.current_config
            model = next((item for item in catalog.models if item.id == catalog.current_id), None)
            note = model.compatibility_note if model else "Model unavailable"
            if config.vision is not None:
                note = "Image input available · Experimental file editing"
            self.local_model_details.setText(
                ui_text('{value_0} context · {value_1} reply limit\nSettings applied automatically\n{value_2}', value_0=format(int(config.context_length),','), value_1=format(config.max_tokens,','), value_2=note)
                if isinstance(config.context_length, int) else ui_text('Settings applied automatically')
            )
            self.local_model_details.setToolTip(
                ui_text('Temperature {value_0} · Top-p {value_1} · Top-k {value_2}\n{value_3} · {value_4} cache\nSwitching preserves your conversation. Choose the Qwen vision model for image input.', value_0=config.temperature, value_1=config.top_p, value_2=config.top_k, value_3=ui_extra('GPU acceleration') if config.gpu_layers != 0 else 'CPU', value_4=config.cache_type.upper())
            )
            self.local_model_selector.setToolTip(
                self.local_model_details.text() + "\n" + self.local_model_details.toolTip())
        else:
            self.local_model_details.setText(ui_text('Local model selection is unavailable.'))
        self._sync_composer_models()

    def _sync_composer_models(self, *, busy=None):
        if not hasattr(self, "composer_model_selector"):
            return
        if busy is None:
            busy = self.thread is not None or self._settings_busy
        available = self.inference is not None and self.service is not None
        mode = getattr(self.inference, "mode", "local")
        local = getattr(self.inference, "model_catalog", None)
        cloud = getattr(self.inference, "cloud_model_catalog", None)
        selector = self.composer_model_selector
        selector.blockSignals(True)
        selector.clear()
        for option in getattr(self.inference, "available_modes", ("local",)):
            if option == "local":
                models = getattr(local, "models", ())
                for model in models:
                    selector.addItem(model.name, "local:" + model.id)
                if not models:
                    selector.addItem(ui_text('Local'), "local:")
            elif option == "cloud":
                profiles = getattr(cloud, "profiles", ())
                for profile in profiles:
                    from app.settings.model_capabilities import model_label
                    label = model_label(profile.id)
                    selector.addItem(label, "cloud:" + profile.id)
                if not profiles:
                    selector.addItem(ui_text('Cloud'), "cloud:")
        current_id = getattr(cloud if mode == "cloud" else local, "current_id", None)
        selector.setCurrentIndex(selector.findData(mode + ":" + (current_id or "")))
        selector.setFixedWidth(min(220, max(110, selector.fontMetrics().horizontalAdvance(selector.currentText()) + 38)))
        selector.blockSignals(False)
        selector.setEnabled(available and not busy)
        reason = self.reasoning_selector
        if cloud is not None and mode == "cloud":
            profile = cloud.current_profile
            reason.set_context(profile.supported_reasoning_efforts, profile.reasoning_effort, selector.currentText())
            reason.setToolTip(ui_text('Reasoning level sent to the API for your next message'))
        else:
            reason.set_context((), None, selector.currentText())
            reason.setToolTip(ui_text('Reasoning level is available for supported cloud models'))
        reason.setEnabled(available and not busy and cloud is not None and mode == "cloud")
        self._voice_model_button.setEnabled(available and not busy)
        if self._live_selected and self._live_voice is not None and self._live_voice.transport is not None and self._live_backend() is None:
            self._live_voice.unavailable("Live disconnected. Switch to OpenAI Cloud to reconnect.")
        if self._voice_model_button.isEnabled():
            self._voice_model_panel.reposition()
        else:
            self._voice_model_panel.hide()

    def _select_composer_model(self, index):
        selected = self.composer_model_selector.itemData(index)
        if self.thread is not None or self._settings_busy or self.service is None or not selected:
            self._sync_composer_models()
            return
        mode, _, model_id = selected.partition(":")
        if mode != self.inference.mode:
            self.model_selector.setCurrentIndex(self.model_selector.findData(mode))
        if mode == self.inference.mode and model_id:
            selector = self.cloud_model_selector if mode == "cloud" else self.local_model_selector
            selector.setCurrentIndex(selector.findData(model_id))
        self._sync_composer_models()

    def _select_composer_reasoning(self, effort):
        if self.thread is not None or self._settings_busy or self.service is None or effort is None:
            self._sync_composer_models()
            return
        try:
            self.service.select_cloud_reasoning(effort)
        except (InferenceUnavailable, RuntimeError, ValueError, OSError):
            self.chat.add_message("Agent", ui_text('Could not change reasoning. Your previous level is still active.'), True)
        self._sync_cloud_model_selector()
        self._update_context_window()

    @Slot(int)
    def _select_local_model(self, index):
        if self.thread is not None or self._settings_busy or self.service is None or index < 0:
            return
        catalog = getattr(self.inference, "model_catalog", None)
        requested = self.local_model_selector.itemData(index)
        if catalog is None or requested is None or requested == catalog.current_id:
            return
        self._set_busy(True)
        self.stop.setEnabled(False)
        self.activity.set_activity(ui_text('Loading local model...'))
        self.thread = QThread()
        self.worker = ModelSwitchWorker(self.service, requested)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.finished.connect(self._local_model_selected)
        self.worker.failed.connect(self._local_model_failed)
        self.worker.finished.connect(self.thread.quit)
        self.worker.failed.connect(self.thread.quit)
        self.thread.finished.connect(self._thread_finished)
        self.thread.finished.connect(self._sync_local_model_selector)
        self.thread.start()

    @Slot()
    def _local_model_selected(self):
        if getattr(self, "_closing", False):
            return
        self._set_busy(False)
        self._sync_local_model_selector()
        try:
            self._update_context_window()
        except Exception:
            log.warning("Could not refresh context meter after local model selection.")

    @Slot(str)
    def _local_model_failed(self, reason):
        if getattr(self, "_closing", False):
            return
        self._local_model_selected()
        self.chat.add_message("Agent", f"Could not switch models: {reason}\nThe previous selection was kept.", True)

    def _ensure_cloud_ready(self) -> bool:
        from app.security.confidentiality import restricted_local
        if restricted_local():
            return False
        if self.inference is None or getattr(self, "_closing", False):
            return False
        try:
            prepare = getattr(self.inference, "prepare_cloud_credentials", None)
            if callable(prepare):
                prepare()
            provider = getattr(self.inference, "credential_provider", None)
            if not self.inference.cloud_has_api_key and provider is not None:
                from app.vault.credentials import CredentialPolicy
                connection = self.inference.connection_id
                if provider.policy(connection) == CredentialPolicy.ASK and provider.has_saved_api_key(connection):
                    choice = self._saved_cloud_key_choice()
                    if choice == "cancel":
                        return False
                    if choice == "saved":
                        provider.configure(connection, CredentialPolicy.SAVED)
                        manager = getattr(self, "_profile_manager", None)
                        if manager is not None:
                            manager.configure(credential_policy=str(CredentialPolicy.SAVED))
                        page = getattr(self, "personal_profile_page", None)
                        if page is not None:
                            page.policy.setCurrentIndex(1)
                            page._refresh_credential_status()
                        prepare()
        except Exception as error:
            from app.vault.profiles import public_error
            self.chat.add_message("Agent", public_error(error), True)
            return False
        if not self.inference.cloud_has_api_key:
            key, accepted = QInputDialog.getText(
                self,
                ui_text('{value_0} API key', value_0=f'{self.inference.cloud_provider_name}'),
                ui_text('Enter the API key for this connection session. Saving it requires a separate choice in Personal profile settings:'),
                QLineEdit.EchoMode.Password,
            )
            if not accepted or not key.strip() or getattr(self, "_closing", False):
                return False
            try:
                self.inference.set_cloud_api_key(key)
            except Exception as error:
                if not getattr(self, "_closing", False):
                    from app.vault.profiles import public_error
                    self.chat.add_message("Agent", public_error(error), True)
                return False
        if self.api_models_panel.discovery is not None:
            self.api_models_panel.discovery.refresh()
        return True

    def _saved_cloud_key_choice(self):
        dialog = QMessageBox(self)
        dialog.setWindowTitle(ui_text('Saved cloud API key'))
        dialog.setText(ui_text('An API key is saved encrypted in this profile. Ask mode is currently selected.'))
        dialog.setInformativeText(ui_text("Use the saved key automatically for this cloud connection, or enter a different key for this session."))
        saved = dialog.addButton(ui_text("Use saved key"), QMessageBox.ButtonRole.AcceptRole)
        manual = dialog.addButton(ui_text("Enter a different key"), QMessageBox.ButtonRole.ActionRole)
        dialog.addButton(QMessageBox.StandardButton.Cancel)
        dialog.setDefaultButton(saved)
        dialog.exec()
        if getattr(self, "_closing", False):
            return "cancel"
        return "saved" if dialog.clickedButton() is saved else "manual" if dialog.clickedButton() is manual else "cancel"

    def _agent_enabled(self) -> bool:
        return bool(getattr(self.service, "agent_enabled", False))

    def _agent_error(self) -> str | None:
        value = getattr(self.service, "agent_error", None)
        return str(value) if value else None

    def _host_read_scope(self) -> HostReadScope | None:
        value = getattr(self.service, "host_read_scope", None)
        try:
            return HostReadScope(value) if value is not None else None
        except ValueError:
            return None

    def _filesystem_list_enabled(self) -> bool:
        values = getattr(self.service, "agent_capabilities", ())
        return isinstance(values, tuple) and "filesystem.list" in values

    def _filesystem_find_enabled(self) -> bool:
        values = getattr(self.service, "agent_capabilities", ())
        return isinstance(values, tuple) and "filesystem.find" in values

    def _filesystem_read_text_enabled(self) -> bool:
        values = getattr(self.service, "agent_capabilities", ())
        return isinstance(values, tuple) and "filesystem.read_text" in values

    def _filesystem_search_enabled(self) -> bool:
        values = getattr(self.service, "agent_capabilities", ())
        return isinstance(values, tuple) and "filesystem.search" in values

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if self._close_complete or self._profile_view_stopped:
            super().closeEvent(event)
            return
        event.ignore()
        if self._close_started is not None:
            return
        self._close_started = monotonic()
        self._closing = True
        self.setEnabled(False)
        self._context_draft_timer.stop()
        self._progress_timer.stop()
        self._close_voice_view()
        if self._live_voice is not None:
            self._live_voice.reset_chat()
        self._ptt.shutdown()
        self.history_dock.set_open(False, animated=False)
        if self._history_list_worker is not None:
            self._history_list_worker.cancel()
        if isinstance(self.worker, HistoryWorker):
            self.worker.cancel()
        self.api_models_panel.revoke()
        self.settings_panel.hide()
        self.settings_button.reset()
        for dialog in (self._attachment_picker, self._directory_picker, self._image_viewer,
                       self._operation_review_dialog, self._approval_panel):
            if dialog is not None:
                dialog.reject()
        for dialog in self.findChildren(QDialog):
            dialog.reject()
        self.attachment_tray.shutdown()
        self.notification_sound.shutdown()
        self.notifications.shutdown()
        try:
            if self._greeting_save_timer.isActive():
                self._greeting_save_timer.stop()
                self._save_greeting_message()
        except Exception as error:
            self._shutdown_failed = True
            log.warning("Window preference save failed during shutdown (%s).", type(error).__name__)
        self._close_timer.start()
        self._advance_close()

    def _release_backend(self):
        try:
            try:
                shutdown_composition(self.service, self.inference)
            finally:
                self._ptt.drain()
        except Exception as error:
            log.warning("Desktop backend shutdown failed (%s).", type(error).__name__)
            self._shutdown_failed = True

    def _advance_close(self):
        other_workers = (self._history_list_thread, self.attachment_tray.thread, self.skill_settings_page.thread)
        if not self._close_reported_delay and monotonic() - self._close_started >= 3:
            self._close_reported_delay = True
            log.warning("Desktop shutdown still waiting: conversation=%s, background_workers=%d, backend=%s.",
                        self.thread is not None, sum(thread is not None for thread in other_workers),
                        self._close_worker is not None and self._close_worker.is_alive())
        if self._close_worker is None:
            # Keep archive, attachment and settings transactions alive through
            # their Qt completion. Active turns are cancelled by the backend.
            if any(thread is not None for thread in other_workers) or (
                    self.thread is not None and not isinstance(self.worker, (ConversationWorker, AnswerVisualizationWorker))):
                return
            self._close_worker = Thread(target=self._release_backend, name="orsi-desktop-shutdown")
            self._close_worker.start()
            return
        if self._close_worker.is_alive() or self.thread is not None or any(thread is not None for thread in other_workers):
            return
        self._close_worker.join()
        self._close_timer.stop()
        self.chat.set_thinking(False)
        self.theme_controller.release()
        self.motion_controller.release()
        self.gui_language_settings.close()
        self._close_complete = True
        self.close()

    def _sync_inference_selector(self) -> None:
        if self.inference is None:
            return
        index = self.model_selector.findData(self.inference.mode)
        if index >= 0 and index != self.model_selector.currentIndex():
            self.model_selector.blockSignals(True)
            self.model_selector.setCurrentIndex(index)
            self.model_selector.blockSignals(False)

    def _schedule_context_draft(self):
        if self.thread is None and not getattr(self, "_closing", False):
            self._context_draft_timer.start()

    def _context_draft_tokens(self):
        text = self._ptt.transcript if self._voice_view_active else self.input.toPlainText()
        return estimate_composer_draft(text.strip(), self.attachment_tray.prepared,
                                       cloud=getattr(self.inference, "mode", None) == "cloud")

    def _refresh_context_draft(self):
        if self.thread is not None or self._settings_busy or getattr(self, "_closing", False):
            return
        if self._browsing_history and not self._pending_new_chat:
            return
        draft = self._context_draft_tokens()
        if draft and (self._context_base is None or self._context_base[0] == 0):
            self._update_context_window()
        elif self._context_base is not None:
            self._show_context_estimate(draft)

    def _show_context_estimate(self, draft):
        used, limit, reserves = self._context_base
        budget = getattr(self, "_context_preview_budget", None)
        config = getattr(getattr(self.service, "agent_runtime", None), "auto_compaction", None)
        pending = False
        if budget is not None and config is not None and config.enabled:
            projected = replace(budget, conversation_tokens=budget.conversation_tokens + draft,
                total_estimated_request_tokens=used + draft, remaining_tokens=max(0, limit - used - draft))
            pending = trigger_reason(projected, config) is not None
        self.context_window.set_estimate(used + draft, limit, draft_tokens=draft, reserves=reserves,
            compaction_pending=pending, basis=getattr(self, "_context_basis", None))

    @Slot(object)
    def _receive_context_budget(self, budget):
        if (self._stale_worker_callback() or self.thread is None or getattr(self, "_closing", False)
                or self._progress is not None and self._progress.closed):
            return
        self._context_base = None
        if not isinstance(budget, ContextBudget):
            self.context_window.set_preparing()
            return
        self.context_window.set_estimate(budget.total_estimated_request_tokens, budget.model_context_limit,
            reserves=budget.requested_output_reserve + budget.safety_buffer, active=True)

    def _update_context_window(self) -> None:
        self._context_draft_timer.stop()
        self._context_base = None
        self._context_preview_budget = None
        self._context_basis = None
        if getattr(self, "_profile_locked", False) or getattr(self, "_closing", False):
            self.context_window.clear()
            return
        if self._browsing_history and not self._pending_new_chat:
            self.context_window.clear(ui_extra("Context calculated when continuing"))
            return
        draft = self._context_draft_tokens()
        try:
            latest = getattr(self.service, "latest_context_budget", None)
            budget = latest() if callable(latest) and not self._pending_new_chat else None
            if budget is not None:
                reported = self.service.reported_context_tokens()
                self._context_basis = "latest_usage" if reported is not None else "latest_estimate"
                used = reported if reported is not None else budget.total_estimated_request_tokens
                self._context_base = (used, budget.model_context_limit,
                    budget.requested_output_reserve + budget.safety_buffer)
                self._show_context_estimate(draft)
                return
            composer_budget = getattr(self.service, "composer_context_budget", None)
            budgeter = getattr(self.service, "context_budget", None)
            if callable(composer_budget):
                budget = composer_budget(fresh=self._pending_new_chat, has_draft=bool(draft))
            else:
                budget = budgeter() if callable(budgeter) and not self._pending_new_chat else None
            if budget is not None:
                self._context_preview_budget = budget
                self._context_base = (budget.total_estimated_request_tokens, budget.model_context_limit,
                                      budget.requested_output_reserve + budget.safety_buffer)
            else:
                estimate = getattr(self.service, "estimated_context_tokens", None)
                used = estimate() if callable(estimate) and not self._pending_new_chat else 0
                self._context_base = (used, int(getattr(self.inference, "context_length", 0)), 0)
        except Exception:
            self.context_window.clear()
            log.warning("Could not refresh the context meter.")
            return
        self._show_context_estimate(draft)


_STYLE = """
QDialog#folderApproval, QDialog#writeApproval, QDialog#copyApproval, QDialog#moveApproval, QDialog#trashApproval {
    background: #202224;
    color: #ededed;
}
QDialog#folderApproval QLabel, QDialog#writeApproval QLabel, QDialog#copyApproval QLabel, QDialog#moveApproval QLabel, QDialog#trashApproval QLabel {
    color: #dedede;
    font-family: Saira;
    font-size: 13px;
    font-weight: 400;
}
QPlainTextEdit#approvalPath, QPlainTextEdit#approvalContent, QPlainTextEdit#approvalDetails {
    background: #151719;
    color: #f2f2f2;
    border: 1px solid #55595c;
    padding: 8px;
    font-family: Consolas;
    font-size: 14px;
    selection-background-color: #355e7e;
}
QDialog#folderApproval QPushButton, QDialog#writeApproval QPushButton, QDialog#copyApproval QPushButton, QDialog#moveApproval QPushButton, QDialog#trashApproval QPushButton {
    background: #34383b;
    color: #f1f1f1;
    border: 1px solid #64696d;
    border-radius: 4px;
    padding: 7px 15px;
    font-family: Saira;
    font-size: 13px;
    font-weight: 400;
}
QDialog#folderApproval QPushButton:focus, QDialog#writeApproval QPushButton:focus, QDialog#copyApproval QPushButton:focus, QDialog#moveApproval QPushButton:focus, QDialog#trashApproval QPushButton:focus { border: 2px solid #91bfe0; }
QDialog#folderApproval QPushButton:hover, QDialog#writeApproval QPushButton:hover, QDialog#copyApproval QPushButton:hover, QDialog#moveApproval QPushButton:hover, QDialog#trashApproval QPushButton:hover { background: #42484d; }
QMainWindow#mainWindow, QWidget#root {
    background: #050506;
    color: #d7d7d9;
    font-family: Saira;
    font-weight: 400;
}
QWidget#mainContent, QWidget#chatContent { background: transparent; }
QWidget#appControls { background: transparent; border: none; }
QFrame#appControlsSeparator { background: rgba(203, 208, 218, 42); border: none; }
QPushButton#topBarButton {
    background: transparent;
    border: none;
    border-radius: 5px;
    padding: 0;
}
QPushButton#topBarButton:hover { background: rgba(255,255,255,18); }
QPushButton#topBarButton:pressed { background: rgba(255,255,255,30); }
QPushButton#topBarButton:disabled { background: transparent; }
QFrame#settingsPanel {
    background: #252627;
    border: 1px solid #3a3b3c;
    border-radius: 15px;
}
QPushButton#manageSkillsButton {
    color: #d9dce3; background: #303640; border: 1px solid rgba(153, 165, 184, 36);
    border-radius: 6px; padding: 7px 12px; font-family: Saira; font-size: 14px;
}
QPushButton#manageSkillsButton:hover { background: #3e4551; }
QPushButton#manageSkillsButton:disabled { color: #767d89; }
QLabel#settingsTitle {
    color: #e1e1e1;
    background: transparent;
    border: none;
    font-size: 16px;
    font-weight: 400;
}
QLabel#settingsLabel {
    color: #a8a8a8;
    background: transparent;
    border: none;
    font-size: 12px;
    font-weight: 400;
}
QLabel#startupGreeting {
    color: #e7e8ed;
    background: transparent;
    border: none;
    font-family: Saira;
    font-size: 34px;
    font-weight: 300;
}
QScrollArea#chatView { background: transparent; border: none; }
QScrollArea#chatView QWidget#qt_scrollarea_viewport { background: transparent; }
QFrame#userMessage {
    background: transparent;
    border: none;
    border-radius: 12px;
}
QFrame#orsiMessage, QFrame#errorMessage { background: transparent; border: none; }
QFrame#orsiMessage QLabel, QFrame#orsiMessage QTextEdit#messageText, QLabel#streamPreview {
    color: #e3e3e4;
    font-family: Saira;
    font-size: 18px;
    font-weight: 400;
}
QFrame#userMessage QLabel {
    color: #dce2ee; font-size: 12.5pt; font-family: Saira; font-weight: 400;
}
QFrame#errorMessage QLabel, QFrame#errorMessage QTextEdit#messageText {
    color: #ff8d86;
    font-family: Saira;
    font-size: 15px;
    font-weight: 400;
}
QWidget#messageMetaRow, QWidget#messageActionRow {
    background: transparent;
    border: none;
}
QLabel#responseTiming, QLabel#userSkill {
    color: #858791;
    background: transparent;
    border: none;
    font-family: Saira;
    font-size: 11px;
    font-weight: 400;
}
QLabel#workingActivity {
    color: #b5b8c2;
    background: transparent;
    border: none;
    padding: 0;
    font-family: Saira;
    font-size: 12px;
    font-weight: 400;
}
QFrame#orsiMessage QLabel#incompleteResponse, QFrame#errorMessage QLabel#incompleteResponse {
    color: #e9bd78;
    background: transparent;
    border: none;
    font-family: Saira;
    font-size: 14px;
    font-weight: 500;
}
QPushButton#copyMessageButton, QPushButton#visualizeMessageButton {
    color: #b7b8bd;
    background: transparent;
    border: none;
    border-radius: 6px;
    padding: 0;
    font-family: Saira;
    font-size: 11px;
    font-weight: 400;
}
QPushButton#copyMessageButton:hover, QPushButton#visualizeMessageButton:hover { color: #ededee; background: #292a30; }
QPushButton#copyMessageButton:pressed, QPushButton#visualizeMessageButton:pressed { background: #1e1f24; }
QFrame#codeBlock, QFrame#skillPicker {
    background: #20242d;
    border: 1px solid rgba(153, 165, 184, 36);
    border-radius: 12px;
}
QWidget#codeHeader, QWidget#skillPickerHeader {
    background: transparent;
    border: none;
    border-bottom: 1px solid rgba(153, 165, 184, 25);
}
QLabel#codeLanguage, QLabel#skillPickerTitle {
    color: #b9bfcc;
    background: transparent;
    border: none;
    font-size: 12px;
    font-family: Saira;
    font-weight: 400;
}
QPushButton#copyCodeButton {
    color: #e3e3e4;
    background: transparent;
    border: none;
    border-radius: 6px;
    padding: 0;
    font-size: 11px;
    font-family: Saira;
    font-weight: 400;
}
QPushButton#copyCodeButton:hover { background: rgba(255, 255, 255, 8); }
QPushButton#copyCodeButton:pressed { background: rgba(255, 255, 255, 14); }
QPushButton#copyCodeButton:focus { background: rgba(255, 255, 255, 8); }
QPlainTextEdit#codeEditor {
    color: #d9dce3;
    background: transparent;
    font-family: Consolas, "DejaVu Sans Mono", monospace;
    font-size: 14px;
    border: none;
    padding: 12px;
    selection-color: #ffffff;
    selection-background-color: #3e4551;
}
QPlainTextEdit#codeEditor QScrollBar:vertical,
QListWidget#skillPickerList QScrollBar:vertical { width: 11px; margin: 4px 1px; background: transparent; }
QPlainTextEdit#codeEditor QScrollBar:horizontal { height: 11px; margin: 1px 4px; background: transparent; }
QPlainTextEdit#codeEditor QScrollBar::handle:vertical,
QListWidget#skillPickerList QScrollBar::handle:vertical,
QPlainTextEdit#codeEditor QScrollBar::handle:horizontal { background: rgba(153, 161, 177, 90); border-radius: 4px; min-width: 28px; min-height: 28px; }
QPlainTextEdit#codeEditor QScrollBar::handle:hover,
QListWidget#skillPickerList QScrollBar::handle:hover { background: rgba(153, 161, 177, 140); }
QPlainTextEdit#codeEditor QScrollBar::add-line,
QListWidget#skillPickerList QScrollBar::add-line,
QListWidget#skillPickerList QScrollBar::sub-line,
QPlainTextEdit#codeEditor QScrollBar::sub-line { width: 0; height: 0; background: transparent; }
QPlainTextEdit#codeEditor QScrollBar::add-page,
QListWidget#skillPickerList QScrollBar::add-page,
QListWidget#skillPickerList QScrollBar::sub-page,
QPlainTextEdit#codeEditor QScrollBar::sub-page { background: transparent; }
QLabel#conversationStatus {
    color: #929292;
    background: transparent;
    min-height: 18px;
    padding: 0;
    font-size: 11px;
    font-family: Saira;
    font-weight: 400;
}
QWidget#messageComposer, QWidget#composerTools, QFrame#inlineApproval { background: transparent; border: none; }
QWidget#attachmentTray, QWidget#attachmentTray QWidget { background: transparent; }
QFrame#attachmentCard { background: rgba(19, 22, 30, 120); border: 1px solid rgba(145, 152, 171, 35); border-radius: 11px; }
QLabel#attachmentName { color: #d6d9e0; font-size: 12px; border: none; }
QLabel#attachmentDetail, QLabel#attachmentPreview { color: #a6aebe; font-size: 10px; border: none; }
QPushButton#attachmentRemove { color: #bec4d0; background: transparent; border: none; border-radius: 7px; font-size: 17px; padding: 0; }
QPushButton#attachmentRemove:hover { background: rgba(255, 255, 255, 15); color: #eeeeef; }
QLabel#attachmentHint { color: #b5bccb; font-size: 11px; background: transparent; padding-left: 20px; padding-right: 20px; }
QFrame#inlineApproval QLabel { background: transparent; border: none; font-size: 14px; }
QLabel#approvalTitle { color: #eeeeef; font-weight: 500; }
QLabel#approvalHint { color: #c6c9d2; }
QFrame#inlineApproval QPlainTextEdit {
    color: #e4e6eb; background: rgba(17, 19, 24, 100); border: none;
    border-radius: 6px; padding: 4px 6px; font-size: 14px;
    selection-background-color: #666666;
}
QPushButton#skillChip {
    color: #d5d6dc;
    background: rgba(18, 20, 26, 92);
    border: 1px solid rgba(200, 202, 210, 35);
    border-radius: 8px;
    padding: 2px 10px;
    font-family: Saira;
    font-size: 14px;
}
QPushButton#skillChip:hover { background: rgba(23, 25, 32, 128); }
QLabel#skillPickerEmpty { color: #b9bfcc; background: transparent; border: none; padding: 6px 8px; }
QListWidget#skillPickerList {
    color: #d9dce3; background: transparent; border: none; outline: none;
    font-family: Saira; font-size: 14px;
}
QListWidget#skillPickerList::item { padding: 6px 8px; border-radius: 6px; }
QListWidget#skillPickerList::item:selected { background: #3e4551; color: #ffffff; }
QListWidget#skillPickerList::item:hover:!selected { background: rgba(255, 255, 255, 8); }
QComboBox#modelSelector {
    color: #ededed;
    background: #262626;
    border: 1px solid #3c3c3c;
    border-radius: 12px;
    padding: 0 12px;
    font-family: Saira;
    font-size: 13px;
    font-weight: 400;
}
QComboBox#modelSelector:hover, QComboBox#modelSelector:focus { border-color: #666666; }
QComboBox#modelSelector::drop-down { border: none; width: 20px; }
QComboBox#modelSelector QAbstractItemView {
    color: #ededed;
    background: #262626;
    border: 1px solid #424242;
    selection-background-color: #3b3b3b;
}
QLineEdit#greetingInput {
    color: #ededed;
    background: #262626;
    border: 1px solid #3c3c3c;
    border-radius: 12px;
    padding: 0 12px;
    font-family: Saira;
    font-size: 13px;
    font-weight: 400;
    selection-background-color: #3b3b3b;
}
QLineEdit#greetingInput:hover, QLineEdit#greetingInput:focus { border-color: #666666; }
QScrollBar:vertical { background: transparent; width: 14px; margin: 0; }
QScrollBar::handle:vertical {
    background: #3f4149;
    border-radius: 6px;
    min-height: 72px;
    margin: 0 6px 0 0;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
""" + COMPOSER_STYLE
