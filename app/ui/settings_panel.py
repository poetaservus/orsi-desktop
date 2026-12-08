"""Presentation-only settings shell; actions remain owned by MainWindow."""
from app.ui.localization import ui_extra, ui_text, QComboBox, QFrame, QLabel, QPushButton, QScrollArea, QWidget

from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QFont, QKeySequence, QPainter, QShortcut, QPalette
from PySide6.QtWidgets import (QHBoxLayout, QSizePolicy, QStackedWidget, QVBoxLayout, QStyle, QStyleOptionButton)
from app.ui.backdrop_blur import BackdropBlurEffect
from app.ui.settings_motion import SettingsIconButton, SettingsNavigationHighlight, SettingsPageTransition
from app.ui.settings_style import (SETTINGS_LINE, SETTINGS_BACKDROP_BLUR_RADIUS,
    SETTINGS_BACKDROP_TINT_ALPHA, settings_control_style)
from app.ui.skill_settings import SkillSettingsPage
from app.ui.image_settings import ImageSettingsPage
from app.ui.notification_settings import NotificationSoundControl, NotificationSwitch
from app.ui.inputs import ScrollSafeComboBox
from app.conversation.personality import PERSONALITIES
from app.conversation.response_language import RESPONSE_LANGUAGES
from app.ui.theme_runtime import apply_theme_style, apply_theme_tree, theme_color
from app.ui.theme_settings import ThemeControls
from app.ui.font_settings import FontControls
from app.ui.settings_layout import SettingsPage, settings_group, settings_row
from app.ui.profile_layout import FeedbackLabel
from app.vault.types import VaultError

_APP_VERSION = "v0.4.0-dev"


class _NavigationButton(QPushButton):
    """Retain native single-line painting; wrap long translated section names."""
    def paintEvent(self, event):  # noqa: N802
        if self.fontMetrics().horizontalAdvance(self.text()) <= self.width() - 18:
            super().paintEvent(event)
            return
        option = QStyleOptionButton()
        self.initStyleOption(option)
        option.text = ""
        painter = QPainter(self)
        self.style().drawControl(QStyle.ControlElement.CE_PushButton, option, painter, self)
        bounds = self.style().subElementRect(QStyle.SubElement.SE_PushButtonContents, option, self)
        painter.setPen(theme_color(self, option.palette.color(QPalette.ColorRole.ButtonText),
                                  "settings_active_text" if self.isChecked() else "settings_text"))
        painter.drawText(bounds.adjusted(0, 0, -9, 0),
                         Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextWordWrap,
                         self.text())


class SettingsPanel(QFrame):
    settings_font_step = 2
    section_names = ("General", "Models", "Skills", "Image Generation", "Appearance", "Voice", "About")

    def __init__(self, parent):
        super().__init__(parent)
        self.setObjectName("settingsPanel")
        apply_theme_style(self, _STYLE)
        self.backdrop_blur = None
        self._backdrop_root = None
        self._backdrop_focus = None
        self._root_was_enabled = True
        self._greeting_effect_was_enabled = None
        self._chrome_widgets = ()
        self._close_pending = False
        font = self.font()
        font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
        font.setHintingPreference(QFont.HintingPreference.PreferVerticalHinting)
        self.setFont(font)
        outer = QVBoxLayout(self)
        # Reserve the existing native caption band above the unchanged settings layout.
        outer.setContentsMargins(28, 52, 28, 26)
        outer.setSpacing(11)
        escape = QShortcut(QKeySequence("Escape"), self)
        escape.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        escape.activated.connect(self.hide)
        self.header = QWidget(self)
        header = QHBoxLayout(self.header)
        header.setContentsMargins(0, 0, 0, 0)
        title = QLabel(ui_text('Settings'))
        title.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        title.setObjectName("settingsHeading")
        header.addWidget(title, 1)
        self.close_button = SettingsIconButton(duration=200)
        self.close_button.setObjectName("settingsClose")
        self.close_button.setAccessibleName(ui_text('Close settings'))
        self.close_button.setToolTip(ui_text('Close settings'))
        self.close_button.setCursor(Qt.CursorShape.ArrowCursor)
        self.close_button.setFixedSize(32, 32)
        self.close_button.clicked.connect(self._close_with_feedback)
        self.close_button.pulse_finished.connect(self._finish_close)
        header.addWidget(self.close_button, 0, Qt.AlignmentFlag.AlignTop)
        outer.addWidget(self.header)
        line = QFrame()
        line.setObjectName("settingsDivider")
        line.setFixedHeight(1)
        outer.addWidget(line)
        body = QHBoxLayout()
        body.setSpacing(20)
        self.navigation_container = QWidget(self)
        self.navigation_container.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
        nav = QVBoxLayout(self.navigation_container)
        nav.setContentsMargins(0, 0, 0, 0)
        self.navigation_layout = nav
        nav.setSpacing(4)
        self.pages = QStackedWidget()
        self.navigation = []
        self.page_layouts = []
        for index, name in enumerate(self.section_names):
            label = ui_extra("About") if name == "About" else ui_text(name)
            button = _NavigationButton(label)
            button.setToolTip(label)
            button.setObjectName("settingsNavigation")
            button.setCheckable(True)
            button.setAutoExclusive(True)
            button.setFixedSize(190, 42)
            button.clicked.connect(lambda checked=False, i=index: self.pages.setCurrentIndex(i))
            self.navigation.append(button)
            nav.addWidget(button)
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
            page = SettingsPage()
            layout = page.content
            scroll.setWidget(page)
            self.pages.addWidget(scroll)
            self.page_layouts.append(layout)
        self.navigation[0].setChecked(True)
        self.page_transition = SettingsPageTransition(self.pages)
        self.pages.currentChanged.connect(lambda i: self.navigation[i].setChecked(True))
        nav.addStretch()
        body.addWidget(self.navigation_container)
        divider = QFrame()
        divider.setObjectName("settingsDivider")
        divider.setFixedWidth(1)
        body.addWidget(divider)
        body.addWidget(self.pages, 1)
        outer.addLayout(body, 1)
        self.navigation_highlight = SettingsNavigationHighlight(self.navigation_container, self.navigation, self.pages)
        parent.theme_controller.changed.connect(self.fit_to_parent)

    def show_section(self, name):
        self.pages.setCurrentIndex(self.section_names.index(name))

    def retranslate_ui(self):
        super().retranslate_ui()
        if not hasattr(self, "navigation"):
            return
        for button in self.navigation:
            button.retranslate_ui()
        self._fit_navigation()

    def _fit_navigation(self):
        width = max(190, max((button.fontMetrics().horizontalAdvance(button.text()) + 24
                             for button in self.navigation), default=190))
        width = min(width, max(190, self.width() // 3))
        for button in self.navigation:
            button.setFixedWidth(width)
            bounds = button.fontMetrics().boundingRect(QRect(0, 0, width - 18, 1000),
                int(Qt.TextFlag.TextWordWrap), button.text())
            button.setFixedHeight(max(42, bounds.height() + 12))

    def add_personal_page(self, page):
        """Installed by the application owner; isolated windows keep their existing tabs."""
        index = self.pages.count()
        self.section_names = (*self.section_names, "Personal profile")
        button = _NavigationButton(ui_text('Personal profile'))
        button.setToolTip(ui_text('Personal profile'))
        button.setObjectName("settingsNavigation")
        button.setCheckable(True)
        button.setAutoExclusive(True)
        button.setFixedSize(190, 42)
        button.clicked.connect(lambda: self.pages.setCurrentIndex(index))
        self.navigation.append(button)
        self.navigation_layout.insertWidget(self.navigation_layout.count() - 1, button)
        self.navigation_highlight.watch(button)
        if page.tabbed:
            self.pages.addWidget(page)
            apply_theme_tree(page)
            return
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(page)
        self.pages.addWidget(scroll)
        apply_theme_tree(page)

    def populate(self, window):
        general, models, skills, images, appearance, voice, about = self.page_layouts
        self.future_settings = {}
        self._heading(general, ui_text('General'), ui_text('Everyday preferences for O.R.S.I.'))
        general_page = general
        general = settings_group(general)
        greeting_row = QFrame()
        greeting_row.setObjectName("settingRow")
        greeting_layout = QVBoxLayout(greeting_row)
        greeting_layout.setContentsMargins(0, 20, 0, 20)
        greeting_layout.setSpacing(10)
        greeting_label = QLabel(ui_text('Greeting'))
        greeting_label.setObjectName("settingName")
        greeting_label.setWordWrap(True)
        greeting_label.setBuddy(window.greeting_input)
        greeting_layout.addWidget(greeting_label)
        window.greeting_input.setAccessibleName(ui_text('Greeting message'))
        window.greeting_input.setAccessibleDescription(ui_text('Your welcome message'))
        window.greeting_input.setToolTip(ui_text('Your welcome message'))
        window.greeting_input.setPlaceholderText(ui_text('Enter your welcome message'))
        window.greeting_input.setMinimumWidth(0)
        window.greeting_input.setFixedHeight(50)
        window.greeting_input.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        greeting_layout.addWidget(window.greeting_input)
        general.addWidget(greeting_row)
        window.personality_selector = ScrollSafeComboBox()
        window.personality_selector.setAccessibleName(ui_text('Personality'))
        for personality in PERSONALITIES:
            window.personality_selector.addItem(personality.name, personality.id)
        window.personality_hint = QLabel()
        window.personality_hint.setTextFormat(Qt.TextFormat.PlainText)
        window.personality_hint.setObjectName("settingsDescription")
        window.personality_hint.setWordWrap(True)
        self._row(general, ui_text('Personality'), ui_text("O.R.S.I.'s voice · Remembered for this profile"),
                  window.personality_selector)
        general.addWidget(window.personality_hint)
        window.personality_selector.currentIndexChanged.connect(window._select_personality)
        window._sync_personality_selector()
        window.response_language_selector = ScrollSafeComboBox()
        window.response_language_selector.setAccessibleName(ui_text('Response Language'))
        window.response_language_selector.setAccessibleDescription(
            ui_text('Auto follows the language of your request. A selected language applies from the next response.'))
        window.response_language_selector.use_description_as_tooltip()
        for language in RESPONSE_LANGUAGES:
            window.response_language_selector.addItem(ui_extra("Auto") if language.code == "auto" else language.label, language.code)
        self._row(general, ui_text('Response Language'), ui_text('Auto follows your request · Remembered for this profile'),
                  window.response_language_selector)
        window.response_language_hint = QLabel()
        window.response_language_hint.setObjectName("settingsDescription")
        window.response_language_hint.setWordWrap(True)
        general.addWidget(window.response_language_hint)
        window.response_language_selector.currentIndexChanged.connect(window._select_response_language)
        window._sync_response_language_selector()
        window.web_search_toggle = NotificationSwitch(self)
        window.web_search_toggle.setAccessibleName(ui_text('Web search'))
        window.web_search_toggle.setAccessibleDescription(ui_text(
            'Search public websites in cloud mode. Search terms are sent to DuckDuckGo. Remembered for this profile.'))
        window.web_search_toggle.use_description_as_tooltip()
        web_settings = getattr(window.service, "web_settings", None)
        window.web_search_toggle.setChecked(bool(web_settings is not None and web_settings.enabled))
        window.web_search_toggle.setEnabled(web_settings is not None)
        self._row(general, ui_text('Web search'), 'Search DuckDuckGo and read public pages in cloud mode',
                  window.web_search_toggle, control_size=(44, 24))
        self.web_search_feedback = FeedbackLabel()
        self.web_search_feedback.setObjectName("settingsDescription")
        self.web_search_feedback.setWordWrap(True)
        general.addWidget(self.web_search_feedback)
        def select_web_search(enabled):
            try:
                window.service.select_web_search(enabled)
                self.web_search_feedback.setText("")
            except (OSError, ValueError, RuntimeError):
                window.web_search_toggle.blockSignals(True)
                current = getattr(window.service, "web_settings", None)
                window.web_search_toggle.setChecked(bool(current is not None and current.enabled))
                window.web_search_toggle.blockSignals(False)
                self.web_search_feedback.setText(ui_text('Web search could not be changed. Finish the current request and try again.'))
        window.web_search_toggle.toggled.connect(select_web_search)
        window.image_generation_toggle = NotificationSwitch(self)
        window.image_generation_toggle.setAccessibleName(ui_text('Image generation'))
        window.image_generation_toggle.setAccessibleDescription(ui_text(
            'Create and edit images with cloud models. Remembered for this profile.'))
        window.image_generation_toggle.use_description_as_tooltip()
        cloud = getattr(window.inference, "cloud", window.inference)
        image_store = getattr(cloud, "image_settings", None)
        window.image_generation_toggle.setChecked(bool(image_store is not None and image_store.enabled))
        window.image_generation_toggle.setEnabled(image_store is not None and callable(
            getattr(window.service, "select_image_generation", None)))
        self._row(general, ui_text('Image generation'), ui_text('Create and edit images'),
                  window.image_generation_toggle, control_size=(44, 24))
        self.image_generation_feedback = FeedbackLabel()
        self.image_generation_feedback.setObjectName("settingsDescription")
        general.addWidget(self.image_generation_feedback)
        def select_image_generation(enabled):
            try:
                window.service.select_image_generation(enabled)
                self.image_generation_feedback.setText("")
            except (OSError, ValueError, RuntimeError):
                self.image_generation_feedback.setText(ui_text(
                    'Image generation could not be changed. Finish the current request and try again.'))
            window._sync_image_settings(busy=window.thread is not None or window._settings_busy)
        window.image_generation_toggle.toggled.connect(select_image_generation)
        window.interactive_response_toggle = NotificationSwitch(self)
        window.interactive_response_toggle.setAccessibleName(ui_text('Interactive responses'))
        window.interactive_response_toggle.setAccessibleDescription(ui_text(
            'Use /ui followed by a request for interactive cards, tables and charts. Controls only change the displayed data. Remembered for this profile.'))
        window.interactive_response_toggle.use_description_as_tooltip()
        interactive = getattr(window.service, "interactive_settings", None)
        window.interactive_response_toggle.setChecked(bool(interactive is not None and interactive.irui_enabled))
        window.interactive_response_toggle.setEnabled(interactive is not None)
        self._row(general, ui_text('Interactive responses'), ui_text('Use /ui for cards, tables and charts'),
                  window.interactive_response_toggle, control_size=(44, 24))
        self.interactive_feedback = FeedbackLabel()
        self.interactive_feedback.setObjectName("settingsDescription")
        self.interactive_feedback.setWordWrap(True)
        general.addWidget(self.interactive_feedback)
        def select_interactive(enabled):
            try:
                window.service.select_interactive_responses(enabled)
                window.chat.set_interactive_enabled(enabled)
                self.interactive_feedback.setText("")
            except (OSError, ValueError, RuntimeError):
                window.interactive_response_toggle.blockSignals(True)
                current = getattr(window.service, "interactive_settings", None)
                window.interactive_response_toggle.setChecked(bool(current is not None and current.irui_enabled))
                window.interactive_response_toggle.blockSignals(False)
                self.interactive_feedback.setText(ui_text('Interactive responses could not be changed. Finish the current request and try again.'))
        window.interactive_response_toggle.toggled.connect(select_interactive)
        window.workspace_switch_toggle = NotificationSwitch(self)
        window.workspace_switch_toggle.setAccessibleName(
            ui_text("Keep chat when changing folders")
        )
        window.workspace_switch_toggle.setAccessibleDescription(ui_text(
            "Keep the transcript and start fresh model context when you change folders."
            " When off, changing folders opens a separate chat."
        ))
        window.workspace_switch_toggle.use_description_as_tooltip()

        workspace_settings = getattr(window.service, "workspace_switch_settings", None)
        window.workspace_switch_toggle.setChecked(
            bool(getattr(workspace_settings, "keep_chat_on_workspace_change", False))
        )
        self._row(
            general, ui_text("Keep chat when changing folders"), "",
            window.workspace_switch_toggle, control_size=(44, 24),
        )

        self.workspace_switch_feedback = FeedbackLabel()
        self.workspace_switch_feedback.setObjectName("settingsDescription")
        general.addWidget(self.workspace_switch_feedback)

        def select_workspace_switch(enabled):
            try:
                window.service.select_keep_chat_on_workspace_change(enabled)
            except (OSError, ValueError, RuntimeError, VaultError):
                window.workspace_switch_toggle.setChecked(
                    workspace_settings.keep_chat_on_workspace_change
                )
                self.workspace_switch_feedback.setText(
                    ui_text("The workspace setting could not be saved.")
                )
            else:
                self.workspace_switch_feedback.setText("")

        window.workspace_switch_toggle.clicked.connect(select_workspace_switch)
        window.workspace_switch_toggle.setEnabled(workspace_settings is not None)
        window.tool_approval_toggle = NotificationSwitch(self)
        window.tool_approval_toggle.setAccessibleName(ui_text('Tool execution approval'))
        window.tool_approval_toggle.setAccessibleDescription(
            ui_text('On: review tool changes before they run. Off: run them automatically. Applies to the next tool request; a pending review still needs a decision.'))
        window.tool_approval_toggle.use_description_as_tooltip()
        window.tool_approval_toggle.setChecked(window._tool_approval_required)
        window.tool_approval_toggle.toggled.connect(window._set_tool_approval_required)
        self._row(general, ui_text('Tool execution approval'), ui_text('Review tool changes before they run'),
                  window.tool_approval_toggle, control_size=(44, 24))
        window.notification_toggle = NotificationSwitch(self)
        window.notification_toggle.setAccessibleName(ui_text('Notifications'))
        window.notification_toggle.setChecked(window.notifications.enabled)
        window.notification_toggle.toggled.connect(
            lambda enabled: window.notifications.configure(enabled=enabled))
        notification_row = self._row(general, ui_text('Notifications'), ui_text('Alerts while O.R.S.I is in the background'),
                                     window.notification_toggle, control_size=(44, 24))
        notification_row.title.setObjectName("settingsGroupTitle")
        window.notification_sound = NotificationSoundControl(window.notifications, self)
        self._row(general, ui_text('Notification sound'), ui_text('Choose your alert sound'),
                  window.notification_sound, control_size=(280, 44))
        # Keep runtime status available to its owner without a technical footer.
        window.activity.setParent(self)
        window.activity.hide()
        general_page.addStretch()

        self._heading(models, ui_text('Models'), ui_text('Choose where O.R.S.I runs and which model it uses.'))
        models_page = models
        models = settings_group(models)
        window.model_selector.setAccessibleName(ui_text('Mode'))
        self._row(models, ui_text('Mode'), ui_text('Local or cloud inference'), window.model_selector)
        window.local_model_row = self._row(models, window.local_model_label,
            ui_text('Choose a local BALOGH SYSTEM WORKS model.'), window.local_model_selector)
        models.addWidget(window.local_model_details)
        window.cloud_model_row = self._row(models, window.cloud_model_label,
            ui_text('Choose your cloud model.'), window.cloud_model_selector)
        models.addWidget(window.cloud_model_details)
        cloud_notice = QLabel(ui_text(
            'In Cloud mode, the provider can receive chat context, attachments, tool results and inspection images. Deleting local history does not recall copies sent to providers.'))
        cloud_notice.setObjectName("settingsDescription")
        cloud_notice.setWordWrap(True)
        cloud_notice.setAccessibleName(ui_text('Cloud privacy'))
        models.addWidget(cloud_notice)
        from app.ui.api_models import ApiModelsPanel
        window.api_models_panel = ApiModelsPanel(window.inference, window._ensure_cloud_ready)
        window.api_models_panel.catalog_changed.connect(window._sync_cloud_model_selector)
        models.addWidget(window.api_models_panel)
        models_page.addStretch()

        self._heading(skills, ui_text('Skills'), ui_text('Preview, install and manage skills here.'))
        window.skill_settings_page = SkillSettingsPage(window.service)
        window.skill_settings_page.catalog_changed.connect(window._skills_changed)
        window.skill_settings_page.close_requested.connect(self.hide)
        window.skill_settings_page.busy_changed.connect(window._settings_worker_busy)
        window.skill_settings_page.idle.connect(window._settings_worker_idle)
        if getattr(window.service, "skill_registry", None) is None:
            hint = QLabel(ui_text('Skill management is unavailable in this session.'))
            hint.setObjectName("settingsDescription")
            hint.setWordWrap(True)
            skills.addWidget(hint)
        skills.addWidget(window.skill_settings_page)
        skills.addStretch()

        self._heading(images, ui_text('Image Generation'), ui_text('Preferences for your next generated image.'))
        self.image_hint = FeedbackLabel()
        self.image_hint.setObjectName("settingsDescription")
        self.image_hint.setWordWrap(True)
        images.addWidget(self.image_hint)
        cloud = getattr(window.inference, "cloud", window.inference)
        window.image_settings_page = ImageSettingsPage(
            getattr(cloud, "image_settings", None), getattr(window.service, "select_image_settings", None))
        images.addWidget(window.image_settings_page)
        self._future(settings_group(images), "Transparent background", ui_text('Export images without a background'))
        images.addStretch()

        self._heading(appearance, ui_text('Appearance'), ui_text('Display and accessibility preferences.'))
        appearance_page = appearance
        self.theme_controls = ThemeControls(self, window, settings_group(appearance, ui_text('Theme')))
        appearance = settings_group(appearance_page)
        window.gui_language_selector = ScrollSafeComboBox()
        window.gui_language_selector.setAccessibleName(ui_text("GUI Language"))
        window.gui_language_selector.setAccessibleDescription(ui_text(
            "Changes interface text immediately. Auto follows your system language. Response Language is independent."))
        window.gui_language_selector.use_description_as_tooltip()
        for language in RESPONSE_LANGUAGES:
            label = ui_text("Auto (system language)") if language.code == "auto" else language.label
            window.gui_language_selector.addItem(label, language.code)
        self._row(appearance, ui_text('GUI Language'), ui_text('Interface display language · Remembered for this profile'), window.gui_language_selector)
        window.gui_language_hint = FeedbackLabel()
        window.gui_language_hint.setObjectName("settingsDescription")
        window.gui_language_hint.setWordWrap(True)
        appearance.addWidget(window.gui_language_hint)
        window.gui_language_selector.currentIndexChanged.connect(window._select_gui_language)
        window._sync_gui_language_selector()
        self.font_controls = FontControls(self, window, appearance)
        from app.ui.motion_settings import MotionControls
        self.motion_controls = MotionControls(self, window, appearance)
        self._future(appearance, "High contrast", ui_text('Increase contrast for easier reading'))
        appearance_page.addStretch()

        from app.ui.voice_settings import VoiceSettingsPage
        self._heading(voice, ui_text('Voice'), ui_text('Listening, devices and push to talk.'))
        window.voice_settings_page = VoiceSettingsPage(window.service)
        voice.addWidget(window.voice_settings_page)
        voice.addStretch()

        self._heading(about, ui_extra("About"), "")
        build = settings_group(about, "O.R.S.I.")
        for title, value in (
            (ui_extra("Version"), _APP_VERSION),
            (ui_extra("License"), "Apache 2.0"),
        ):
            label = QLabel(value)
            label.setObjectName("settingsLabel")
            label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            self._row(build, title, "", label)
        about.addStretch()

    def _future(self, layout, name, description):
        selector = self._placeholder(name)
        self.future_settings[name] = selector
        self._row(layout, ui_text(name), ui_text("{description} · Coming soon", description=description), selector)

    @staticmethod
    def _placeholder(name):
        selector = ScrollSafeComboBox()
        selector.addItem(ui_text('Coming soon'))
        selector.setEnabled(False)
        selector.setAccessibleName(ui_text(name))
        selector.setAccessibleDescription(ui_text('Placeholder. This setting is not implemented.'))
        selector.setToolTip(ui_text('Coming soon. This setting is not implemented.'))
        return selector

    @staticmethod
    def _heading(layout, title, hint):
        label = QLabel(title)
        label.setObjectName("settingsSectionTitle")
        layout.addWidget(label)
        layout.addSpacing(32)

    @staticmethod
    def _row(layout, title, hint, control, *, indent=0, separator=True,
             control_size=(280, 44)):
        return settings_row(layout, title, hint, control, indent=indent,
                            separator=separator, control_size=control_size)

    def paintEvent(self, event):  # noqa: N802
        painter = QPainter(self)
        tint = theme_color(self, "#090c15", "settings_bottom")
        tint.setAlpha(SETTINGS_BACKDROP_TINT_ALPHA)
        tint = theme_color(self, tint, "settings_overlay")
        painter.fillRect(self.rect(), tint)

    def fit_to_parent(self):
        parent = self.parentWidget()
        step = 1 if parent.width() < 900 else 2
        if self.settings_font_step != step:
            self.settings_font_step = step
            apply_theme_tree(self)
        self.setGeometry(parent.rect())
        self._fit_navigation()
        for widget, _ in self._chrome_widgets:
            widget.raise_()

    def showEvent(self, event):  # noqa: N802
        super().showEvent(event)
        owner = self.parentWidget()
        self.fit_to_parent()
        if self._backdrop_root is not None:
            return
        owner._cancel_voice_capture()
        root = owner._root
        self._backdrop_focus = owner.focusWidget()
        self._root_was_enabled = root.isEnabled()
        self._chrome_widgets = tuple((widget, widget.parentWidget())
                                     for widget in (owner.drag_strip, owner.window_controls))
        # Keep the same window-control instances sharp and active above the blur.
        for widget, _ in self._chrome_widgets:
            widget.setParent(self)
            widget.show()
            widget.raise_()
        owner._position_overlays()
        self._backdrop_root = root
        if root.graphicsEffect() is None:
            # Qt offsets a nested opacity effect while rendering the root blur.
            # Bypass the greeting fade until the backdrop effect is released.
            self._greeting_effect_was_enabled = owner.startup_greeting_opacity.isEnabled()
            owner.startup_greeting_opacity.setEnabled(False)
            self.backdrop_blur = BackdropBlurEffect(
                root, SETTINGS_BACKDROP_BLUR_RADIUS, smooth_radii={"an-idea": 32},
            )
            root.setGraphicsEffect(self.backdrop_blur)
        # The chat is behind a full-window view; keyboard focus must stay in Settings.
        root.setEnabled(False)
        self.navigation[self.pages.currentIndex()].setFocus()

    def _release_backdrop(self):
        root, self._backdrop_root = self._backdrop_root, None
        if root is None:
            return
        if self.backdrop_blur is not None and root.graphicsEffect() is self.backdrop_blur:
            root.setGraphicsEffect(None)
        self.backdrop_blur = None
        owner = self.parentWidget()
        if self._greeting_effect_was_enabled is not None:
            owner.startup_greeting_opacity.setEnabled(self._greeting_effect_was_enabled)
            self._greeting_effect_was_enabled = None
        for widget, parent in self._chrome_widgets:
            widget.setParent(parent)
            widget.show()
        self._chrome_widgets = ()
        root.setEnabled(self._root_was_enabled)
        owner._position_overlays()
        focus, self._backdrop_focus = self._backdrop_focus, None
        if focus is not None and not getattr(owner, "_closing", False):
            try:
                if focus.isVisible() and focus.isEnabled():
                    focus.setFocus()
            except RuntimeError:
                pass  # A profile transition may already have destroyed its editor.

    def _close_with_feedback(self):
        if not self._close_pending:
            self._close_pending = True
            self.close_button.pulse()

    def _finish_close(self):
        if self._close_pending:
            self.hide()

    def hideEvent(self, event):  # noqa: N802
        self._close_pending = False
        self.close_button.reset()
        self._release_backdrop()
        super().hideEvent(event)

    def resizeEvent(self, event):  # noqa: N802
        super().resizeEvent(event)
        if hasattr(self, "navigation"):
            self._fit_navigation()

    def keyPressEvent(self, event):  # noqa: N802
        if event.key() == Qt.Key.Key_Escape:
            self.hide()
            event.accept()
        else:
            super().keyPressEvent(event)


_STYLE = settings_control_style("QFrame#settingsPanel") + """
QFrame#settingsPanel {
    background: transparent; border: none; border-radius: 0;
}
QFrame#settingsPanel QWidget { font-family: Saira; color: #e4e5eb; }
QWidget#settingsPage, QStackedWidget, QScrollArea, QScrollArea > QWidget > QWidget {
    background: transparent; border: none;
}
QFrame#settingsPanel QLabel { background: transparent; border: none; }
QLabel#settingsHeading { font-size: 34px; font-weight: 400; }
QLabel#settingsSectionTitle { font-size: 20px; font-weight: 500; }
QLabel#settingName { font-size: 18px; font-weight: 500; }
QFrame#settingsPanel QLabel#conversationStatus { font-size: 14px; color: #d9dde5; }
QFrame#settingsPanel QLabel#settingsLabel, QLabel#settingsDescription { font-size: 14px; color: #d9dde5; }
QFrame#settingsDivider { background: $settingsLine; border: none; }
QFrame#settingRow { background: transparent; border: none; border-bottom: 1px solid $settingsLine; }
QFrame#settingRowPlain { background: transparent; border: none; }
QFrame#settingsPanel QPushButton#settingsNavigation { text-align: left; padding-left: 9px; font-size: 20px;
    border: none; border-radius: 5px; background: transparent; }
QFrame#settingsPanel QPushButton#settingsNavigation:hover { background: rgba(185, 197, 213, 17); }
QFrame#settingsPanel QPushButton#settingsClose { background: transparent; border: none; border-radius: 5px; padding: 0; }
QFrame#settingsPanel QPushButton#settingsClose:hover { background: rgba(255,255,255,18); }
QFrame#settingsPanel QPushButton#settingsClose:pressed { background: rgba(255,255,255,30); }
QFrame#settingsPanel QPushButton#notificationPreview { padding: 0; }
QFrame#settingsPanel QWidget#notificationSoundControl QComboBox { padding-right: 8px; }
QWidget#skillSettingsPage, QWidget#imageSettingsPage { background: transparent; }
QWidget#skillSettingsPage QLabel, QWidget#imageSettingsPage QLabel { font-size: 14px; }
QFrame#settingsPanel QLineEdit#greetingInput,
QWidget#skillSettingsPage QLineEdit { min-height: 24px; }
QFrame#settingsPanel QScrollBar:vertical { width: 5px; background: transparent; }
QFrame#settingsPanel QScrollBar::handle:vertical { background: #657385; border-radius: 2px; min-height: 24px; }
QFrame#settingsPanel QScrollBar::add-line:vertical, QFrame#settingsPanel QScrollBar::sub-line:vertical { height: 0; }
QFrame#settingsPanel QScrollBar::add-page:vertical, QFrame#settingsPanel QScrollBar::sub-page:vertical { background: transparent; }
""".replace("$settingsLine", SETTINGS_LINE)
