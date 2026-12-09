"""Personal profile controls shared by settings and the locked-profile login."""
from app.ui.localization import ui_extra, ui_text, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel, QLineEdit, QListWidget, QMenu, QPushButton, QScrollArea, QTabWidget, QTextEdit, QWidget, QFileDialog, QMessageBox

from pathlib import Path
import json

from app.ui.theme_runtime import apply_theme_style, theme_color
from PySide6.QtCore import QThread, Qt, Signal, Slot
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import (QAbstractItemView, QGridLayout, QHBoxLayout, QListWidgetItem, QSizePolicy, QStackedWidget, QVBoxLayout)

from app.ui.notification_settings import NotificationSwitch
from app.ui.inputs import CompactNumberInput, ScrollSafeComboBox
from app.ui.profile_layout import AdaptiveRow, CredentialPolicyChoice, FeedbackLabel, ProfileCard, ProfileTabBar
from app.ui.settings_motion import SettingsPageTransition
from app.ui.settings_style import SETTINGS_LINE, settings_control_style, settings_list_style
from app.ui.settings_layout import SettingsButton
from app.portable.identity import DEPLOYMENT_DISABLED, is_deployed_node
from app.runtime.cancellation import CancellationSource, TaskCancelled
from app.vault.credentials import CredentialPolicy
from app.vault.profiles import public_error
from app.vault.types import BackupPolicy, InvalidCredentials, VaultError


_STYLE = settings_control_style("QWidget#personalProfilePage", "QDialog#personalProfileDialog") + """
QWidget#personalProfilePage { background: transparent; }
QDialog#personalProfileDialog { background: #343f50; color: #e4e5eb; }
QDialog#personalProfileDialog QWidget { color: #e4e5eb; font-family: Saira; font-size: 14px; }
QDialog#personalProfileDialog QLabel, QWidget#personalProfilePage QLabel { background: transparent; }
QWidget#personalProfilePage QWidget { font-family: Saira; color: #e4e5eb; }
QWidget#personalProfilePage QPushButton#profileDataAction { padding: 8px 16px; }
QWidget#personalProfilePage QLabel#profileHeading { font-size: 26px; font-weight: 600; }
QWidget#personalProfilePage QLabel#profileName { font-size: 18px; font-weight: 500; }
QWidget#personalProfilePage QLabel#profileFeedback { font-size: 14px; color: #c4e3f6; }
QWidget#personalProfilePage QFrame#profileCard { background: rgba(25, 31, 42, 30); border: 1px solid $settingsLine; border-radius: 7px; }
QWidget#personalProfilePage QLabel#profileCardHeading { font-size: 20px; font-weight: 400; }
QWidget#personalProfilePage QLabel#profileHint { font-size: 14px; color: #b9c2d0; }
QWidget#personalProfilePage QRadioButton, QWidget#personalProfilePage QCheckBox { font-size: 14px; }
QWidget#personalProfilePage QTabWidget::pane { border: none; background: transparent; }
QWidget#personalProfilePage QTabBar, QWidget#personalProfilePage QTabWidget, QWidget#personalProfilePage QStackedWidget { background: transparent; border: none; }
QWidget#personalProfilePage QTabBar::tab { background: transparent; color: #ccd3de; border: none; border-bottom: 2px solid transparent; padding: 10px 12px; font-size: 14px; }
QWidget#personalProfilePage QTabBar::tab:selected { color: #f4f6fb; border-bottom-color: $settingsLine; }
QWidget#personalProfilePage QTabBar::tab:hover { background: rgba(185,197,213,12); }
QWidget#personalProfilePage QScrollArea, QWidget#personalProfilePage QScrollArea > QWidget > QWidget { background: transparent; border: none; }
QWidget#personalProfilePage QScrollBar:vertical { width: 5px; background: transparent; }
QWidget#personalProfilePage QScrollBar::handle:vertical { background: #657385; border-radius: 2px; min-height: 28px; }
QWidget#personalProfilePage QScrollBar::add-line:vertical, QWidget#personalProfilePage QScrollBar::sub-line:vertical { height: 0; }
QWidget#personalProfilePage QScrollBar::add-page:vertical, QWidget#personalProfilePage QScrollBar::sub-page:vertical { background: transparent; }
QWidget#personalProfilePage QLineEdit#profilePath { background: transparent; border: none; color: #bcc7d5; padding: 0; }
""".replace("$settingsLine", SETTINGS_LINE) + settings_list_style(
    "QWidget#personalProfilePage QListWidget#savedRecords",
)


_PANEL_STYLE = _STYLE + """
QDialog#personalProfileDialog QWidget { font-size: 16px; }
QDialog#personalProfileDialog QLabel#profileHeading { font-size: 28px; font-weight: 600; }
"""


_PROFILE_CHOICE_STYLE = _PANEL_STYLE + """
QDialog#personalProfileDialog QLabel#profileHeading { font-weight: 500; }
QDialog#personalProfileDialog QLabel#profileHint { color: #b9c2d0; }
QDialog#personalProfileDialog QLineEdit { font-size: 18px; border-radius: 8px; padding: 8px 10px; }
QDialog#personalProfileDialog QPushButton { padding: 6px 14px; }
QDialog#personalProfileDialog QPushButton#profileChoicePrimary {
    background: #3b5675; border-color: #686868; color: #f4f6fb; font-size: 18px; font-weight: 500;
}
QDialog#personalProfileDialog QPushButton#profileChoicePrimary:hover { background: #46658a; }
QDialog#personalProfileDialog QPushButton#profileChoicePrimary:pressed { background: #304761; }
"""


def profile_dialog(parent):
    dialog = QDialog(parent)
    dialog.setObjectName("personalProfileDialog")
    apply_theme_style(dialog, _STYLE)
    return dialog


def label(text):
    widget = QLabel(ui_text(text))
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setWordWrap(True)
    widget.setObjectName("settingsDescription")
    return widget


def secret(name):
    name = ui_text(name)
    widget = QLineEdit()
    widget.setEchoMode(QLineEdit.EchoMode.Password)
    widget.setAccessibleName(name)
    widget.setPlaceholderText(name)
    return widget


def combo(options):
    widget = ScrollSafeComboBox()
    for title, value in options:
        widget.addItem(ui_text(title), value)
    widget.setMinimumContentsLength(12)
    widget.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    widget.setMinimumWidth(0)
    return widget


def confirm(parent, title, text):
    return QMessageBox.question(parent, title, text, QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                                QMessageBox.StandardButton.Cancel) == QMessageBox.StandardButton.Yes


class ProfileChoice(QDialog):
    def __init__(self, manager, *, existing=False, parent=None):
        super().__init__(parent)
        self.setObjectName("personalProfileDialog")
        apply_theme_style(self, _PROFILE_CHOICE_STYLE)
        self.setWindowTitle(ui_text('Select personal profile') if existing else ui_text('Set up personal profile'))
        layout = QVBoxLayout(self)
        self.setFixedWidth(480)
        layout.setContentsMargins(32, 28, 32, 28)
        layout.setSpacing(18)
        heading = label(ui_text('Select personal profile') if existing else ui_text('Set up personal profile'))
        heading.setObjectName("profileHeading")
        heading.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(heading)
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setVerticalSpacing(10)
        self.mode = combo((("Local computer", "local"), ("Portable drive", "portable")))
        self.mode.setAccessibleName(ui_text('Storage mode'))
        self.encryption = QCheckBox(ui_text('Encrypt personal storage'))
        self.encryption.setChecked(True)
        self.location = QLineEdit(str(manager.default_location()))
        self.location.setAccessibleName(ui_text('Personal profile location'))
        browse = QPushButton(ui_text('Choose location…'))
        def choose():
            path = QFileDialog.getExistingDirectory(self, ui_text('Select existing profile') if existing else ui_text('Choose containing folder'))
            if path:
                self.location.setText(path if existing else str(Path(path) / "orsi-profile"))
        browse.clicked.connect(choose)
        location_row = QWidget()
        location_layout = QHBoxLayout(location_row)
        location_layout.setContentsMargins(0, 0, 0, 0)
        location_layout.addWidget(self.location, 1)
        location_layout.addWidget(browse)
        self.mode.currentIndexChanged.connect(lambda: self.location.setText(str(manager.default_location(self.mode.currentData()))))
        self.password, self.repeat = secret(ui_text('Profile password')), secret(ui_text('Repeat profile password'))
        self.quota = CompactNumberInput()
        self.quota.setRange(1, 1_000_000)
        self.quota.setValue(1)
        self.quota.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.quota.setAccessibleName(ui_text('Profile quota'))
        self.policy = combo((("Ask whenever cloud is selected", CredentialPolicy.ASK),
                             ("Allow explicitly saved encrypted credentials", CredentialPolicy.SAVED)))
        self.policy.setAccessibleName(ui_text('Credential policy'))
        form.addRow(ui_text('Storage'), self.mode)
        form.addRow(self.encryption)
        form.addRow(ui_text('Location'), location_row)
        self.mode.setFixedHeight(44)
        self.policy.setFixedHeight(44)
        for control in (self.location, self.password, self.repeat, browse):
            control.setFixedHeight(48)
        if existing:
            form.addRow(ui_text('Password'), self.password)
        if not existing:
            password_row = QWidget()
            password_layout = QVBoxLayout(password_row)
            password_layout.setContentsMargins(0, 0, 0, 0)
            password_layout.addWidget(self.password)
            password_layout.addWidget(self.repeat)
            form.addRow(ui_text('Password'), password_row)
            quota_row = QWidget()
            quota_layout = QHBoxLayout(quota_row)
            quota_layout.setContentsMargins(0, 0, 0, 0)
            quota_layout.addWidget(self.quota)
            quota_layout.addWidget(label(ui_text('GiB')))
            quota_layout.addStretch()
            form.addRow(label(ui_text('Quota (grows with usage)')))
            form.addRow(quota_row)
            form.addRow(ui_text('Credentials'), self.policy)
        layout.addLayout(form)
        self.storage_info = label(ui_text('Recommended: encrypted copies are protected while locked. Unencrypted profiles use session-only credentials. Saving a key always needs separate consent.'))
        self.storage_info.setObjectName("profileHint")
        layout.addWidget(self.storage_info)
        self.error = FeedbackLabel()
        layout.addWidget(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.setCenterButtons(True)
        primary = buttons.button(QDialogButtonBox.StandardButton.Ok)
        primary.setObjectName("profileChoicePrimary")
        primary.setMinimumWidth(144)
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setMinimumWidth(104)
        for button in buttons.buttons():
            button.setFixedHeight(48)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        def encryption_changed(enabled):
            for item in (self.password, self.repeat, self.quota):
                item.setEnabled(enabled)
            if not enabled:
                self.password.clear()
                self.repeat.clear()
                self.policy.setCurrentIndex(0)
            self.policy.setEnabled(enabled)
            self.storage_info.setText(ui_text('Recommended: encrypted copies are protected while locked. Saving a key always needs separate consent.')
                if enabled else ui_text('This profile stores personal data without encryption. Connection credentials remain session-only.'))
            self._fit_profile()
        self.encryption.toggled.connect(encryption_changed)
        self.finished.connect(lambda: (self.password.clear(), self.repeat.clear()))
        self.existing, self.selection = existing, None
        self._fit_profile()

    def _fit_profile(self):
        self.ensurePolished()
        layout = self.layout()
        layout.invalidate()
        self.resize(self.width(), layout.totalHeightForWidth(self.width()))
        layout.activate()

    def paintEvent(self, event):  # noqa: N802
        painter = QPainter(self)
        background = theme_color(self, "#090c15", "settings_bottom")
        painter.fillRect(self.rect(), theme_color(self, background, "dialog_surface"))

    def _accept(self):
        if not self.location.text().strip() or (self.encryption.isChecked() and
            (not self.password.text() or not self.existing and self.password.text() != self.repeat.text())):
            self.error.setText(ui_text('Choose a location and enter matching passwords.'))
            self._fit_profile()
            return
        self.selection = {"root": Path(self.location.text().strip()), "mode": self.mode.currentData(),
            "encrypted": self.encryption.isChecked(), "password": self.password.text().encode(),
            "quota_bytes": self.quota.value() * 1024**3, "credential_policy": str(self.policy.currentData())}
        self.accept()


class StorageInventoryWorker(QThread):
    def __init__(self, manager, parent):
        super().__init__(parent)
        self.manager = manager
        self.cancellation = CancellationSource()
        self.result = self.error = None

    def run(self):
        try:
            self.result = self.manager.usage(check_cancelled=self.cancellation.token.raise_if_cancelled)
        except TaskCancelled:
            pass
        except Exception as error:
            self.error = public_error(error)


class PersonalProfilePage(QWidget):
    transition_requested = Signal(object)
    rotation_requested = Signal(object)
    unlock_requested = Signal(object)
    reload_requested = Signal(object)
    login_layout_changed = Signal()

    def __init__(self, manager, window, *, message="", login=False, setup_required=False, location_error=None):
        super().__init__()
        self.setObjectName("personalProfilePage")
        apply_theme_style(self, _STYLE)
        self.manager, self.window = manager, window
        self.login = login
        self.setup_required = setup_required
        self.location_error = location_error
        self._inventory_worker = None
        self._inventory_current = False
        self._inventory_revoked = False
        self.compact_login = bool(login and not setup_required and location_error is None
                                  and manager.locator is not None and not manager.deletion_pending
                                  and not manager.profile_deleted)
        message = message or (public_error(location_error) if location_error is not None else "")
        self.tabbed = manager.active and not login and not manager.deletion_pending
        if manager.active:
            unregister = manager.session.register(stop=self._stop_inventory,
                drain=self._drain_inventory, clear=self._clear_private_controls)
            self.destroyed.connect(unregister)
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(0, 0, 6, 0)
        self.layout.setSpacing(8 if login else 12)
        if login:
            self.layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        if not login and not self.tabbed:
            heading = label(ui_text('Personal profile'))
            heading.setObjectName("profileHeading")
            self.layout.addWidget(heading)
            self.layout.addWidget(label(ui_text('Set up a profile to keep your personal storage and preferences together.')))
        self.summary = label("")
        self.summary.setAccessibleName(ui_text('Selected personal profile'))
        if login:
            self.summary.setObjectName("loginProfileSummary")
            self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            self.summary.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.layout.addWidget(self.summary)
        self.status = FeedbackLabel(message)
        self.status.setAccessibleName(ui_text('Personal profile status'))
        if setup_required:
            self.summary.hide()
            self.layout.addWidget(self.status)
            self.status.setVisible(bool(message))
            self.create_profile, = self._buttons(((ui_text('Create profile'), self._new),))
            self.create_profile.setObjectName("loginPrimary")
            self.create_profile.setFixedHeight(44)
            return
        if manager.deletion_pending:
            self.summary.setText(ui_text('Profile deletion is not finished.'))
            self.layout.addWidget(self.status)
            self.layout.addWidget(label(ui_text("Reconnect the profile's drives and close any other instance using its copies, then retry. O.R.S.I keeps track of the remaining locations until deletion completes.")))
            locations = QListWidget()
            locations.setAccessibleName(ui_text('Pending profile deletion locations'))
            locations.setTextElideMode(Qt.TextElideMode.ElideMiddle)
            locations.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            locations.setMaximumHeight(160)
            try:
                for path in manager.deletion_targets():
                    locations.addItem(str(path))
            except Exception as error:
                self.status.setText(ui_text(public_error(error)))
            self.layout.addWidget(locations)
            self._buttons(((ui_text('Retry profile deletion'), lambda: self.transition_requested.emit(
                lambda: self.manager.delete_current(consent=True))),))
            if not login:
                self.layout.addStretch()
            return
        if self.tabbed:
            self.layout.removeWidget(self.summary)
            self._workspace(message)
            return
        self.layout.addWidget(self.status)
        if login:
            self.status.setVisible(bool(message))
        else:
            self._buttons(((ui_text('New profile…'), self._new), (ui_text('Select existing…'), self._select)))
        if location_error is not None:
            self.create_profile, = self._buttons(((ui_text('Create profile'), self._new),))
            self.create_profile.setObjectName("loginPrimary")
            self.create_profile.setFixedHeight(44)
            self._buttons(((ui_text('Check location again'), lambda: self.transition_requested.emit(lambda: None)),))
        elif manager.locator is not None and not manager.active:
            self.password, self.recovery = secret(ui_text('Profile password')), secret(ui_text('Recovery key (optional)'))
            if login:
                self.password.setPlaceholderText(ui_text('Enter your profile password'))
                self.recovery.setPlaceholderText(ui_text('Or paste your recovery key'))
                fields = (("Password", self.password),) if self.compact_login else (
                    ("Password", self.password), ("Recovery key (optional)", self.recovery))
                for title, field in fields:
                    field.setFixedHeight(48)
                    caption = label(title)
                    caption.setObjectName("loginFieldLabel")
                    caption.setBuddy(field)
                    self.layout.addWidget(caption)
                    self.layout.addWidget(field)
            else:
                self.layout.addWidget(self.password)
                self.layout.addWidget(self.recovery)
            self.unlock_button, = self._buttons(((ui_text('Unlock profile') if manager.encrypted else ui_text('Open profile'), self._unlock),))
            if login:
                self.unlock_button.setObjectName("loginPrimary")
                self.unlock_button.setFixedHeight(44)
            self.password.returnPressed.connect(self._unlock)
            self.recovery.returnPressed.connect(self._unlock)
        if self.compact_login:
            self._login_more()
        if login:
            if not self.compact_login:
                self.layout.addSpacing(10)
                options = label(ui_text('Other profile options'))
                options.setObjectName("loginOptionsHeading")
                self.layout.addWidget(options)
            choices = QHBoxLayout()
            actions = (("Select existing…", self._select),) if location_error is not None else (
                ("New profile…", self._new), ("Select existing…", self._select))
            for title, action in actions:
                button = QPushButton(ui_text(title))
                button.setFixedHeight(40)
                button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
                button.clicked.connect(action)
                choices.addWidget(button, 1)
            self.layout.addLayout(choices)
        self._buttons(((ui_text('Use current unencrypted storage'), self._legacy),))
        if not login:
            if not is_deployed_node(self.manager.application_root):
                self._buttons(((ui_text('Deploy portable node…'), self._deploy_node),))
            self.layout.addStretch()
        self.refresh_summary()
        if message:
            self.status.setText(message)

    def _login_more(self):
        root = self.layout
        root.removeWidget(self.summary)
        self.more_button = QPushButton(ui_text('More'), self)
        self.more_button.setObjectName("loginMore")
        self.more_button.setCheckable(True)
        self.more_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.more_button.setAccessibleName(ui_text('More login options'))
        root.addWidget(self.more_button, 0, Qt.AlignmentFlag.AlignLeft)
        self.more_options = QWidget(self)
        self.more_options.setObjectName("loginMoreOptions")
        self.layout = QVBoxLayout(self.more_options)
        self.layout.setContentsMargins(0, 12, 0, 0)
        self.layout.setSpacing(12)
        caption = label(ui_text('Recovery key'))
        caption.setObjectName("loginFieldLabel")
        caption.setBuddy(self.recovery)
        self.recovery.setFixedHeight(48)
        self.layout.addWidget(caption)
        self.layout.addWidget(self.recovery)
        self.layout.addWidget(self.summary)
        root.addWidget(self.more_options)
        self.more_options.hide()
        self.more_button.toggled.connect(self._toggle_login_more)
        QWidget.setTabOrder(self.password, self.unlock_button)
        QWidget.setTabOrder(self.unlock_button, self.more_button)
        QWidget.setTabOrder(self.more_button, self.recovery)

    def _toggle_login_more(self, expanded):
        self.more_options.setVisible(expanded)
        self.more_button.setText(ui_text('Less') if expanded else ui_text('More'))
        if not expanded:
            self.recovery.clear()
        self.login_layout_changed.emit()

    def _workspace(self, message):
        outer = self.layout
        heading = label(ui_text('Personal profile'))
        heading.setObjectName("profileHeading")
        outer.addWidget(heading)
        self.subtitle = label(ui_text('Your profile, access and backups.'))
        outer.addWidget(self.subtitle)
        identity = QWidget()
        identity_box = QVBoxLayout(identity)
        identity_box.setContentsMargins(0, 0, 0, 0)
        identity_box.setSpacing(5)
        name = label(ui_text('Personal profile'))
        name.setObjectName("profileName")
        name.setToolTip(str(self.manager.locator.root))
        identity_box.addWidget(name)
        self.summary.deleteLater()
        self.summary = self._location_field()
        self.summary.setAccessibleName(ui_text('Selected personal profile'))
        identity_box.addWidget(self.summary)
        self.manage_profile = self._button(ui_text('Manage profile'), None)
        menu = QMenu(self.manage_profile)
        for title, action in (("New profile…", self._new), ("Select existing…", self._select),
                              ("Use current unencrypted storage", self._legacy)):
            menu.addAction(ui_text(title), action)
        menu.addSeparator()
        menu.addAction(ui_text("Delete profile…"), self._delete_profile)
        self.manage_profile.setMenu(menu)
        self.lock_profile = self._button(ui_text('Lock'), lambda: self.transition_requested.emit(self.manager.lock))
        actions = QWidget()
        action_box = QHBoxLayout(actions)
        action_box.setContentsMargins(0, 0, 0, 0)
        action_box.setSpacing(10)
        action_box.addWidget(self.manage_profile)
        action_box.addWidget(self.lock_profile)
        actions.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        summary = ProfileCard()
        self.summary_row = AdaptiveRow([identity, actions], threshold=650, trailing=True)
        summary.body.addWidget(self.summary_row)
        outer.addWidget(summary)
        outer.addWidget(self.status)
        self.tabs = QTabWidget()
        self.tabs.setTabBar(ProfileTabBar())
        self.tabs.setObjectName("profileTabs")
        self.tabs.setDocumentMode(True)
        self.tabs.tabBar().setDrawBase(False)
        self.tabs.setMinimumSize(0, 0)
        self.tabs.setAccessibleName(ui_text('Personal profile sections'))
        self.sections, self.section_layouts = {}, {}
        for title in ("Storage", "Cloud access", "Backups", "Security", "Data"):
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QScrollArea.Shape.NoFrame)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            content = QWidget()
            box = QVBoxLayout(content)
            box.setContentsMargins(0, 16, 6, 0)
            box.setSpacing(14)
            scroll.setWidget(content)
            self.tabs.addTab(scroll, ui_text(title))
            self.sections[title], self.section_layouts[title] = scroll, box
        self.tab_transition = SettingsPageTransition(self.tabs.findChild(QStackedWidget))
        outer.addWidget(self.tabs, 1)
        self._section("Storage")
        self._card(ui_text('Profile storage'), ui_text('Personal storage grows with usage, up to your quota.'))
        self.usage = label("")
        self.usage.setAccessibleName(ui_text('Storage usage'))
        self.layout.addWidget(self.usage)
        self._buttons(((ui_text('Refresh usage'), self._refresh_usage),))
        self.tabs.currentChanged.connect(self._inventory_visibility_changed)
        if self.manager.encrypted:
            self._quota_controls()
        self._card(ui_text('Automatic lock'))
        self._idle_controls()
        runtime = getattr(getattr(self.window, "service", None), "agent_runtime", None)
        if runtime is not None and "deploy.status" in runtime.registry.enabled_names:
            self._card(ui_text('Website publishing'), ui_text('Publish a website directly from a folder on your Desktop.'))
            self._buttons(((ui_text('Set up website publishing…'), self._configure_website),))
        if not is_deployed_node(self.manager.application_root):
            self._card(ui_text('Portable nodes'), ui_text('Create a fresh node or include a complete copy of this profile on another drive.'))
            self._buttons(((ui_text('Deploy portable node…'), self._deploy_node),))
        self._section("Cloud access")
        self._credential_controls()
        self._section("Backups")
        if self.manager.encrypted:
            self._card(ui_text('Encrypted backups'), ui_text('Keep an independent copy on another device to protect against disk loss.'))
            self._buttons(((ui_text('Create managed backup'), lambda: self._perform(lambda: self.manager.vault().backup(), "Encrypted backup verified.")),
                           (ui_text('Backup elsewhere…'), self._backup), (ui_text('Restore backup…'), self._restore)))
            self._card(ui_text('Managed retention'), ui_text('Applies only to backups managed by O.R.S.I.'))
            self._backup_retention_controls()
        else:
            self._card(ui_text('Encrypted backups'), ui_text('Encrypted backup creation and retention require an encrypted profile.'))
        self._section("Security")
        if self.manager.encrypted:
            self._card(ui_text('Profile password'), ui_text('Changing your password keeps existing profile data. Older backups retain their previous password.'))
            self._buttons(((ui_text('Change password…'), self._change_password),))
            if self.manager.vault().password_kdf_upgrade_available:
                self.kdf_upgrade_button, = self._buttons(((ui_text('Upgrade password derivation…'), self._upgrade_password_kdf),))
            self._buttons(((ui_text('Rotate vault keys…'), self._rotate_keys),))
            self._card(ui_text('Recovery key'), ui_text('Keep your recovery key somewhere accessible without this profile or its disk.'))
            self._buttons(((ui_text('Generate recovery key…'), self._recovery_key), (ui_text('Disable recovery key'), self._disable_recovery)))
        else:
            self._card(ui_text('Profile security'), ui_text('This profile stores personal data without encryption. Password and recovery controls require an encrypted profile.'))
        self._card(ui_text('Storage location'), ui_text('Relocation creates and verifies a copy before selecting it. The source remains intact.'))
        self.layout.addWidget(self._location_field())
        if self.manager.encrypted:
            self._buttons(((ui_text('Relocate verified copy…'), self._relocate),))
        self._section("Data")
        if self.manager.encrypted:
            self._card(ui_text('Import files and folders'), ui_text('Copy documents from anywhere on this computer or a connected drive into your current profile. Folder imports include subfolders. Originals stay unchanged.'))
            self._migration_controls()
            self._retention_controls()
        else:
            self._card(ui_text('Personal data'), ui_text('This profile uses unencrypted personal storage. Protected import, saved-record and cleanup controls require an encrypted profile.'))
        for box in self.section_layouts.values():
            box.addStretch()
        self.layout = outer
        self.status.setText(ui_text(message))

    def _section(self, name):
        self._section_box = self.section_layouts[name]

    def _location_field(self):
        path = str(self.manager.locator.root)
        field = QLineEdit(path)
        field.setObjectName("profilePath")
        field.setAccessibleName(ui_text('Personal profile location'))
        field.setReadOnly(True)
        field.setMinimumWidth(0)
        field.setToolTip(path)
        field.setCursorPosition(0)
        return field

    def _card(self, title, description=""):
        card = ProfileCard(title, description)
        self._section_box.addWidget(card)
        self.layout = card.body
        return card

    def show_section(self, name):
        self.tabs.setCurrentIndex(tuple(self.sections).index(name))

    def showEvent(self, event):  # noqa: N802
        super().showEvent(event)
        self._inventory_visibility_changed()

    def hideEvent(self, event):  # noqa: N802
        self._invalidate_inventory()
        super().hideEvent(event)

    def resizeEvent(self, event):  # noqa: N802
        if self.tabbed and hasattr(self, "summary_row"):
            compact = self.width() < 620
            self.subtitle.setVisible(not compact)
            self.summary.setVisible(not compact)
            self.manage_profile.setText(ui_text('Profile') if compact else ui_text('Manage profile'))
            self.summary_row.threshold = None if compact else 650
            self.summary_row.adapt()
        super().resizeEvent(event)

    def _button(self, title, action):
        button = SettingsButton(ui_text(title))
        button.setAccessibleName(ui_text(getattr(title, "source", title).removesuffix("…")))
        if action is not None:
            button.clicked.connect(action)
        return button

    def _clear_private_controls(self):
        if self.tabbed:
            self.tab_transition.cancel()
            self.window.settings_panel.page_transition.cancel()
        for widget in self.findChildren(QLineEdit):
            widget.clear()
        for widget in self.findChildren(QTextEdit):
            widget.clear()
        for widget in self.findChildren(QListWidget):
            widget.clear()
        for dialog in self.findChildren(QDialog):
            dialog.reject()

    def _buttons(self, actions):
        if not self.login:
            buttons = [self._button(title, action) for title, action in actions]
            self.layout.addWidget(AdaptiveRow(buttons))
            return buttons
        row = QVBoxLayout()
        buttons = []
        for title, action in actions:
            button = QPushButton(ui_text(title))
            button.setAccessibleName(ui_text(getattr(title, "source", title).removesuffix("…")))
            button.setFixedHeight(40)
            button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            button.clicked.connect(action)
            row.addWidget(button)
            buttons.append(button)
        self.layout.addLayout(row)
        return buttons

    def _form(self):
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.layout.addLayout(form)
        return form

    def refresh_summary(self):
        locator = self.manager.locator
        if self.manager.profile_deleted:
            self.summary.setText(ui_text('This profile and its recorded copies have been deleted.'))
            return
        if self.location_error is not None:
            self.summary.setText(ui_text('Previous profile location\n{value_0}', value_0=locator.root))
            return
        if self.login and locator is not None:
            self.summary.setText(ui_text('Profile Path:\n{value_0}', value_0=locator.root))
            return
        self.summary.setText(ui_text('Current unencrypted storage. Set up or select a personal profile here.') if locator is None else
            ui_text('{value_0} · {value_1} · {value_2}\n{value_3}', value_0=ui_extra('Local' if locator.mode == 'local' else 'Portable'), value_1=ui_extra('Encrypted' if locator.encrypted else 'Unencrypted'), value_2=ui_extra('Unlocked' if self.manager.active else 'Locked'), value_3=locator.root))
        if self.manager.bootstrap_error:
            self.summary.setText(ui_text('The saved profile selection could not be read. Select an existing profile to continue.'))

    def _perform(self, action, success="Saved.", *, password_only=False):
        try:
            action()
            self.status.setText(ui_text(success))
            return True
        except Exception as error:
            message = (ui_text('The current profile password is incorrect.')
                       if password_only and isinstance(error, InvalidCredentials) else ui_text(public_error(error)))
            self.status.setText(message)
            return False

    def _new(self):
        dialog = ProfileChoice(self.manager, parent=self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            selection, dialog.selection = dialog.selection, None
            self.transition_requested.emit(lambda: self.manager.create(**selection))

    def _select(self):
        dialog = ProfileChoice(self.manager, existing=True, parent=self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            selection, dialog.selection = dialog.selection, None
            selection.pop("quota_bytes")
            selection.pop("credential_policy")
            self.transition_requested.emit(lambda: self.manager.select(**selection))

    def _unlock(self):
        password, key = self.password.text().encode(), self.recovery.text().strip()
        manager = self.manager
        self.password.clear()
        self.recovery.clear()
        def unlock(on_authenticated, check_cancelled):
            manager.unlock(password if not key else None, recovery_key=bytes.fromhex(key) if key else None,
                           on_authenticated=on_authenticated, check_cancelled=check_cancelled)
        self.unlock_requested.emit(unlock)

    def _legacy(self):
        if confirm(self, ui_text('Use unencrypted storage'), ui_text('Open the existing unencrypted personal storage? No data will be copied or merged.')):
            self.transition_requested.emit(self.manager.use_legacy)

    def _deploy_node(self):
        if is_deployed_node(self.manager.application_root):
            self.status.setText(DEPLOYMENT_DISABLED)
            return
        from app.ui.portable_deployment import PortableDeploymentDialog
        dialog = PortableDeploymentDialog(self.manager, self.window, self)
        dialog.exec()

    def _configure_website(self):
        from app.ui.website_deployment import configure_website
        runtime = self.window.service.agent_runtime
        deployment = runtime.registry.resolve("deploy.status").service
        if configure_website(self, deployment, busy=lambda: self.window.thread is not None):
            self.status.setText(ui_text("Website publishing is ready. Ask O.R.S.I. to preview the website."))

    def _delete_profile(self):
        try:
            targets = self.manager.deletion_targets()
        except Exception as error:
            self.status.setText(ui_text(public_error(error)))
            return
        dialog = profile_dialog(self)
        dialog.setWindowTitle(ui_text('Delete profile permanently'))
        dialog.resize(620, 510)
        box = QVBoxLayout(dialog)
        box.addWidget(label(ui_text('Permanently delete this profile and every recorded backup or older copy below. This removes its saved credentials, conversations, images, imported documents, settings and managed backups.')))
        locations = QListWidget()
        locations.setAccessibleName(ui_text('Profile locations to delete'))
        locations.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        locations.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        for target in targets:
            locations.addItem(str(target))
        box.addWidget(locations, 1)
        extras = set()
        include = QPushButton(ui_text('Include another backup or copy…'))
        feedback = FeedbackLabel()
        def choose_copy():
            path = QFileDialog.getExistingDirectory(dialog, ui_text('Choose another copy of this profile'))
            if not path:
                return
            try:
                chosen = extras | {Path(path).absolute()}
                targets = self.manager.deletion_targets(extra_roots=chosen)
                extras.update(chosen)
                locations.clear()
                for target in targets:
                    locations.addItem(str(target))
                feedback.setText("")
            except Exception as error:
                feedback.setText(ui_text(public_error(error)))
        include.clicked.connect(choose_copy)
        box.addWidget(include, 0, Qt.AlignmentFlag.AlignLeft)
        box.addWidget(feedback)
        box.addWidget(label(ui_text('Imported source files and copies you exported elsewhere are separate files. Type DELETE to confirm permanent deletion.')))
        confirmation = QLineEdit()
        confirmation.setAccessibleName(ui_text('Confirm profile deletion'))
        confirmation.setPlaceholderText("DELETE")
        box.addWidget(confirmation)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        remove = buttons.addButton("Delete profile permanently", QDialogButtonBox.ButtonRole.DestructiveRole)
        remove.setEnabled(False)
        confirmation.textChanged.connect(lambda text: remove.setEnabled(text == "DELETE"))
        remove.clicked.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setDefault(True)
        box.addWidget(buttons)
        if dialog.exec() == QDialog.DialogCode.Accepted and confirmation.text() == "DELETE":
            self.transition_requested.emit(lambda: self.manager.delete_current(consent=True, extra_roots=tuple(extras)))

    def _storage_visible(self):
        return self.tabbed and self.isVisible() and self.tabs.currentWidget() is self.sections["Storage"]

    def _inventory_visibility_changed(self, *_):
        if self._storage_visible():
            if not self._inventory_current:
                self._refresh_usage()
        else:
            self._invalidate_inventory()

    def _invalidate_inventory(self):
        self._inventory_current = False
        if self._inventory_worker is not None:
            self._inventory_worker.cancellation.cancel()

    def _stop_inventory(self):
        self._inventory_revoked = True
        self._invalidate_inventory()

    def _drain_inventory(self):
        if self._inventory_worker is not None and not self._inventory_worker.wait(30000):
            raise RuntimeError("Storage inventory is still stopping.")

    def _refresh_usage(self):
        if self._inventory_revoked or not self._storage_visible() or self._inventory_worker is not None:
            return
        self.usage.setText(ui_extra('Calculating storage usage…'))
        self._inventory_worker = StorageInventoryWorker(self.manager, self)
        self._inventory_worker.finished.connect(self._inventory_finished)
        self._inventory_worker.start()

    @Slot()
    def _inventory_finished(self):
        worker, self._inventory_worker = self._inventory_worker, None
        worker.deleteLater()
        if self._inventory_revoked or not self._storage_visible():
            return
        if worker.cancellation.token.is_cancelled:
            self._refresh_usage()
            return
        self._inventory_current = True
        if worker.error is not None:
            self.usage.setText(ui_text(worker.error))
            return
        usage = worker.result

        def size(value):
            return f"{value / 1024**3:.2f} GiB"

        quota = " / " + size(usage["quota"]) + " quota" if usage["quota"] else ""
        self.usage.setText(ui_text('Application/runtime: {value_0}\nModels: {value_1}\nPersonal storage: {value_2}{value_3}\nDisk free space: {value_4}',
            value_0=size(usage["application"]), value_1=size(usage["models"]),
            value_2=size(usage["personal"]), value_3=quota, value_4=size(usage["free"])))

    def _idle_controls(self):
        settings = self.manager.settings().load({})
        minutes = settings.get("idle_lock_minutes", 0)
        self.idle_controls = QWidget(self)
        row = QHBoxLayout(self.idle_controls)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(10)
        self.idle_toggle = NotificationSwitch(self.idle_controls)
        self.idle_toggle.setAccessibleName(ui_text('Idle lock'))
        self.idle_toggle.setAccessibleDescription(ui_text('Turn automatic idle locking on or off, then save idle lock.'))
        self.idle_toggle.setChecked(minutes > 0)
        self.idle = CompactNumberInput(self.idle_controls)
        self.idle.setRange(1, 1440)
        self.idle.setValue(minutes or 5)
        self.idle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.idle.setAccessibleName(ui_text('Idle lock minutes'))
        self.idle.setToolTip(ui_text('Minutes of inactivity before locking (1–1440)'))
        self.idle.setEnabled(self.idle_toggle.isChecked())
        self.idle_toggle.toggled.connect(self.idle.setEnabled)
        self.idle_save = SettingsButton(ui_text('Save idle lock'), self.idle_controls)
        self.idle_save.setMinimumWidth(128)
        self.idle_save.clicked.connect(self._save_idle_lock)
        title = label(ui_text('Idle lock'))
        title.setBuddy(self.idle_toggle)
        for widget in (title, self.idle_toggle, self.idle, label(ui_text('minutes')), self.idle_save):
            row.addWidget(widget)
        row.addStretch()
        self.layout.addWidget(self.idle_controls)
        if self.manager.encrypted:
            self.guidance = QCheckBox(ui_text('Show profile storage recommendations'))
            self.guidance.setChecked(not settings.get("storage_guidance_dismissed", False))
            self.guidance.toggled.connect(lambda enabled: self._perform(
                lambda: self.manager.configure(storage_guidance_dismissed=not enabled)))
            self.layout.addWidget(self.guidance)

    def _save_idle_lock(self):
        self.idle.interpretText()
        minutes = self.idle.value() if self.idle_toggle.isChecked() else 0
        self._perform(lambda: self.manager.configure(idle_lock_minutes=minutes),
                      "Idle lock saved." if minutes else "Idle lock disabled.")

    def _credential_controls(self):
        if not self.manager.encrypted:
            self._card(ui_text('Session credentials'), ui_text('Enter a key when selecting Cloud. It is released on leaving Cloud, closing this profile or exiting. Saved credentials require an encrypted profile.'))
            return
        self._buttons(((ui_text('Review retained credential imports…'), lambda: self._originals(credentials_only=True)),))
        self.provider = getattr(self.window.inference, "credential_provider", None)
        self.connection = getattr(self.window.inference, "connection_id", "cloud-chat")
        if self.provider is None:
            self._card(ui_text('Cloud connection unavailable'), ui_text('Configure a cloud connection in Models before saving credentials here.'))
            return
        self.credential_status = label("")
        self.credential_status.setAccessibleName(ui_text('Saved cloud API key status'))
        self._section_box.addWidget(self.credential_status)
        self._card(ui_text('Connection policy'), ui_text('Choose how O.R.S.I uses your saved key.'))
        self.policy = CredentialPolicyChoice()
        policy = self.provider.policy(self.connection) if self.provider else CredentialPolicy.ASK
        self.policy.setCurrentIndex(0 if policy == CredentialPolicy.ASK else 1)
        self.policy.setEnabled(self.manager.encrypted and self.provider is not None)
        self.policy.setAccessibleName(ui_text('Cloud credential policy'))
        self.policy_save = self._button(ui_text('Apply policy'), self._policy)
        self.layout.addWidget(AdaptiveRow([self.policy, self.policy_save], trailing=True))
        self._card(ui_text('Saved credential'))
        self.kind = combo((("API key", "api_key"), ("Login token", "login_token"),
                           ("Access token", "access_token"), ("Refresh token", "refresh_token")))
        self.kind.setAccessibleName(ui_text('Credential type'))
        self.kind.setMaximumWidth(240)
        self.kind.setFixedHeight(36)
        self.key = secret(ui_text('New connection credential'))
        self.key.setPlaceholderText(ui_text('Paste a replacement key'))
        self.key.setFixedHeight(36)
        self.consent = QCheckBox(ui_text('Save this credential encrypted in this profile'))
        self.consent.setEnabled(self.manager.encrypted)
        form = self._form()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        form.setVerticalSpacing(12)
        form.addRow(ui_text('Credential type'), self.kind)
        self.key_caption = label(ui_text('Replace API key'))
        self.key_caption.setBuddy(self.key)
        form.addRow(self.key_caption, self.key)
        self._refresh_credential_status()
        self.credential_save = self._button(ui_text('Save credential'), self._save_key)
        self.credential_delete = self._button(ui_text('Delete saved key'), self._delete_key)
        self.credential_save.setToolTip(ui_text('Save this value encrypted and apply the selected connection policy.'))
        credential_actions = QWidget()
        buttons = QHBoxLayout(credential_actions)
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.setSpacing(12)
        buttons.addWidget(self.credential_save)
        buttons.addWidget(self.credential_delete)
        credential_actions.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.layout.addWidget(AdaptiveRow([self.consent, credential_actions], trailing=True))
        self._buttons(((ui_text('Import credential…'), self._import_key),))
        self.kind.currentIndexChanged.connect(self._credential_kind_changed)
        self.manager.session.register(clear=lambda: (self.key.clear(), self.consent.setChecked(False)))

    def _credential_kind_changed(self):
        api_key = self.kind.currentData() == "api_key"
        self.key_caption.setText(ui_text('Replace API key') if api_key else ui_text('New token value'))
        self.key.setPlaceholderText(ui_text('Paste a replacement key') if api_key else ui_text('Paste a token'))
        self.credential_delete.setText(ui_text('Delete saved key') if api_key else ui_text('Delete saved token'))

    def _refresh_credential_status(self):
        saved = self.provider.has_saved_api_key(self.connection)
        policy = self.provider.policy(self.connection)
        self.credential_status.setText(ui_text('No API key is saved for this cloud connection in this profile.') if not saved else
            ui_text('API key saved encrypted · Automatic use enabled.') if policy == CredentialPolicy.SAVED else
            ui_text('API key saved encrypted · Ask mode: choose whether to use it when selecting Cloud.'))

    def _policy(self):
        if self.provider:
            self._perform(lambda: (self.provider.configure(self.connection, self.policy.currentData()),
                self.manager.configure(credential_policy=str(self.policy.currentData())),
                self._refresh_credential_status()), "Credential policy saved. No new credential was saved.")

    def _save_key(self):
        value = self.key.text()
        self.key.clear()
        consent = self.consent.isChecked()
        self.consent.setChecked(False)
        if self.provider:
            kind, policy = self.kind.currentData(), self.policy.currentData()
            def save():
                # Validate and save first: denied consent/invalid input must not
                # enable use of a previously saved credential.
                self.provider.save(self.connection, value, consent=consent, kind=kind)
                self.provider.configure(self.connection, policy)
                self.manager.configure(credential_policy=str(policy))
                self._refresh_credential_status()
            message = (ui_text('Credential saved encrypted. Cloud will still ask because the selected policy is Ask whenever cloud is selected.')
                if policy == CredentialPolicy.ASK else ui_text('Credential saved encrypted. Cloud will use the saved API key for this connection.'))
            if kind != "api_key":
                message = ui_text('Token saved encrypted with the selected policy. Cloud chat requires a separately saved API key.')
            self._perform(save, message)

    def _delete_key(self):
        if self.provider and confirm(self, ui_text('Delete credential'), ui_text('Delete this saved credential and end its connection session? Older backups may retain it.')):
            self._perform(lambda: (self.provider.delete_saved(self.connection, kind=self.kind.currentData()),
                self._refresh_credential_status()))

    def _import_key(self):
        if self.provider is None:
            return
        source, _ = QFileDialog.getOpenFileName(self, ui_text('Import credential without displaying its value'), "", "Credential JSON (*.json)")
        if not source:
            return
        remove_field = self._choose_credential_cleanup()
        if remove_field is None:
            return
        from app.vault.migration import prepare_credential_import, apply_credential_import
        kind, connection, policy = self.kind.currentData(), self.connection, self.policy.currentData()
        self.consent.setChecked(False)
        def migrate():
            plan = prepare_credential_import(source, connection, kind, consent=True)
            result = apply_credential_import(self.manager.session, plan, remove_field=remove_field, replace=True)
            # Reload revokes this page's old provider before importing. Configure
            # the renewed session; the rebuilt app loads the same persisted policy.
            from app.vault.credentials import CredentialProvider
            CredentialProvider(self.manager.session).configure(connection, policy)
            self.manager.configure(credential_policy=str(policy))
            return result
        self.reload_requested.emit(migrate)

    def _choose_credential_cleanup(self):
        dialog = profile_dialog(self)
        dialog.setWindowTitle(ui_text('Import credential'))
        layout = QVBoxLayout(dialog)
        layout.addWidget(label(ui_text(
            'The selected credential will be saved encrypted in this profile. Removing its field from the source '
            'cannot guarantee physical erasure.')))
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        remove = buttons.addButton(ui_text('Import and remove this field'), QDialogButtonBox.ButtonRole.DestructiveRole)
        keep = buttons.addButton(ui_text('Import and keep the original'), QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setDefault(True)
        keep.clicked.connect(dialog.accept)
        remove.clicked.connect(lambda: dialog.done(2))
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        result = dialog.exec()
        if result == QDialog.DialogCode.Rejected:
            return None
        return result == 2

    def _quota_controls(self):
        self.quota_controls = QWidget(self)
        row = QHBoxLayout(self.quota_controls)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(10)
        self.quota = CompactNumberInput(self.quota_controls)
        self.quota.setRange(1, 1_000_000)
        self.quota.setValue(max(1, (self.manager.vault().quota_bytes + 1024**3 - 1) // 1024**3))
        self.quota.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.quota.setAccessibleName(ui_text('Profile quota'))
        self.quota.setToolTip(ui_text('Personal storage quota in GiB (1–1,000,000)'))
        self.quota_save = SettingsButton(ui_text('Change quota'), self.quota_controls)
        self.quota_save.setMinimumWidth(128)
        self.quota_save.clicked.connect(self._save_quota)
        title = label(ui_text('Profile quota'))
        title.setBuddy(self.quota)
        for widget in (title, self.quota, label(ui_text('GiB')), self.quota_save):
            row.addWidget(widget)
        row.addStretch()
        self.layout.addWidget(self.quota_controls)

    def _save_quota(self):
        self.quota.interpretText()
        if self._perform(lambda: self.manager.vault().set_quota(self.quota.value() * 1024**3), "Profile quota saved."):
            self._invalidate_inventory()
            self._refresh_usage()
            self.status.setText(ui_text('Profile quota saved.'))

    def _current_credential_fields(self, layout):
        layout.addWidget(label(ui_text('Enter your current profile password or recovery key.')))
        password = secret(ui_text('Current profile password'))
        recovery = secret(ui_text('Current recovery key'))
        layout.addWidget(password)
        layout.addWidget(recovery)
        return password, recovery

    def _read_current_credentials(self, fields):
        password, recovery = fields[0].text(), fields[1].text().strip()
        if bool(password) == bool(recovery):
            self.status.setText(ui_text('Enter your current profile password or recovery key.'))
            return None
        if password:
            return {"current_password": password.encode()}
        try:
            return {"recovery_key": bytes.fromhex(recovery)}
        except ValueError:
            self.status.setText(ui_text('Enter a valid recovery key.'))
            return None

    def _change_password(self):
        dialog = profile_dialog(self)
        dialog.setWindowTitle(ui_text('Change profile password'))
        layout = QVBoxLayout(dialog)
        fields = self._current_credential_fields(layout)
        first, second = secret(ui_text('New profile password')), secret(ui_text('Repeat new password'))
        layout.addWidget(first)
        layout.addWidget(second)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        layout.addWidget(buttons)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        credentials = self._read_current_credentials(fields) if accepted else None
        value, confirmation = first.text().encode(), second.text().encode()
        for field in (*fields, first, second):
            field.clear()
        if credentials is None:
            return
        if not value or value != confirmation:
            self.status.setText(ui_text('Enter matching new passwords.'))
            return
        self._perform(lambda: self.manager.vault().change_password(value, **credentials),
                      "Password changed. Older backups keep their previous password.")

    def _upgrade_password_kdf(self):
        password = self._prompt_for_current_password(ui_text('Upgrade password derivation'), ui_text(
            'This upgrades password derivation to at least 256 MiB and three passes using your current password. '
            'It rewraps the existing data keys. A previously copied header can still unlock those keys with '
            'its matching credential. Rotate vault keys creates new data keys.'))
        if password is None:
            return
        if self._perform(lambda: self.manager.vault().upgrade_password_kdf(current_password=password),
                         "Password derivation is up to date.", password_only=True):
            self.kdf_upgrade_button.setEnabled(False)

    def _rotate_keys(self):
        dialog = profile_dialog(self)
        dialog.setWindowTitle(ui_text('Rotate vault keys'))
        layout = QVBoxLayout(dialog)
        layout.addWidget(label(ui_text(
            'Create a profile with new encryption keys in a new directory. The old profile and its backups '
            'remain accessible with their original credentials. Set up a new recovery key after signing in.')))
        current = secret(ui_text('Current profile password'))
        new = secret(ui_text('New profile password'))
        repeated = secret(ui_text('Repeat new password'))
        for field in (current, new, repeated):
            layout.addWidget(field)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText(ui_text('Choose destination…'))
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        current_password, new_password, confirmation = (field.text().encode() for field in (current, new, repeated))
        for field in (current, new, repeated):
            field.clear()
        if not accepted:
            return
        if not current_password or not new_password or new_password != confirmation or new_password == current_password:
            self.status.setText(ui_text('Enter your current password and a different matching new password.'))
            return
        destination = self._destination(ui_text('Rotate vault keys'))
        if destination:
            self.rotation_requested.emit(lambda: self.manager.rotate_keys(
                destination, current_password=current_password, new_password=new_password))

    def _prompt_for_current_password(self, title, explanation):
        dialog = profile_dialog(self)
        dialog.setWindowTitle(title)
        layout = QVBoxLayout(dialog)
        layout.addWidget(label(explanation))
        current = secret(ui_text('Current profile password'))
        layout.addWidget(current)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText(title)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        password = current.text().encode() if accepted else None
        current.clear()
        if accepted and not password:
            self.status.setText(ui_text('Enter your current profile password.'))
        return password or None

    def _recovery_key(self):
        password = self._prompt_for_current_password(ui_text('Generate recovery key'), ui_text(
            'Enter your current profile password. If you only have a recovery key, change your password first.'))
        if password is None:
            return

        def show():
            key = self.manager.vault().generate_recovery_key(current_password=password)
            dialog = profile_dialog(self)
            dialog.setWindowTitle(ui_text('Save your recovery key separately'))
            layout = QVBoxLayout(dialog)
            layout.addWidget(label(ui_text('This new key replaces the previous recovery key. Keep a copy somewhere accessible without this profile or its disk. Anyone with this key can unlock this profile. There is no password-reset backdoor.')))
            value = QLineEdit(key.hex())
            value.setReadOnly(True)
            value.setAccessibleName(ui_text('Recovery key'))
            layout.addWidget(value)
            export = QPushButton(ui_text('Export recovery key outside profile…'))
            layout.addWidget(export)
            def save():
                path, _ = QFileDialog.getSaveFileName(dialog, ui_text('Save independent recovery key'), "orsi-recovery-key.txt")
                if path:
                    target = Path(path).absolute()
                    if any(target.is_relative_to(root) for root in self.manager.known_roots):
                        raise VaultError("Choose an independent location outside profile storage.")
                    from app.vault.files import atomic_write
                    atomic_write(target, (key.hex() + "\n").encode())
            export.clicked.connect(lambda: self._perform(save, "Recovery key exported outside the profile."))
            close = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
            close.rejected.connect(dialog.reject)
            layout.addWidget(close)
            dialog.exec()
            value.clear()
        self._perform(show, "Recovery key created. Keep its copy independently accessible.", password_only=True)

    def _disable_recovery(self):
        password = self._prompt_for_current_password(ui_text('Disable recovery'), ui_text(
            'Enter your current profile password to disable recovery. Older backups may still accept the recovery key.'))
        if password is not None:
            self._perform(lambda: self.manager.vault().disable_recovery(current_password=password),
                          "Recovery key disabled.", password_only=True)

    def _destination(self, title):
        title = ui_text(title)
        from PySide6.QtWidgets import QInputDialog
        from uuid import uuid4
        parent = QFileDialog.getExistingDirectory(self, ui_text("{title} · choose containing folder", title=title), str(self.manager.locator.root.parent))
        if not parent:
            return None
        name, accepted = QInputDialog.getText(self, title, ui_text('Name for the new directory (must not exist):'),
            text="orsi-profile-" + uuid4().hex[:8])
        name = name.strip()
        if not accepted or not name:
            return None
        if Path(name).name != name or name in {".", ".."}:
            self.status.setText(ui_text('Enter a new directory name without a path.'))
            return None
        return Path(parent).absolute() / name

    def _backup(self):
        path = self._destination("Encrypted backup")
        if path:
            self._perform(lambda: self.manager.backup(path),
                          "Encrypted backup verified. This independent copy has its own retention.")

    def _restore(self):
        # Available while unlocked here; locked recovery also exposes this control below.
        restore_dialog(self, self.manager, self.transition_requested.emit)

    def _relocate(self):
        mode, accepted = choose_mode(self)
        if not accepted:
            return
        path = self._destination("Relocate personal profile")
        if path and confirm(self, ui_text('Relocate verified copy'), ui_text('Create and verify a copy, then select it? The source and independent backups remain intact; this does not synchronize them.')):
            self.transition_requested.emit(lambda: self.manager.relocate(path, mode=mode))

    def _migration_controls(self):
        self._buttons(((ui_text('Import files…'), self._import_copy), (ui_text('Import folder…'), self._import_folder)))
        self.layout.addWidget(label(ui_text('Moving from another O.R.S.I installation? Import its saved settings, conversations or personal data.')))
        actions = QWidget()
        actions.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred)
        buttons = QVBoxLayout(actions)
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.setSpacing(12)
        for title, action in ((ui_text('Import from another O.R.S.I.…'), self._migrate),
                              (ui_text('Review retained originals…'), self._originals)):
            button = self._button(title, action)
            button.setObjectName("profileDataAction")
            policy = button.sizePolicy()
            policy.setHorizontalPolicy(QSizePolicy.Policy.Expanding)
            button.setSizePolicy(policy)
            buttons.addWidget(button)
        self.layout.addWidget(actions)

    def _migrate(self):
        from app.vault.migration import CATEGORIES, prepare_migration, apply_migration
        dialog = profile_dialog(self)
        dialog.setWindowTitle(ui_text('Import from another O.R.S.I installation'))
        dialog.resize(680, 580)
        outer = QVBoxLayout(dialog)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        content = QWidget()
        layout = QVBoxLayout(content)
        scroll.setWidget(content)
        outer.addWidget(scroll)
        layout.addWidget(label(ui_text('Bring saved data from a previous O.R.S.I installation into your current profile. To add ordinary documents instead, cancel and use Import files or Import folder in the Data tab.')))
        def folder_field(box, title, value, picker_title):
            field = QLineEdit(value)
            field.setMinimumWidth(0)
            field.setAccessibleName(title)
            caption = label(title)
            caption.setBuddy(field)
            box.addWidget(caption)
            row = QHBoxLayout()
            row.addWidget(field, 1)
            browse = QPushButton(ui_text('Browse…'))
            browse.setAccessibleName("Browse for " + title.lower())
            def choose():
                path = QFileDialog.getExistingDirectory(dialog, ui_text(picker_title), field.text() or str(Path.home()))
                if path:
                    field.setText(path)
            browse.clicked.connect(choose)
            row.addWidget(browse)
            box.addLayout(row)
            return field
        source = folder_field(layout, "Previous O.R.S.I application folder", "", "Choose the previous O.R.S.I application folder")
        source.setPlaceholderText(ui_text('Choose the previous O.R.S.I folder'))
        layout.addWidget(label(ui_text('Select what to import. Conversations become saved archives.')))
        checks = {}
        for name, title in CATEGORIES.items():
            checks[name] = QCheckBox(ui_text(title))
            layout.addWidget(checks[name])
        skills_group = QWidget()
        skills_layout = QVBoxLayout(skills_group)
        skills_layout.setContentsMargins(0, 0, 0, 0)
        skills = folder_field(skills_layout, "Personal skills folder", str(Path.home() / ".orsi/skills"), "Choose the personal skills folder")
        layout.addWidget(skills_group)
        skills_group.hide()
        checks["skills"].toggled.connect(skills_group.setVisible)
        replace = QCheckBox(ui_text('Replace matching selected settings or records already in this profile'))
        layout.addWidget(replace)
        layout.addWidget(label(ui_text('Import verifies every selected copy before reporting completion. Originals stay unchanged; you can review their exact locations and choose cleanup separately afterward.')))
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        import_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
        import_button.setText(ui_text('Import selected data'))
        def update_import():
            selected = {name for name, check in checks.items() if check.isChecked()}
            import_button.setEnabled(bool(selected) and (bool(source.text().strip()) or selected == {"skills"})
                                     and ("skills" not in selected or bool(skills.text().strip())))
        source.textChanged.connect(update_import)
        skills.textChanged.connect(update_import)
        for check in checks.values():
            check.toggled.connect(update_import)
        update_import()
        outer.addWidget(buttons)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            categories = tuple(name for name, check in checks.items() if check.isChecked())
            root, skills_root, replacement = source.text().strip(), skills.text().strip(), replace.isChecked()
            def migrate():
                if set(categories) != {"skills"} and not Path(root).is_dir():
                    raise VaultError("Choose an existing O.R.S.I application folder.")
                plan = prepare_migration(root, categories, skills_root=Path(skills_root))
                if not plan.writes:
                    raise VaultError("No matching saved data was found in the selected folders.")
                apply_migration(self.manager.session, plan, replace=replacement)
            self.reload_requested.emit(migrate)

    def _import_copy(self):
        title = "Select files to copy into your profile; originals stay unchanged"
        if self.manager.guidance():
            title = "Recommended: " + title
        sources, _ = QFileDialog.getOpenFileNames(self, title, str(Path.home()))
        if not sources:
            return
        def copy():
            from app.vault.migration import prepare_file_import, apply_migration
            plan = prepare_file_import(sources)
            apply_migration(self.manager.session, plan)
        self.reload_requested.emit(copy)

    def _import_folder(self):
        source = QFileDialog.getExistingDirectory(self, ui_text('Choose a folder to copy into your profile, including subfolders'), str(Path.home()))
        if not source:
            return
        def copy():
            from app.vault.migration import prepare_folder_import, apply_migration
            apply_migration(self.manager.session, prepare_folder_import(source))
        self.reload_requested.emit(copy)

    def _originals(self, *, credentials_only=False):
        from app.vault.migration import retained_originals, retained_credential_fields, cleanup_originals
        dialog = profile_dialog(self)
        dialog.setWindowTitle(ui_text('Retained credential imports') if credentials_only else ui_text('Retained plaintext originals'))
        dialog.resize(720, 430)
        layout = QVBoxLayout(dialog)
        layout.addWidget(label(ui_text(
            'Review credentials that were imported from plaintext. Cleanup removes only the selected JSON field '
            'and cannot guarantee physical erasure.') if credentials_only else ui_text(
            'These originals remain outside the profile. Select specific originals to remove. Credential cleanup '
            'removes only its imported JSON field. Exports and independent backups are not swept. Deletion does '
            'not guarantee physical erasure on an SSD.')))
        listing = QListWidget()
        listing.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection if credentials_only
                                 else QAbstractItemView.SelectionMode.ExtendedSelection)
        listing.setAccessibleName(ui_text('Retained original locations'))
        layout.addWidget(listing)
        vault = self.manager.vault()
        for key in vault.list_paths():
            if key.startswith("migration/"):
                try:
                    originals = (retained_credential_fields(self.manager.session, key) if credentials_only
                                 else ((path, None) for path in retained_originals(self.manager.session, key)))
                except VaultError:
                    continue
                for path, field in originals:
                    item = QListWidgetItem(ui_text('{path} · {field}', path=path, field=field) if field else path)
                    item.setData(Qt.ItemDataRole.UserRole, (key, path))
                    listing.addItem(item)
        feedback = label("") if credentials_only else None
        if feedback is not None:
            layout.addWidget(feedback)
        remove = QPushButton(ui_text('Remove selected field') if credentials_only else ui_text('Remove selected verified originals'))
        layout.addWidget(remove)
        def cleanup():
            selected = {}
            for item in listing.selectedItems():
                key, path = item.data(Qt.ItemDataRole.UserRole)
                selected.setdefault(key, []).append(path)
            title = ui_text('Remove credential field') if credentials_only else ui_text('Remove originals')
            message = (ui_text('Remove only the selected JSON field after rechecking its encrypted copy? This cannot guarantee physical erasure.')
                       if credentials_only else ui_text(
                           'Remove only the selected originals after rechecking their protected copies? This cannot guarantee physical erasure.'))
            if selected and confirm(dialog, title, message):
                def action():
                    for key, paths in selected.items():
                        cleanup_originals(self.manager.session, key, paths, consent=True)
                    dialog.accept()
                success = ('Selected credential field removed from its source.' if credentials_only
                           else 'Selected originals removed. Outside exports and independent backups remain.')
                if not self._perform(action, success) and feedback is not None:
                    feedback.setText(ui_text('The plaintext field could not be removed.') + " " + self.status.text())
        remove.clicked.connect(cleanup)
        dialog.exec()

    def _backup_retention_controls(self):
        self.retention_controls = QWidget(self)
        row = QGridLayout(self.retention_controls)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(10)
        self.backup_count = CompactNumberInput(self.retention_controls)
        self.backup_days = CompactNumberInput(self.retention_controls)
        policy = self.manager.vault()._catalog["backup_policy"]
        self.backup_count.setRange(0, 100)
        self.backup_count.setValue(policy["max_count"])
        self.backup_count.setAccessibleName(ui_text('Managed backup count'))
        self.backup_count.setToolTip(ui_text('Maximum managed backups (0 disables managed backups)'))
        self.backup_days.setRange(0, 3650)
        self.backup_days.setValue(policy["max_age_seconds"] // 86400)
        self.backup_days.setAccessibleName(ui_text('Managed backup age in days'))
        self.backup_days.setToolTip(ui_text('Maximum backup age in days (0 means no age limit)'))
        for index, (title, field, unit) in enumerate((("Managed backups", self.backup_count, "copies"),
                                                     ("Backup days", self.backup_days, "days"))):
            field.setAlignment(Qt.AlignmentFlag.AlignCenter)
            caption = label(title)
            caption.setBuddy(field)
            row.addWidget(caption, index, 0)
            row.addWidget(field, index, 1)
            row.addWidget(label(unit), index, 2)
        self.backup_save = SettingsButton(ui_text('Apply retention'), self.retention_controls)
        self.backup_save.setMinimumWidth(128)
        self.backup_save.clicked.connect(self._backup_retention)
        row.addWidget(self.backup_save, 1, 3)
        row.setColumnStretch(4, 1)
        self.layout.addWidget(self.retention_controls)
        self.layout.addWidget(label(ui_text('0 backups disables managed backups. 0 days means no age limit.')))

    def _retention_controls(self):
        self._card(ui_text('Saved records'), ui_text('Browse archived conversations and imported material. View a record to export a copy.'))
        self.records = QListWidget()
        self.records.setObjectName("savedRecords")
        self.records.setAccessibleName(ui_text('Saved personal records'))
        self.records.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.records.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.records.setSpacing(3)
        self.records.setMinimumHeight(160)
        self.records.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.layout.addWidget(self.records)
        self._buttons(((ui_text('Refresh saved records'), self._refresh_records), (ui_text('View selected record…'), self._view_record),
                       (ui_text('Delete selected records…'), self._delete_records)))
        self.records.itemDoubleClicked.connect(lambda _: self._view_record())
        self._refresh_records()
        self._card(ui_text('Cleanup'), ui_text('Unsent attachment drafts expire after 24 hours. Independent copies and current composer drafts remain.'))
        self._buttons(((ui_text('Clean expired drafts and caches'), lambda: self._perform(self.manager.maintenance, "Expired data cleaned; retained records and independent copies remain.")),
                       (ui_text('Delete abandoned drafts…'), self._delete_abandoned_drafts)))
        self.layout.addWidget(label(ui_text('Deleting a saved conversation removes its run records and unshared assets. Managed backups can still contain it. Shared assets, exports, outside originals and independent backups remain.')))

    def _backup_retention(self):
        self.backup_count.interpretText()
        self.backup_days.interpretText()
        if confirm(self, ui_text('Apply backup retention'), ui_text('Apply this policy and remove excess application-managed backups? Independent backups remain unchanged and may retain deleted data or old credentials.')):
            self._perform(lambda: self.manager.vault().set_backup_policy(BackupPolicy(
                self.backup_count.value(), self.backup_days.value() * 86400)))

    def _delete_abandoned_drafts(self):
        if confirm(self, ui_text('Delete abandoned drafts'), ui_text('Remove uncommitted attachment copies left by earlier sessions? Current composer drafts and retained images remain; external originals and backups remain.')):
            def remove():
                store = getattr(getattr(self.window.service, "store", None), "attachment_store", None)
                if store is None:
                    raise VaultError("Draft cleanup is unavailable in this session.")
                with store.protect_drafts():
                    self.manager.delete_abandoned_drafts(owned_ids=tuple(store._drafts))
            self._perform(remove, "Abandoned attachment drafts removed. Current drafts and retained records remain.")

    def _refresh_records(self):
        self.records.clear()
        for path in self.manager.vault().list_paths():
            if path.startswith(("state/conversation_v1/archives/", "imports/", "documents/", "templates/", "instructions/",
                                "personality/", "memory/", "context/", "indexes/", "drafts/")):
                item = QListWidgetItem(path)
                item.setToolTip(path)
                self.records.addItem(item)

    def _delete_records(self):
        paths = [item.text() for item in self.records.selectedItems()]
        if not paths or not confirm(self, ui_text('Delete saved personal data'), ui_text(
                'Delete the selected records, linked conversation runs and unshared assets? Open another chat before deleting the current one. Older managed backups may still contain these records. Shared assets, outside originals, exports, independent backups and copies sent to providers are outside this deletion. Physical erasure is not guaranteed.')):
            return
        if getattr(self.window, "thread", None) is not None:
            self.status.setText(ui_text("Wait for the current task to finish before deleting saved records."))
            return
        vault = self.manager.vault()
        discard = bool(vault._catalog["backups"]) and confirm(self, ui_text('Delete managed backups too?'), ui_text(
            'Remove all managed backups of this profile, including backup copies of unrelated records? Choose No to keep the managed backups. Independent backups remain.'))
        def remove():
            complete = self.manager.delete_records(paths, discard_managed_backups=discard)
            runtime = getattr(getattr(self.window, "service", None), "agent_runtime", None)
            if runtime is not None:
                runtime.forget_saved_results()
            return complete
        status = "Selected records and managed backups deleted." if discard else "Selected records deleted. Existing backups remain."
        completed = []
        if self._perform(lambda: completed.append(remove()), status):
            if not completed[0]:
                self.status.setText(ui_text("Selected records are no longer available. Some encrypted files still need cleanup."))
            self._refresh_records()
            refresh_history = getattr(self.window, "_refresh_history", None)
            if callable(refresh_history):
                refresh_history()

    def _view_record(self):
        current = self.records.currentItem()
        if current is None:
            return
        def view():
            key = current.text()
            data = self.manager.vault().read(key)
            dialog = profile_dialog(self)
            dialog.setWindowTitle(ui_text('Saved personal record'))
            dialog.resize(700, 500)
            layout = QVBoxLayout(dialog)
            body = QTextEdit()
            body.setReadOnly(True)
            body.setAccessibleName(ui_text('Saved record contents'))
            layout.addWidget(body)
            refs = ()
            if key.startswith("state/conversation_v1/archives/"):
                from app.conversation.store import Conversation
                conversation = Conversation.model_validate_json(data)
                body.setPlainText("\n\n".join(m.role + ": " + m.content for m in conversation.messages))
                refs = tuple({r.id: r for m in conversation.messages for r in (*m.attachments, *m.generated_images) if r.kind == "image"}.values())
            else:
                body.setPlainText(data[:2 * 1024 * 1024].decode("utf-8", errors="replace"))
                if key.startswith("imports/images/"):
                    from app.inference.attachments import AttachmentReference
                    refs = (AttachmentReference.model_validate_json(json.dumps(json.loads(data)["image"])),)
            if refs:
                image = QPushButton(ui_text('View saved images…'))
                layout.addWidget(image)
                image.clicked.connect(lambda: (dialog.accept(), self.window._open_image_viewer(refs, 0)))
            export = QPushButton(ui_text('Export outside profile…'))
            layout.addWidget(label(ui_text('An exported copy remains outside profile protection after locking or deleting this record.')))
            layout.addWidget(export)
            def save():
                path, _ = QFileDialog.getSaveFileName(dialog, ui_text('Export outside profile'), Path(key).name)
                if path:
                    target = Path(path).absolute()
                    if any(target.is_relative_to(root) for root in self.manager.known_roots):
                        raise VaultError("Choose an export destination outside profile storage.")
                    from app.vault.files import atomic_write
                    atomic_write(target, data)
            export.clicked.connect(lambda: self._perform(save, "Copy exported outside profile."))
            unregister = self.manager.session.register(clear=lambda: (body.clear(), dialog.reject()))
            try:
                dialog.exec()
            finally:
                unregister()
                body.clear()
        self._perform(view, "")


def choose_mode(parent):
    from PySide6.QtWidgets import QInputDialog
    value, accepted = QInputDialog.getItem(parent, "Storage mode", "Destination storage:", ("Local", "Portable"), 0, False)
    return value.lower(), accepted


def restore_dialog(parent, manager, transition):
    source = QFileDialog.getExistingDirectory(parent, ui_text('Select encrypted backup directory'))
    if not source:
        return
    dialog = profile_dialog(parent)
    dialog.setWindowTitle(ui_text('Restore encrypted backup'))
    layout = QVBoxLayout(dialog)
    layout.addWidget(label(ui_text(
        'Use the backup password or recovery key to open the backup. The restored profile gets fresh '
        'encryption keys and a different password. The original backup and current profile remain intact. '
        'You can set up recovery for the restored profile after it opens.')))
    mode = combo((("Local", "local"), ("Portable", "portable")))
    path = QLineEdit(str(manager.default_location()))
    path.setAccessibleName(ui_text('Restore destination'))
    password, recovery = secret(ui_text('Backup password')), secret(ui_text('Backup recovery key (optional)'))
    new_password = secret(ui_text('New profile password'))
    repeated = secret(ui_text('Repeat new password'))
    for item in (mode, path, password, recovery, new_password, repeated):
        layout.addWidget(item)
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)
    accepted = dialog.exec() == QDialog.DialogCode.Accepted
    backup_password, key_text = password.text().encode(), recovery.text().strip()
    replacement, confirmation = new_password.text().encode(), repeated.text().encode()
    for field in (password, recovery, new_password, repeated):
        field.clear()
    if not accepted:
        return
    if bool(backup_password) == bool(key_text):
        parent.status.setText(ui_text('Enter the backup password or recovery key.'))
        return
    if not replacement or replacement != confirmation or replacement == backup_password:
        parent.status.setText(ui_text('Enter matching new passwords that differ from the backup password.'))
        return
    try:
        key = bytes.fromhex(key_text) if key_text else None
    except ValueError:
        parent.status.setText(ui_text('Enter a valid recovery key.'))
        return
    destination, destination_mode = Path(path.text()), mode.currentData()
    transition(lambda: manager.restore(source, destination, mode=destination_mode, new_password=replacement,
                                      password=backup_password or None, recovery_key=key))
