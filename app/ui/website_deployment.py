"""Configure publishing from a chosen folder using the unlocked profile."""
import re
from pathlib import Path

from pydantic import ValidationError
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout

from app.deployment.ftps import DeploymentError
from app.deployment.profiles import DeploymentLoginError, DeploymentProfile
from app.ui.localization import QCheckBox, QFileDialog, QDialogButtonBox, QFormLayout, QLineEdit, QPushButton, ui_text
from app.ui.personal_profile import combo, label, profile_dialog
from app.ui.settings_style import DEPLOYMENT_DIALOG_GRADIENT
from app.ui.theme_runtime import apply_theme_style
from app.ui.themes import ASSETS


class _CredentialField(QLineEdit):
    confirm_requested = Signal()
    confirmed_edit = False

    def keyPressEvent(self, event):  # noqa: N802
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.confirm_requested.emit()
            event.accept()
            return
        super().keyPressEvent(event)


def _login_field(name, *, password=False):
    field = _CredentialField()
    if password:
        field.setEchoMode(QLineEdit.EchoMode.Password)
    field.setPlaceholderText(ui_text(name))
    field.setObjectName("websiteLoginField")
    pencil, checkmark = (QIcon(str(ASSETS / icon)) for icon in ("edit.svg", "check.svg"))
    edit = field.addAction(pencil, QLineEdit.ActionPosition.TrailingPosition)
    edit_tip = ui_text("Edit {field}", field=ui_text(name))
    confirm_tip = ui_text("Confirm {field}", field=ui_text(name))
    before = None

    def refresh_action():
        editing = before is not None
        changed = editing and field.text() != before
        edit.setIcon(checkmark if changed else pencil)
        edit.setToolTip(confirm_tip if changed else edit_tip)
        edit.setVisible(changed if editing else field.isReadOnly())

    def begin_edit():
        nonlocal before
        before = field.text()
        field.setReadOnly(False)
        field.setPlaceholderText(ui_text(name))
        refresh_action()
        field.setFocus()
        field.selectAll()

    def confirm_edit():
        nonlocal before
        if before is None:
            return
        field.confirmed_edit |= field.text() != before
        before = None
        field.setReadOnly(True)
        if password and not field.text() and not field.confirmed_edit:
            field.setPlaceholderText("••••••••")
        refresh_action()

    def activate():
        if before is None:
            begin_edit()
        else:
            confirm_edit()

    edit.triggered.connect(activate)
    field.textChanged.connect(refresh_action)
    field.confirm_requested.connect(confirm_edit)

    def show_saved(saved_username):
        nonlocal before
        before = None
        field.confirmed_edit = False
        saved = saved_username is not None
        field.setReadOnly(saved)
        field.setText(saved_username if saved and not password else "")
        field.setPlaceholderText("••••••••" if saved and password else ui_text(name))
        refresh_action()

    return field, show_saved


def _login_update(fields, saved_login):
    untouched = tuple(field.isReadOnly() and not field.confirmed_edit for field in fields)
    if all(keep or not field.text() for field, keep in zip(fields, untouched)) and not any(
            field.confirmed_edit for field in fields):
        return None
    # Read the untouched half only when updating the other half at the same target.
    previous = saved_login() if any(untouched) else None
    return tuple((previous[index] if previous else "") if untouched[index] else field.text()
                 for index, field in enumerate(fields))


def configure_website(parent, deployment, *, busy):
    dialog = profile_dialog(parent)
    dialog.settings_font_step = 2
    apply_theme_style(dialog, dialog._theme_style_source + f"""
        QDialog#personalProfileDialog {{ background: {DEPLOYMENT_DIALOG_GRADIENT}; }}
        QDialog#personalProfileDialog QLineEdit#websiteLoginField:read-only {{ color: #777d8b; }}
    """)
    dialog.setWindowTitle(ui_text("Set up website publishing"))
    dialog.resize(630, 360)
    layout = QVBoxLayout(dialog)
    layout.addWidget(label(ui_text("Choose the folder containing the files you want to publish. Your login is saved in the encrypted profile.")))
    form = QFormLayout()
    layout.addLayout(form)
    names = deployment.store.names()
    choice = combo([(name, name) for name in names] + [("New website", None)])
    if names:
        form.addRow(ui_text("Website"), choice)
    folder = QLineEdit()
    folder.setObjectName("websiteFolder")
    folder.setReadOnly(True)
    folder_row = QHBoxLayout()
    folder_row.addWidget(folder, 1)
    browse = QPushButton(ui_text("Choose folder…"))
    browse.setObjectName("chooseWebsiteFolder")
    folder_row.addWidget(browse)
    form.addRow(ui_text("Website folder"), folder_row)
    host, remote, public_url = QLineEdit(), QLineEdit(), QLineEdit()
    host.setPlaceholderText("ftp.example.com")
    remote.setPlaceholderText(ui_text("From your hosting account"))
    public_url.setPlaceholderText("https://example.com/")
    username, show_ftp_user = _login_field("FTP username")
    password, show_ftp_password = _login_field("FTP password", password=True)
    site_username, show_site_user = _login_field("Website username")
    site_password, show_site_password = _login_field("Website password", password=True)
    for title, field in (("FTP hostname", host), ("Remote folder", remote), ("Website HTTPS URL (optional)", public_url),
                         ("FTP username", username), ("FTP password", password),
                         ("Website username (optional)", site_username), ("Website password (optional)", site_password)):
        field.setAccessibleName(ui_text(title))
        form.addRow(ui_text(title), field)
    remove_login = QCheckBox(ui_text("Forget saved website login"))
    form.addRow(remove_login)
    layout.addWidget(label(ui_text("Use the pencil to edit. Confirm with the checkmark or Enter, then click Save to keep the changes.")))
    feedback = label("")
    layout.addWidget(feedback)
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
    layout.addWidget(buttons)

    def load():
        current = deployment.store.profile(choice.currentData()) if choice.currentData() else None
        folder.setText(str(deployment.source(current)) if current else "")
        host.setText(current.host if current else "")
        remote.setText(current.remote_root if current else "")
        public_url.setText((current.public_url or "") if current else "")
        ftp_user = deployment.store.login(current)[0] if current else None
        site_login = deployment.store.website_login(current) if current else None
        show_ftp_user(ftp_user)
        show_ftp_password(ftp_user)
        show_site_user(site_login[0] if site_login else None)
        show_site_password(site_login[0] if site_login else None)
        remove_login.setChecked(False)
        remove_login.setVisible(current is not None)
        feedback.clear()

    def choose():
        path = QFileDialog.getExistingDirectory(dialog, ui_text("Choose website folder"),
                                                 folder.text() or str(deployment.desktop))
        if path:
            folder.setText(path)

    def save():
        if busy():
            feedback.setText(ui_text("Finish or stop the current task before changing website publishing."))
            return
        try:
            selected = Path(folder.text())
            for scope, base in (("workspace", deployment.workspace), ("desktop", deployment.desktop)):
                if selected.is_relative_to(base) and selected != base:
                    source = selected.relative_to(base).as_posix()
                    break
            else:
                feedback.setText(ui_text("Choose a website folder on your Desktop or inside the O.R.S.I. workspace."))
                return
            name = choice.currentData()
            current = deployment.store.profile(name) if name else None
            if not current:
                name = re.sub(r"[^a-z0-9_-]+", "-", selected.name.casefold()).strip("-_")[:48]
                if not name or not name[0].isalpha():
                    name = ("site-" + name)[:48]
                if name in names:
                    feedback.setText(ui_text("Select the existing website to edit it."))
                    return
            values = current.model_dump() if current else {"name": name, "credential_ref": name}
            remote_root = remote.text().strip()
            if remote_root and not remote_root.startswith("/"):
                remote_root = "/" + remote_root
            profile = DeploymentProfile.model_validate({
                **values, "source": source, "source_scope": scope, "host": host.text().strip(),
                "remote_root": remote_root, "public_url": public_url.text().strip() or None,
            })
            same_ftp = current and current.login_record == profile.login_record
            ftp_login = _login_update((username, password), lambda: deployment.store.login(profile) if same_ftp else None)
            if (ftp_login is None and not same_ftp) or (ftp_login is not None and not all(ftp_login)):
                feedback.setText(ui_text("Enter both the FTP username and password."))
                (username if not ftp_login or not ftp_login[0] else password).setFocus()
                return
            website_login = _login_update((site_username, site_password), lambda: deployment.store.website_login(profile))
            if remove_login.isChecked():
                if website_login:
                    feedback.setText(ui_text("Clear the website login fields before forgetting the saved login."))
                    return
                website_login = ()
            deployment.configure(profile, *(ftp_login or (None, None)), website_login=website_login)
        except ValidationError as error:
            field = error.errors(include_input=False, include_context=False)[0]["loc"][0]
            control, message = {
                "host": (host, "Enter the FTP hostname without a scheme or port."),
                "remote_root": (remote, "Enter the remote folder from your hosting account, such as domains/example.com/public_html."),
                "public_url": (public_url, "Enter a public HTTPS address or leave the field blank."),
            }.get(field, (browse, "Choose a valid website folder."))
            feedback.setText(ui_text(message))
            control.setFocus()
            return
        except DeploymentError as error:
            feedback.setText(ui_text(str(error)))
            return
        except DeploymentLoginError as error:
            feedback.setText(ui_text(str(error)))
            return
        except Exception:
            feedback.setText(ui_text("O.R.S.I. could not save the website settings to the encrypted profile. Check that it is unlocked and has free space."))
            return
        dialog.accept()

    choice.currentIndexChanged.connect(load)
    browse.clicked.connect(choose)
    buttons.accepted.connect(save)
    buttons.rejected.connect(dialog.reject)
    try:
        load()
        return dialog.exec()
    finally:
        username.clear()
        password.clear()
        site_username.clear()
        site_password.clear()
        dialog.deleteLater()
