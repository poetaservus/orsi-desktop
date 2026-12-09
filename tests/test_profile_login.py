"""Minimal login disclosure, theme continuity and real synthetic unlocks."""
import base64
import json
from threading import Event

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QLabel, QLineEdit, QPushButton

from app.conversation.store import ConversationStore
from app.ui.fonts import load_font
from app.ui.profile_application import ProfileApplication
from app.vault.engine import Vault
from app.vault.profiles import ProfileManager
from app.vault.types import State
from tests.test_profile_onboarding import buttons, close_controller
from tests.test_vault_controls import PASSWORD, build_synthetic, qt, wait_for_profile, wait_for_unlock
from tests.test_ui_themes import package


def owner(tmp_path):
    root = tmp_path / "application"
    root.mkdir()
    manager = ProfileManager(root)
    manager.create(tmp_path / "profile", password=PASSWORD)
    return manager


@pytest.mark.parametrize("attempt", ["password", "recovery", "wrong", "damaged"])
def test_unlock_cover_precedes_verification_and_history_preparation(qt, tmp_path, monkeypatch, attempt):
    manager = owner(tmp_path)
    store = ConversationStore(manager.session.storage_path("state/conversation_v1/conversation.json"))
    store.append("user", "Disposable history topic")
    store.new_session(preserve_history=True)
    recovery = manager.vault().generate_recovery_key(current_password=PASSWORD)
    manager.lock()
    if attempt == "damaged":
        blob = next((manager.locator.root / "objects").glob("*.bin"))
        blob.write_bytes(blob.read_bytes()[:-1])

    events = []
    visible = Event()

    class Cover:
        def __init__(self, previous, **kwargs):
            self.previous = previous

        def present(self, **kwargs):
            assert self.previous.login_panel.isVisible() and not manager.active
            events.append("present")
            visible.set()

        def dismiss(self, reveal=None):
            assert reveal.isVisible()
            if attempt == "damaged":
                assert reveal.login_panel.isVisible() and not manager.active
                assert reveal.personal_profile_page.status.text()
            else:
                assert manager.active and reveal._history_loaded
                assert any("Disposable history topic" in reveal.history_sidebar.list.item(i).text()
                           for i in range(reveal.history_sidebar.list.count()))
            events.append("dismiss")

        def deleteLater(self):
            events.append("dispose")

        def close(self):
            pass

    monkeypatch.setattr("app.ui.profile_application.ProfileLoadingWindow", Cover)
    verify = Vault._verify_objects
    def verify_objects(vault, *args, **kwargs):
        assert visible.wait(3)
        assert events == ["present"] and not manager.active and vault.state == State.LOCKED
        events.append("verify")
        return verify(vault, *args, **kwargs)

    monkeypatch.setattr(Vault, "_verify_objects", verify_objects)
    def build(**kwargs):
        assert events == ["present", "verify"] and manager.active
        events.append("build")
        return build_synthetic(**kwargs)

    controller = ProfileApplication(qt, manager.application_root, build, manager=manager)
    try:
        controller.start()
        page = controller.window.personal_profile_page
        if attempt == "recovery":
            page.recovery.setText(recovery.hex())
        else:
            page.password.setText("wrong" if attempt == "wrong" else PASSWORD.decode())
        page._unlock()
        wait_for_unlock(controller)
        if attempt == "wrong":
            assert events == [] and not manager.active and controller.window.login_panel.isVisible()
        elif attempt == "damaged":
            assert events == ["present", "verify", "dismiss", "dispose"] and not manager.active
        else:
            assert events == ["present", "verify", "build", "dismiss", "dispose"] and manager.active
    finally:
        visible.set()
        close_controller(qt, controller)


def test_close_cancels_unlock_before_profile_is_published(qt, tmp_path, monkeypatch):
    manager = owner(tmp_path)
    manager.lock()
    entered, stopped = Event(), Event()
    verify = Vault._verify_objects

    def hold(vault, *args, check_cancelled, **kwargs):
        entered.set()
        try:
            while not stopped.wait(.02):
                check_cancelled()
        finally:
            stopped.set()

    builds = []
    monkeypatch.setattr(Vault, "_verify_objects", hold)
    controller = ProfileApplication(qt, manager.application_root, lambda **kw: builds.append(kw), manager=manager)
    try:
        controller.start()
        login = controller.window
        login.personal_profile_page.password.setText(PASSWORD.decode())
        login.personal_profile_page._unlock()
        wait_for_profile(entered.is_set)
        assert entered.is_set() and not manager.active and login.service is None
        assert not login.close()  # The desktop keeps ownership until cancellation settles.
        wait_for_unlock(controller)
        assert stopped.is_set() and not manager.active and not builds
        monkeypatch.setattr(Vault, "_verify_objects", verify)
        probe = Vault(manager.locator.root)
        probe.unlock(PASSWORD)  # The failed unlock released its native lease.
        probe.lock()
    finally:
        stopped.set()
        close_controller(qt, controller)


@pytest.mark.parametrize("theme", ["original", "ocean", "conformist"])
def test_login_is_minimal_and_remembers_the_theme_after_lock_and_restart(qt, tmp_path, theme):
    manager = owner(tmp_path)
    calls = []
    def build(**kwargs):
        calls.append(kwargs)
        return build_synthetic(**kwargs)
    controller = ProfileApplication(qt, manager.application_root, build, manager=manager)
    try:
        controller.start()
        controller.window.theme_controller.select(theme)
        controller.transition(manager.lock)
        window = controller.window
        page, login = window.personal_profile_page, window.login_panel
        qt.processEvents()
        assert len(calls) == 1 and window.service is None and window._preferences_store is None
        assert window.theme_controller.current.identity == theme
        assert page.password.font().family() == window.theme_controller.current.family
        assert page.password.font().pixelSize() == 18
        assert page.unlock_button.font().pixelSize() == 18
        assert buttons(page) == ["Unlock profile", "More"]
        assert [field for field in page.findChildren(QLineEdit) if field.isVisible()] == [page.password]
        assert not page.summary.isVisible() and not page.recovery.isVisible()
        assert not window.startup_greeting.text() and not window.startup_greeting.isVisible()
        assert not window.input.placeholderText()
        assert abs(window.composer.geometry().center().y() - window.composer.parentWidget().rect().center().y()) <= 1
        assert page.more_button.font().underline()
        assert not any(caption.isVisible() and caption.buddy() is page.password
                       for caption in page.findChildren(QLabel, "loginFieldLabel"))
        centers = [control.mapTo(login.scroll.viewport(), control.rect().center()).x()
                   for control in (page.password, page.unlock_button, page.more_button)]
        assert max(centers) - min(centers) <= 1
        assert page.unlock_button.width() < page.password.width() / 2
        assert login.height() < 370 and login.width() <= 480
        for control in (page.password, page.unlock_button, page.more_button):
            bounds = control.rect().translated(control.mapTo(login.scroll.viewport(), QPoint()))
            assert login.scroll.viewport().rect().contains(bounds)
        for switched in ("original", "conformist", theme):
            window.theme_controller.select(switched, persist=False)
            qt.processEvents()
            bounds = page.more_button.rect().translated(page.more_button.mapTo(login.scroll.viewport(), QPoint()))
            assert login.scroll.viewport().rect().contains(bounds)
        collapsed = login.height()
        window.activateWindow()
        qt.processEvents()
        page.more_button.setFocus()
        qt.processEvents()
        field_border = page.password.grab().toImage().pixelColor(page.password.width() // 2, 0)
        QTest.mouseClick(page.password, Qt.MouseButton.LeftButton)
        qt.processEvents()
        assert page.password.hasFocus()
        assert page.password.grab().toImage().pixelColor(page.password.width() // 2, 0) == field_border
        button_border = page.unlock_button.grab().toImage().pixelColor(page.unlock_button.width() // 2, 0)
        QTest.mousePress(page.unlock_button, Qt.MouseButton.LeftButton)
        qt.processEvents()
        pressed = page.unlock_button.grab().toImage()
        x = page.unlock_button.width() // 2
        if theme == "original":
            color = pressed.pixelColor(x, 0)
            assert color.blue() - color.red() > 10, color.name()
        else:
            assert pressed.pixelColor(x, 0) == button_border
        QTest.mouseRelease(page.unlock_button, Qt.MouseButton.LeftButton, pos=QPoint(-10, -10))
        page.password.setText("Preserve this draft")
        page.more_button.click()
        qt.processEvents()
        assert page.recovery.isVisible() and page.summary.isVisible()
        assert page.summary.text() == f"Profile Path:\n{manager.locator.root}"
        assert login.height() > collapsed
        assert {"New profile…", "Select existing…", "Use current unencrypted storage", "Restore encrypted backup…"} <= set(buttons(page))
        for size in ((760, 600), (1280, 900)):
            window.resize(*size)
            qt.processEvents()
            assert window.rect().contains(login.geometry())
            assert not window.startup_greeting.isVisible()
            assert abs(window.composer.geometry().center().y() - window.composer.parentWidget().rect().center().y()) <= 1
            assert login.scroll.horizontalScrollBar().maximum() == 0
            for button in page.findChildren(QPushButton):
                if button.isVisible():
                    login.scroll.ensureWidgetVisible(button)
                    qt.processEvents()
                    bounds = button.rect().translated(button.mapTo(login.scroll.viewport(), QPoint()))
                    assert login.scroll.viewport().rect().contains(bounds)
        page.recovery.setText("01" * 32)
        page.more_button.click()
        qt.processEvents()
        assert not page.recovery.text() and page.password.text() == "Preserve this draft"
        assert buttons(page) == ["Unlock profile", "More"]
        assert login.height() == collapsed
        assert login.scroll.verticalScrollBar().maximum() == 0
        cache = controller.login_appearance.store.path.read_bytes()
        assert json.loads(cache) == {"version": 1, "profile_id": manager.locator.profile_id, "theme_id": theme}
        assert b"Preserve this draft" not in cache
    finally:
        close_controller(qt, controller)
    restarted = ProfileApplication(qt, manager.application_root, build)
    try:
        restarted.start()
        qt.processEvents()
        assert restarted.window.theme_controller.current.identity == theme
        assert len(calls) == 1  # Login appearance never opens the encrypted profile.
        assert buttons(restarted.window.personal_profile_page) == ["Unlock profile", "More"]
        assert abs(restarted.window.composer.geometry().center().y() - restarted.window.composer.parentWidget().rect().center().y()) <= 1
    finally:
        close_controller(qt, restarted)


def test_more_is_keyboard_accessible_and_recovery_still_unlocks(qt, tmp_path):
    manager = owner(tmp_path)
    recovery = manager.vault().generate_recovery_key(current_password=PASSWORD)
    manager.lock()
    controller = ProfileApplication(qt, manager.application_root, build_synthetic, manager=manager)
    try:
        controller.start()
        controller.window.activateWindow()
        qt.processEvents()
        page = controller.window.personal_profile_page
        page.password.setFocus()
        QTest.keyClick(page.password, Qt.Key.Key_Tab)
        assert page.unlock_button.hasFocus()
        QTest.keyClick(page.unlock_button, Qt.Key.Key_Tab)
        assert page.more_button.hasFocus()
        QTest.keyClick(page.more_button, Qt.Key.Key_Space)
        QTest.keyClick(page.more_button, Qt.Key.Key_Tab)
        assert page.recovery.hasFocus() and page.recovery.isVisible()
        page.recovery.setText(recovery.hex())
        QTest.keyClick(page.recovery, Qt.Key.Key_Return)
        assert not page.password.text() and not page.recovery.text()
        wait_for_unlock(controller)
        assert manager.active and not hasattr(controller.window, "login_panel")
    finally:
        close_controller(qt, controller)


def test_custom_login_colors_are_remembered_without_copying_private_assets(qt, tmp_path):
    manager = owner(tmp_path)
    controller = ProfileApplication(qt, manager.application_root, build_synthetic, manager=manager)
    marker = "PRIVATE-THEME-ASSET-3168"
    family = load_font("outfit")  # Public bundled font is available on every Qt backend.
    value = package(name=marker, font={"family": family},
                    palette={"settings_top": "#182121", "settings_bottom": "#182121"},
                    icons={"send": "private-icon.svg"})
    value["assets"]["private-icon.svg"] = base64.b64encode(
        ('<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24"><!--' + marker +
         '--><path d="M4 12h16" stroke="white"/></svg>').encode()).decode()
    try:
        controller.start()
        controller.window.theme_controller.repository.add(value)
        controller.window.theme_controller.select("custom")
        controller.transition(manager.lock)
        appearance = controller.window.theme_controller.current
        assert appearance.identity == "login-appearance"
        assert appearance.family == family and appearance.palette["settings_top"] == "#182121"
        cached = controller.login_appearance.store.path.read_bytes()
        assert marker.encode() not in cached and b"private-icon.svg" not in cached
        assert b"assets" not in cached and b"custom" not in cached
        assert not (manager.locator.root / "state/themes/catalog_v1.json").exists()
        # A cache for a different selected profile must not override its appearance.
        controller.window.theme_controller.select("original", persist=False)
        controller.login_appearance.apply(controller.window.theme_controller, "00000000-0000-0000-0000-000000000001")
        assert controller.window.theme_controller.current.identity == "original"
    finally:
        close_controller(qt, controller)


@pytest.mark.parametrize("saved", [b"{invalid", b'{"version":1,"profile_id":1,"theme_id":"original"}',
    b'{"version":1,"profile_id":"00000000-0000-0000-0000-000000000001","theme_id":"original","overrides":{"background":1}}'])
def test_unreadable_login_appearance_is_preserved_and_does_not_block_unlock(qt, tmp_path, saved):
    manager = owner(tmp_path)
    path = manager.bootstrap.path.parent / "login_appearance_v1.json"
    path.write_bytes(saved)
    manager.lock()
    controller = ProfileApplication(qt, manager.application_root, build_synthetic, manager=manager)
    try:
        controller.start()
        page = controller.window.personal_profile_page
        assert controller.window.theme_controller.current.identity == "original"
        page.password.setText(PASSWORD.decode())
        QTest.keyClick(page.password, Qt.Key.Key_Return)
        wait_for_unlock(controller)
        assert manager.active and path.read_bytes() == saved
    finally:
        close_controller(qt, controller)
