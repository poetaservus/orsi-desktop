"""2077 uses the supplied artwork without changing chat or settings behavior."""
import base64
import hashlib
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
pytest.importorskip("PySide6")
from PySide6.QtGui import QColor, QPalette, QTextCursor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel

from app.state.storage import JsonStore
from app.ui.main_window import MainWindow
from app.ui.notification_settings import NotificationSwitch
from app.ui.themes import (ThemeError, ThemeRepository, export_folder, import_folder,
                           validate_manifest)


@pytest.fixture(scope="module")
def qt():
    return QApplication.instance() or QApplication([])


def test_2077_exports_the_supplied_background_font_and_palette(tmp_path):
    package = ThemeRepository().packages["cyber2077"]
    assert package["manifest"]["name"] == "2077"
    data = base64.b64decode(package["assets"]["background.png"])
    assert hashlib.sha256(data).hexdigest() == "ff932632a648673c12db098143ce3ac4058453068deef2d40fbb9472212d1c8c"
    with pytest.raises(ThemeError):
        validate_manifest(package["manifest"])
    destination = export_folder(package, tmp_path / "2077")
    restored = import_folder(destination)
    assert restored["manifest"] == package["manifest"] | {"id": "my-cyber2077", "name": "My 2077"}
    assert restored["assets"] == package["assets"]
    assert "SIL OPEN FONT LICENSE" in (destination / "fonts/OFL-Saira.txt").read_text()


def test_missing_2077_does_not_hide_other_builtins(monkeypatch):
    import app.ui.themes as themes
    original = themes.import_folder

    def missing(path, **kwargs):
        if path.name == "2077":
            raise ThemeError("Missing artwork")
        return original(path, **kwargs)

    monkeypatch.setattr(themes, "import_folder", missing)
    repository = ThemeRepository()
    assert set(repository.packages) == {"original", "ocean", "conformist", "an-idea"}
    assert "2077 could not be loaded" in repository.error


def test_2077_renders_distinct_chat_settings_and_switch_colors(qt):
    window = MainWindow(None, "SYNTHETIC")
    try:
        window.resize(1280, 900)
        window.show()
        user = window.chat.add_message("User", "Golden user text")
        agent = window.chat.add_message("Agent", "Neutral assistant text\n\n```python\nprint('kept')\n```")
        code = agent.message._code_blocks[0].editor
        original_code = code.font(), code.palette()
        window.personality_selector.setEnabled(True)
        window.theme_controller.select("cyber2077", persist=False)
        window.settings_panel.show_section("General")
        window.settings_panel.show()
        QTest.qWait(50)

        def ink(widget, role=QPalette.ColorRole.Text):
            return widget.palette().color(role).name()

        assert ink(user.message.label, QPalette.ColorRole.WindowText) == "#e8ca6e"
        assert ink(agent.message.label) == "#dedee0"
        window.context_window.set_estimate(25, 100)
        gauge = window.context_window.grab().toImage()
        assert any(gauge.pixelColor(x, y).name() == "#74fff8"
                   for y in range(gauge.height()) for x in range(gauge.width()))
        assert ink(window.greeting_input) == "#74fff8"
        assert ink(window.personality_selector, QPalette.ColorRole.ButtonText) == "#74fff8"
        nav = window.settings_panel.navigation

        def painted(widget, expected):
            picture = widget.grab().toImage()
            target = QColor(expected).getRgb()[:3]
            # Thin Saira strokes can be entirely antialiased at this size.
            return any(max(abs(a - b) for a, b in zip(picture.pixelColor(x, y).getRgb()[:3], target)) < 12
                       for y in range(picture.height()) for x in range(picture.width()))

        assert painted(nav[0], "#74fff8")
        assert painted(nav[1], "#a93446")
        heading = next(w for w in window.settings_panel.findChildren(QLabel) if w.objectName() == "settingsHeading")
        assert ink(heading, QPalette.ColorRole.WindowText) == "#a93446"
        assert (code.font(), code.palette()) == original_code

        switch = NotificationSwitch(window.settings_panel)
        for checked, thumb in ((False, "#a93446"), (True, "#74fff8")):
            switch.setChecked(checked)
            picture = switch.grab().toImage()
            assert picture.pixelColor(22, 12).name() == "#271118"
            assert picture.pixelColor(34 if checked else 10, 12).name() == thumb
        window.settings_panel.show_section("Models")
        QTest.qWait(20)
        assert painted(nav[0], "#a93446")
        assert painted(nav[1], "#74fff8")
    finally:
        window.close()
        qt.processEvents()


def test_2077_switch_away_back_and_restart_preserve_draft_and_preferences(qt, tmp_path):
    preferences = JsonStore(tmp_path / "ui.json")
    preferences.save({"unrelated": {"keep": True}, "greeting_message": "Hello"})
    window = MainWindow(None, "SYNTHETIC", preferences_store=preferences)
    try:
        window.show()
        window.input.setPlainText("Keep this draft")
        cursor = window.input.textCursor()
        cursor.setPosition(5)
        cursor.setPosition(9, QTextCursor.MoveMode.KeepAnchor)
        window.input.setTextCursor(cursor)
        original_style = window.styleSheet()
        window.theme_selector.setCurrentIndex(window.theme_selector.findData("cyber2077"))
        active = window.theme_controller.current
        background = active.background_image.toImage()
        assert active.family == "Saira" and active.font_id >= 0 and not active.warning
        window.theme_controller.select("original")
        assert active.font_id == -1 and window.styleSheet() == original_style
        window.theme_controller.select("cyber2077")
        for width, height in ((760, 600), (1280, 900)):
            window.resize(width, height)
            QTest.qWait(20)
            assert window.input.toPlainText() == "Keep this draft"
            assert window.input.textCursor().selectedText() == "this"
        assert window.theme_controller.current.background_image.toImage() == background
        assert preferences.load() == {"unrelated": {"keep": True}, "greeting_message": "Hello", "theme_id": "cyber2077"}
    finally:
        window.close()
    restored = MainWindow(None, "SYNTHETIC", preferences_store=preferences)
    try:
        assert restored.theme_selector.currentText() == "2077"
        assert restored.theme_controller.current.identity == "cyber2077"
    finally:
        restored.close()
        qt.processEvents()


def test_optional_roles_preserve_ocean_control_and_switch_colors(qt):
    window = MainWindow(None, "SYNTHETIC")
    try:
        window.theme_controller.select("ocean", persist=False)
        window.show()
        window.settings_panel.show()
        qt.processEvents()
        assert window.greeting_input.palette().color(QPalette.ColorRole.Text).name() == "#e0f5f4"
        switch = NotificationSwitch(window.settings_panel)
        for checked, track in ((False, "#3c6a78"), (True, "#44bbb7")):
            switch.setChecked(checked)
            picture = switch.grab().toImage()
            assert picture.pixelColor(22, 12).name() == track
    finally:
        window.close()
        qt.processEvents()


@pytest.mark.parametrize("theme", ["original", "ocean", "conformist", "cyber2077"])
def test_profile_containers_are_outline_only_in_2077(qt, theme):
    from PySide6.QtCore import QPoint
    from PySide6.QtWidgets import QFrame, QLineEdit, QListWidget, QWidget
    from app.ui.personal_profile import _STYLE as PROFILE_STYLE
    from app.ui.profile_layout import ProfileCard
    from app.ui.theme_runtime import apply_theme_style

    window = MainWindow(None, "SYNTHETIC")
    try:
        window.resize(1000, 800)
        # A contrasting underlay proves transparency rather than matching a
        # solid fill to the app's current background. No profile is opened.
        underlay = QFrame(window._content)
        underlay.setGeometry(20, 70, 600, 520)
        underlay.setStyleSheet("QFrame { background: #112233; }")
        page = QWidget(underlay)
        page.setObjectName("personalProfilePage")
        page.setGeometry(0, 0, 600, 520)
        apply_theme_style(page, PROFILE_STYLE)
        card = ProfileCard("Profile password", "Synthetic profile controls")
        card.setParent(page)
        card.setGeometry(20, 20, 560, 180)
        field = QLineEdit("An unchanged input field")
        card.body.addWidget(field)
        records = ProfileCard("Saved records", "Synthetic empty record list")
        records.setParent(page)
        records.setGeometry(20, 220, 560, 260)
        listing = QListWidget()
        records.body.addWidget(listing)
        window.theme_controller.select(theme, persist=False)
        window.show()
        underlay.show()
        page.show()
        card.show()
        records.show()
        qt.processEvents()
        picture = underlay.grab().toImage()
        base = QColor("#112233")

        def sample(widget, point):
            return picture.pixelColor(widget.mapTo(underlay, point))

        assert (sample(card, QPoint(8, 35)) == base) == (theme == "cyber2077")
        assert (sample(listing, QPoint(listing.width() // 2, listing.height() // 2)) == base) == (theme == "cyber2077")
        assert sample(card, QPoint(card.width() // 2, 0)) != base
        assert sample(listing, QPoint(listing.width() // 2, 0)) != base
        if theme == "cyber2077":
            assert field.palette().color(QPalette.ColorRole.Base).name() == "#30171e"
        # Switching away and back retains the rendered appearance and input.
        window.theme_controller.select("original", persist=False)
        window.theme_controller.select(theme, persist=False)
        qt.processEvents()
        assert underlay.grab().toImage() == picture
        assert field.text() == "An unchanged input field"
    finally:
        window.close()
        qt.processEvents()


def test_2077_question_inputs_keep_original_neutral_surfaces_and_answers(qt):
    from app.ui.questions import QuestionComposer
    from tests.test_questions import batch

    window = MainWindow(None, "SYNTHETIC")
    try:
        window.resize(1100, 850)
        window.show()
        panel = QuestionComposer(batch(), window._content)
        panel.setGeometry(20, 50, 780, 650)
        panel.show()
        panel.fields["work"].other_button.setChecked(True)
        panel.fields["work"].other_text.setText("A custom answer")
        panel.fields["style"].combo.setCurrentIndex(1)
        panel.fields["audience"].editor.setPlainText("A new audience")
        expected_answers = panel.answer_text()
        inputs = (panel.fields["work"].other_text, panel.fields["style"].combo,
                  panel.fields["audience"].editor, panel.additional)

        def surfaces():
            result = []
            for field in inputs:
                field.setFocus()
                qt.processEvents()
                picture = field.grab().toImage()
                result.append((field.palette().color(QPalette.ColorRole.Base).name(),
                               picture.pixelColor(picture.width() // 2, picture.height() - 16),
                               field.size()))
            return result

        original = surfaces()
        assert all(value[0] == "#292d36" for value in original)
        for theme in ("cyber2077", "original", "cyber2077"):
            window.theme_controller.select(theme, persist=False)
            assert surfaces() == original
            assert panel.answer_text() == expected_answers
            assert panel.send.isEnabled()
    finally:
        window.close()
        qt.processEvents()
