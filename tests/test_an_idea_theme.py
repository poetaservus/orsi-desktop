"""Editorial theme: offline assets, role fonts, safe switching and persistence."""
import base64
from copy import deepcopy
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
pytest.importorskip("PySide6")
from PySide6.QtGui import QFont, QFontDatabase, QPalette, QRawFont, QTextCursor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel

from app.state.storage import JsonStore
from app.ui.main_window import MainWindow
from app.ui.theme_runtime import PreparedTheme
from app.ui.themes import ThemeError, ThemeRepository, export_folder, import_folder, validate_manifest


@pytest.fixture(scope="module")
def qt():
    return QApplication.instance() or QApplication([])


def test_assets_export_roundtrip_and_registration(tmp_path):
    repository = ThemeRepository()
    assert repository.selected() == "original" and not repository.error
    package = repository.packages["an-idea"]
    manifest = package["manifest"]
    assert manifest["name"] == "An Idea"
    assert manifest["background"] == {"type": "solid", "color": "#bdb5a6", "finish": "archive-paper",
                                      "atmosphere": "paper-atmosphere.png", "shadow": "composer-shadow.png"}
    assert manifest["font"]["weight"] == 300
    assert len([name for name in package["assets"] if name.endswith(".ttf")]) == 3
    for name in manifest["licenses"]:
        assert b"SIL OPEN FONT LICENSE" in base64.b64decode(package["assets"][name])
    with pytest.raises(ThemeError):
        validate_manifest(manifest)
    restored = import_folder(export_folder(package, tmp_path / "export"))
    assert restored["manifest"] == manifest | {"id": "my-an-idea", "name": "My An Idea"}
    assert restored["assets"] == package["assets"]


@pytest.mark.parametrize("font", [
    {"weight": True}, {"weight": 901}, {"greeting": {"file": "../outside.ttf"}},
    {"code": {"family": 'Bad"; color:red'}}, {"code": {"greeting": {}}},
    {"greeting": {"url": "https://example.com/font.ttf"}},
])
def test_role_fonts_remain_bounded_inert_data(font):
    with pytest.raises(ThemeError):
        validate_manifest({"version": 1, "id": "custom", "name": "Custom", "font": font})


def test_all_local_fonts_cover_hungarian_and_release(qt):
    prepared = PreparedTheme(ThemeRepository().packages["an-idea"])
    ids = list(prepared.font_ids)
    try:
        assert len(ids) == 3 and not prepared.warning
        for family in [prepared.family] + [value["family"] for value in prepared.font_roles.values()]:
            font = QRawFont.fromFont(QFont(family, 14))
            assert font.isValid()
            assert all(font.glyphIndexesForString("ÁÉÍÓÖŐÚÜŰáéíóöőúüű"))
    finally:
        prepared.close()
    assert prepared.font_id == -1 and not prepared.font_ids
    assert all(not QFontDatabase.applicationFontFamilies(identity) for identity in ids)


def test_selection_fonts_new_content_switch_restore_and_restart(qt, tmp_path):
    prefs = JsonStore(tmp_path / "ui.json")
    prefs.save({"greeting_message": "Jó reggelt, Őrség!", "unrelated": {"keep": True}})
    window = MainWindow(None, "SYNTHETIC", preferences_store=prefs)
    try:
        window.resize(1000, 800)
        window.show()
        window.input.setPlainText("Keep this draft")
        cursor = window.input.textCursor()
        cursor.setPosition(5)
        cursor.setPosition(9, QTextCursor.MoveMode.KeepAnchor)
        window.input.setTextCursor(cursor)
        content = "A paragraph with **emphasis**, `inline code`, and [a link](https://example.com).\n\n```python\nprint('Őrült tükörfúrógép')\n```"
        band = window.chat.add_message("Agent", content)
        qt.processEvents()
        code = band.message._code_blocks[0].editor
        baseline = window.styleSheet(), code.font(), code.palette(), window.startup_greeting.font()
        window.theme_selector.setCurrentIndex(window.theme_selector.findData("an-idea"))
        qt.processEvents()
        active = window.theme_controller.current
        assert window.theme_selector.currentText() == "An Idea"
        assert window.input.font().family() == band.message.label.font().family() == "Outfit"
        assert window.input.font().weight() == QFont.Weight.Light
        assert window.startup_greeting.font().family().startswith("Newsreader")
        assert window.startup_greeting.font().weight() == QFont.Weight.Normal
        assert code.font().family() == "Red Hat Mono"
        assert band.message._code_blocks[0].language.palette().color(QPalette.ColorRole.WindowText).name() == "#f1ede3"
        assert code.verticalScrollBar().maximum() == 0
        assert band.message._code_blocks[0].highlighter._maximum_weight == 500
        for label in window.findChildren(QLabel):
            if label.objectName() != "startupGreeting":
                assert not label.font().family().startswith("Newsreader")
        inline = band.message.label.document.find("inline code").charFormat()
        assert inline.fontFamilies() == ["Red Hat Mono"] and inline.fontFixedPitch()
        link = band.message.label.document.find("a link").charFormat()
        assert link.foreground().color().name() == "#30332f" and link.fontUnderline()
        fresh = window.chat.add_message("Agent", content)
        assert fresh.message._code_blocks[0].editor.font().family() == "Red Hat Mono"
        for width, height in ((760, 600), (1280, 900)):
            window.resize(width, height)
            qt.processEvents()
            label = band.message.label
            assert label.height() >= label.heightForWidth(label.width())
        window.theme_controller.select("original")
        qt.processEvents()
        assert (window.styleSheet(), code.font(), code.palette(), window.startup_greeting.font()) == baseline
        assert not active.font_ids and active.font_id == -1
        assert band.message._code_blocks[0].highlighter._maximum_weight is None
        window.theme_controller.select("an-idea")
        assert window.input.toPlainText() == "Keep this draft"
        assert window.input.textCursor().selectedText() == "this"
        assert prefs.load() == {"greeting_message": "Jó reggelt, Őrség!", "unrelated": {"keep": True}, "theme_id": "an-idea"}
    finally:
        window.close()
    restored = MainWindow(None, "SYNTHETIC", preferences_store=prefs)
    try:
        assert restored.theme_controller.current.identity == "an-idea"
        assert restored.theme_selector.currentText() == "An Idea"
        assert restored.input.font().family() == "Outfit"
    finally:
        restored.close()
        qt.processEvents()


def test_existing_theme_styles_and_fonts_survive_roundtrip(qt):
    window = MainWindow(None, "SYNTHETIC")
    try:
        window.chat.add_message("Agent", "Text and `code`\n\n```python\nprint(1)\n```")
        for identity in ("original", "ocean", "conformist", "cyber2077"):
            window.theme_controller.select(identity, persist=False)
            qt.processEvents()
            snapshot = [(w.objectName(), w.styleSheet(), w.font()) for w in (window, *window.findChildren(QLabel))]
            manifest = deepcopy(window.theme_controller.current.package["manifest"])
            window.theme_controller.select("an-idea", persist=False)
            window.theme_controller.select(identity, persist=False)
            qt.processEvents()
            assert [(w.objectName(), w.styleSheet(), w.font()) for w in (window, *window.findChildren(QLabel))] == snapshot
            assert window.theme_controller.current.package["manifest"] == manifest
    finally:
        window.close()


def test_locked_login_uses_public_bundle_and_retains_layout_across_restart(qt, tmp_path):
    from PySide6.QtCore import QPoint, Qt
    from app.ui.profile_application import ProfileApplication
    from tests.test_profile_login import owner
    from tests.test_profile_onboarding import close_controller
    from tests.test_vault_controls import build_synthetic

    manager = owner(tmp_path)
    controller = ProfileApplication(qt, manager.application_root, build_synthetic, manager=manager)
    try:
        controller.start()
        controller.window.theme_controller.select("an-idea")
        controller.transition(manager.lock)
        window = controller.window
        page, login = window.personal_profile_page, window.login_panel
        qt.processEvents()
        assert not manager.active and window.service is None
        assert window.theme_controller.current.identity == "an-idea"
        assert page.password.font().family() == "Outfit"
        assert page.password.palette().color(QPalette.ColorRole.Text).name() == "#f1ede3"
        assert page.password.palette().color(QPalette.ColorRole.PlaceholderText).name() == "#c7c5bc"
        assert page.unlock_button.palette().color(QPalette.ColorRole.ButtonText).name() == "#30332f"
        assert login.grab().toImage().pixelColor(20, 20).name() == "#30332f"
        assert window._content.graphicsEffect() is login.backdrop_blur
        window.activateWindow()
        fills = {}
        for focused in (page.password, page.unlock_button):
            focused.setFocus(Qt.FocusReason.TabFocusReason)
            qt.processEvents()
            assert focused.hasFocus()
            for control in (page.password, page.unlock_button):
                image = control.grab().toImage()
                x, y = image.width() // 2, image.height() // 2
                fill = image.pixelColor(x, image.height() // 6)
                assert all(image.pixelColor(px, py) == fill for px, py in (
                    (x, 0), (x, image.height() - 1), (0, y), (image.width() - 1, y),
                ))
                fills[control, control.hasFocus()] = fill
        for control in (page.password, page.unlock_button):
            assert fills[control, True] != fills[control, False]
        page.password.setFocus()
        qt.processEvents()
        login.grab().save(str(tmp_path / "an-idea-unlock.png"))
        for size in ((760, 600), (1280, 900)):
            window.resize(*size)
            qt.processEvents()
            assert window.rect().contains(login.geometry())
            for control in (page.password, page.unlock_button, page.more_button):
                bounds = control.rect().translated(control.mapTo(login.scroll.viewport(), QPoint()))
                assert login.scroll.viewport().rect().contains(bounds)
        collapsed = login.height()
        page.more_button.click()
        qt.processEvents()
        assert page.recovery.isVisible() and login.height() > collapsed
        page.more_button.click()
        qt.processEvents()
        assert login.height() == collapsed
    finally:
        close_controller(qt, controller)
    restarted = ProfileApplication(qt, manager.application_root, build_synthetic)
    try:
        restarted.start()
        assert restarted.window.theme_controller.current.identity == "an-idea"
        assert not restarted.manager.active
        assert restarted.window.personal_profile_page.password.font().family() == "Outfit"
    finally:
        close_controller(qt, restarted)


def test_interactive_controls_and_questionnaire_inherit_editorial_palette(qt):
    from PySide6.QtWidgets import QCheckBox
    from app.ui.interactive import InteractiveResponse
    from app.ui.questions import QuestionComposer
    from app.ui.theme_runtime import apply_theme_tree
    from tests.test_interactive_responses import document
    from tests.test_questions import batch

    window = MainWindow(None, "SYNTHETIC")
    try:
        window.theme_controller.select("an-idea", persist=False)
        response = InteractiveResponse(document(), window)
        apply_theme_tree(response)
        window.show()
        response.set_available_width(650)
        response.resize(650, response.sizeHint().height())
        response.show()
        qt.processEvents()
        assert all(w.font().family() == "Outfit" for w in response.findChildren(QLabel))
        choice = response.controls["status"][1]
        before = dict(response.state)
        choice.setCurrentIndex((choice.currentIndex() + 1) % choice.count())
        assert response.state != before
        assert choice.palette().color(QPalette.ColorRole.Text).name() == "#30332f"
        def has_gold(control):
            picture = control.grab().toImage()
            return any(picture.pixelColor(x, y).name() == "#b5a064"
                       for y in range(picture.height()) for x in range(min(24, picture.width())))
        for _, control in response.controls.values():
            if isinstance(control, QCheckBox):
                control.setChecked(True)
                assert has_gold(control)
        form = QuestionComposer(batch(), window)
        apply_theme_tree(form)
        form.resize(600, 420)
        form.show()
        qt.processEvents()
        field = form.fields["audience"].editor
        assert field.font().family() == "Outfit"
        assert field.palette().color(QPalette.ColorRole.Text).name() == "#30332f"
        for identity in ("work", "features"):
            control = form.fields[identity].buttons[0]
            control.setChecked(True)
            assert has_gold(control)
        field.setPlainText("Őrült tükörfúrógép")
        window.theme_controller.select("ocean", persist=False)
        window.theme_controller.select("an-idea", persist=False)
        assert field.toPlainText() == "Őrült tükörfúrógép"
    finally:
        window.close()


def test_checked_switch_is_gold_and_settings_reveal_blurred_transcript(qt):
    from app.ui.notification_settings import NotificationSwitch
    window = MainWindow(None, "SYNTHETIC")
    try:
        window.theme_controller.select("an-idea", persist=False)
        toggle = NotificationSwitch(window.settings_panel)
        for checked, expected in ((False, "#c7c5bc"), (True, "#b5a064")):
            toggle.setChecked(checked)
            QTest.qWait(250)
            assert toggle.grab().toImage().pixelColor(22, 12).name() == expected
        window.resize(1000, 800)
        window.show()
        window.chat.add_message("Agent", "```text\nA dark code surface\n```")
        window.settings_panel.show()
        qt.processEvents()
        picture = window.settings_panel.grab().toImage()
        assert picture.pixelColor(500, 400).name() != "#f1ede3"
        assert window.settings_panel.backdrop_blur is window._root.graphicsEffect()
    finally:
        window.close()


def test_default_startup_defers_new_font_io_until_selection(qt, monkeypatch):
    import app.ui.themes as themes
    reads = []
    original = themes._read_file
    def read(path, limit):
        if "an-idea" in path.parts:
            reads.append(path)
        return original(path, limit)
    monkeypatch.setattr(themes, "_read_file", read)
    window = MainWindow(None, "SYNTHETIC")
    try:
        assert window.theme_selector.findData("an-idea") >= 0
        assert reads and all(path.name == "theme.json" for path in reads)
        window.theme_controller.select("an-idea", persist=False)
        assert len([path for path in reads if path.suffix == ".ttf"]) == 3
        count = len(reads)
        window.theme_controller.select("original", persist=False)
        window.theme_controller.select("an-idea", persist=False)
        assert len(reads) == count
    finally:
        window.close()


def test_dialog_focus_tooltip_and_dropdown_use_scoped_palette(qt):
    from PySide6.QtCore import QPoint
    from PySide6.QtWidgets import QDialog, QLineEdit, QToolTip, QVBoxLayout
    from app.ui.theme_runtime import apply_theme_tree
    window = MainWindow(None, "SYNTHETIC")
    try:
        window.theme_controller.select("an-idea", persist=False)
        window.show()
        assert "settings_chevron.svg" not in window.settings_panel.styleSheet()
        assert "chevron-up.svg" not in window.styleSheet()
        dialog = QDialog(window)
        dialog.setObjectName("writeApproval")
        layout = QVBoxLayout(dialog)
        field = QLineEdit("A synthetic field")
        layout.addWidget(field)
        apply_theme_tree(dialog)
        dialog.show()
        field.setFocus()
        qt.processEvents()
        assert field.font().family() == "Outfit"
        assert field.grab().toImage().pixelColor(field.width() // 2, 0).name() == "#b5a064"
        dialog.hide()
        QToolTip.showText(window.mapToGlobal(QPoint(50, 50)), "A quiet place to think", window)
        qt.processEvents()
        tip = next(w for w in qt.topLevelWidgets() if w.metaObject().className() == "QTipLabel" and w.isVisible())
        assert tip.font().family() == "Outfit"
        assert tip.palette().color(QPalette.ColorRole.WindowText).name() == "#30332f"
        QToolTip.hideText()
        window.theme_controller.select("ocean", persist=False)
        assert "settings_chevron.svg" in window.settings_panel.styleSheet()
    finally:
        QToolTip.hideText()
        window.close()


def test_editorial_text_and_focus_contrast_on_actual_light_surfaces():
    palette = ThemeRepository().packages["an-idea"]["manifest"]["palette"]
    def luminance(value):
        channels = [int(value[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        channels = [v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4 for v in channels]
        return sum(value * weight for value, weight in zip(channels, (.2126, .7152, .0722)))
    def contrast(first, second):
        low, high = sorted((luminance(palette[first]), luminance(palette[second])))
        return (high + .05) / (low + .05)
    for foreground, background in (("text", "settings_top"), ("text_muted", "settings_top"),
            ("placeholder", "composer_top"), ("placeholder", "question_input_background"),
            ("action_text", "accent"), ("dialog_text", "dialog_surface"), ("dialog_muted", "dialog_input")):
        assert contrast(foreground, background) >= 4.5
    for background in ("settings_top", "composer_top", "surface", "question_input_background"):
        assert contrast("focus", background) >= 3.0


def test_bad_secondary_font_preserves_preferences_and_releases_primary(qt, tmp_path, monkeypatch):
    import app.ui.themes as themes
    prefs = JsonStore(tmp_path / "ui.json")
    prefs.save({"unrelated": True})
    original_read = themes._read_file
    def read(path, limit):
        return b"invalid font" if path.name == "Newsreader.ttf" else original_read(path, limit)
    monkeypatch.setattr(themes, "_read_file", read)
    ids = []
    original_add = QFontDatabase.addApplicationFontFromData
    def add(data):
        identity = original_add(data)
        ids.append(identity)
        return identity
    monkeypatch.setattr(QFontDatabase, "addApplicationFontFromData", staticmethod(add))
    window = MainWindow(None, "SYNTHETIC", preferences_store=prefs)
    try:
        before = prefs.path.read_bytes(), window.styleSheet()
        with pytest.raises(ThemeError):
            window.theme_controller.select("an-idea")
        assert (prefs.path.read_bytes(), window.styleSheet()) == before
        assert window.theme_controller.current.identity == "original"
        assert len(ids) == 2 and ids[0] >= 0 and ids[1] == -1
        assert not QFontDatabase.applicationFontFamilies(ids[0])
    finally:
        window.close()


def test_imported_theme_descriptions_are_inert_tooltip_text_and_refresh(qt):
    from PySide6.QtCore import Qt
    window = MainWindow(None, "SYNTHETIC")
    try:
        controls = window.settings_panel.theme_controls
        package = {"manifest": {"version": 1, "id": "description", "name": "Description",
                   "description": '<img src="file:///do-not-read.png">'}, "assets": {}}
        window.theme_controller.repository.add(package)
        controls.refresh()
        index = window.theme_selector.findData("description")
        tip = window.theme_selector.itemData(index, Qt.ItemDataRole.ToolTipRole)
        assert "<img" not in tip and "&lt;img" in tip
        package["manifest"]["description"] = "Updated description"
        window.theme_controller.repository.add(package)
        controls.refresh()
        assert "Updated description" in window.theme_selector.itemData(index, Qt.ItemDataRole.ToolTipRole)
    finally:
        window.close()


def test_live_progress_entries_use_charcoal_before_and_after_theme_switch(qt, tmp_path):
    from app.runtime.semantic_progress import NarrativeItem, OperationKind
    window = MainWindow(None, "SYNTHETIC")
    try:
        window.resize(1280, 800)
        window.show()
        window._intro_active = False
        window.startup_greeting.hide()
        window._position_overlays()
        window.theme_controller.select("an-idea", persist=False)
        chat = window.chat
        chat.semantic_progress_enabled = True
        chat.set_thinking(True)
        note = "I'll inspect the supplied files, then check the requested changes."
        chat.append_narrative(NarrativeItem("note", note))
        chat.append_narrative(NarrativeItem("inspect", operation=OperationKind.INSPECT))
        chat.append_narrative(NarrativeItem("read", operation=OperationKind.READ))
        qt.processEvents()
        timeline = chat._active_timeline
        window.grab().save(str(tmp_path / "live-progress.png"))

        def check_charcoal():
            assert timeline.entries[0].palette().color(QPalette.ColorRole.Text).name() == "#30332f"
            assert timeline.entries[0].font().family() == "Outfit"
            for row in timeline.entries[1:]:
                if hasattr(row, "caption"):
                    for label in row.findChildren(QLabel):
                        assert label.palette().color(QPalette.ColorRole.WindowText).name() == "#30332f"

        check_charcoal()
        window.theme_controller.select("original", persist=False)
        qt.processEvents()
        assert timeline.entries[0].palette().color(QPalette.ColorRole.Text).name() == "#dedee0"
        assert timeline.entries[1].caption.palette().color(QPalette.ColorRole.WindowText).name() == "#858791"
        window.theme_controller.select("an-idea", persist=False)
        chat.append_narrative(NarrativeItem("later", "The files are available. I'll check the changes next."))
        qt.processEvents()
        check_charcoal()
        assert timeline.entries[-1].palette().color(QPalette.ColorRole.Text).name() == "#30332f"
        assert timeline.entries[0].text() == note
        for width, height in ((760, 600), (1280, 800)):
            window.resize(width, height)
            qt.processEvents()
            assert timeline.entries[0].height() >= timeline.entries[0].heightForWidth(timeline.entries[0].width())
            window.grab().save(str(tmp_path / f"live-progress-{width}.png"))
    finally:
        window.close()
        qt.processEvents()
