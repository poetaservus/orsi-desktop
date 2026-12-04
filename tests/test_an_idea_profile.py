"""An Idea profile surfaces stay readable without changing profile operations."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import QApplication, QLabel, QPushButton, QStyle, QStyleOptionButton

from app.ui.motion_runtime import MotionPolicy
from app.ui.personal_profile import ProfileChoice
from app.ui.profile_application import ProfileApplication
from app.ui.theme_runtime import apply_theme_tree
from app.vault.profiles import ProfileManager
from tests.test_profile_onboarding import close_controller
from tests.test_vault_controls import PASSWORD, build_synthetic


@pytest.fixture(scope="module")
def qt():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def profile(qt, tmp_path):
    root = tmp_path / "application"
    root.mkdir()
    manager = ProfileManager(root)
    manager.create(tmp_path / "disposable-profile", password=PASSWORD)
    controller = ProfileApplication(qt, root, build_synthetic, manager=manager)
    try:
        controller.start()
        window = controller.window
        window.theme_controller.select("an-idea")
        window.motion_controller.use_policy(MotionPolicy(reduced_motion=True))
        window.resize(1280, 1000)
        window.settings_panel.show_section("Personal profile")
        window.settings_panel.show()
        qt.processEvents()
        yield controller
    finally:
        close_controller(qt, controller)


def test_profile_tabs_have_light_controls_charcoal_text_and_gold_selection(qt, profile, tmp_path):
    window = profile.window
    page = window.personal_profile_page
    palette = window.theme_controller.current.palette
    surfaces = {palette[key] for key in ("surface", "surface_hover", "surface_pressed", "accent")}
    page.records.addItems(["Synthetic saved record one", "Synthetic saved record two"])
    page.records.setCurrentRow(0)
    for title in page.sections:
        page.show_section(title)
        qt.processEvents()
        window.grab().save(str(tmp_path / f"profile-{title.replace(' ', '-')}.png"))
        for button in page.findChildren(QPushButton):
            if button.isVisible() and button.isEnabled():
                assert button.palette().color(QPalette.ColorRole.ButtonText).name() == "#30332f", button.text()
                fill = button.grab().toImage().pixelColor(button.width() // 2, 3).name()
                assert fill in surfaces, (button.text(), fill)
        bar = page.tabs.tabBar()
        rect = bar.tabRect(page.tabs.currentIndex())
        picture = bar.grab().toImage()
        assert any(picture.pixelColor(x, y).name() == palette["accent"]
                   for x in range(rect.left(), rect.right() + 1)
                   for y in range(rect.bottom() - 2, rect.bottom() + 1))

    for field in (page.quota, page.backup_count, page.backup_days, page.kind, page.key):
        assert field.palette().color(QPalette.ColorRole.Base).name() == palette["surface"]
        assert field.palette().color(QPalette.ColorRole.Text).name() == "#30332f"

    page.show_section("Cloud access")
    page.policy.setCurrentIndex(1)
    qt.processEvents()
    for radio in page.policy.group.buttons():
        option = QStyleOptionButton()
        radio.initStyleOption(option)
        rect = radio.style().subElementRect(QStyle.SubElement.SE_RadioButtonIndicator, option, radio)
        ink = radio.grab().toImage().pixelColor(rect.center()).name()
        assert ink == palette["accent" if radio.isChecked() else "surface"]

    menu = page.manage_profile.menu()
    menu.popup(page.manage_profile.mapToGlobal(page.manage_profile.rect().bottomLeft()))
    qt.processEvents()
    assert menu.palette().color(QPalette.ColorRole.WindowText).name() == "#30332f"
    assert menu.grab().toImage().pixelColor(3, 3).name() == palette["surface"]
    menu.hide()

    for width, height in ((760, 600), (1280, 1000)):
        window.resize(width, height)
        for title in page.sections:
            page.show_section(title)
            qt.processEvents()
            assert page.sections[title].horizontalScrollBar().maximum() == 0
            window.grab().save(str(tmp_path / f"profile-{title.replace(' ', '-')}-{width}.png"))
            bar = page.sections[title].verticalScrollBar()
            if bar.maximum():
                bar.setValue(bar.maximum())
                qt.processEvents()
                window.grab().save(str(tmp_path / f"profile-{title.replace(' ', '-')}-{width}-bottom.png"))
    assert page.records.count() == 2
    from tests.test_profile_number_fields import type_number
    page.show_section("Backups")
    page.sections["Backups"].ensureWidgetVisible(page.backup_count)
    qt.processEvents()
    type_number(qt, page.backup_count, 7)
    window.theme_controller.select("original", persist=False)
    qt.processEvents()
    original = page.styleSheet(), page.manage_profile.palette(), page.quota.palette(), page.key.palette()
    window.theme_controller.select("an-idea", persist=False)
    window.theme_controller.select("original", persist=False)
    qt.processEvents()
    assert (page.styleSheet(), page.manage_profile.palette(), page.quota.palette(), page.key.palette()) == original
    assert page.backup_count.value() == 7 and page.records.count() == 2


def test_profile_dialog_has_charcoal_canvas_and_readable_primary_action(qt, profile, tmp_path):
    window = profile.window
    dialog = ProfileChoice(profile.manager, parent=window)
    try:
        apply_theme_tree(dialog)
        dialog.show()
        qt.processEvents()
        picture = dialog.grab().toImage()
        picture.save(str(tmp_path / "profile-choice.png"))
        assert picture.pixelColor(20, 20).name() == "#30332f"
        primary = dialog.findChild(QPushButton, "profileChoicePrimary")
        assert primary.palette().color(QPalette.ColorRole.ButtonText).name() == "#30332f"
        assert primary.grab().toImage().pixelColor(primary.width() // 2, 3).name() == "#b5a064"
        assert dialog.location.palette().color(QPalette.ColorRole.Text).name() == "#f1ede3"
        for label in dialog.findChildren(QLabel):
            assert label.font().family() == "Outfit"
    finally:
        dialog.reject()
        dialog.close()
