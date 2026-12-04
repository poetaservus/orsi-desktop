"""Real Qt regressions for the paper theme's remaining gray controls."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPalette
from PySide6.QtWidgets import QApplication, QWidget

from app.state.storage import JsonStore
from app.ui.main_window import MainWindow
from app.ui.theme_runtime import color


@pytest.fixture(scope="module")
def qt():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(qt, tmp_path):
    window = MainWindow(None, "SYNTHETIC", preferences_store=JsonStore(tmp_path / "ui.json"))
    window.resize(1280, 800)
    window.theme_controller.select("an-idea", persist=False)
    window.show()
    qt.processEvents()
    yield window
    window.close()
    qt.processEvents()


@pytest.mark.parametrize("previous_turns", [0, 1])
def test_live_technical_details_use_main_text_on_every_turn(window, qt, previous_turns, tmp_path):
    chat = window.chat
    chat.semantic_progress_enabled = True
    for index in range(previous_turns + 1):
        chat.add_message("user", f"Synthetic request {index}")
        chat.set_thinking(True)
        chat.record_activity("Synthetic local work detail")
        qt.processEvents()
        if index == previous_turns:
            window.grab().save(str(tmp_path / "technical-details.png"))
            assert chat.technical_toggle.palette().color(QPalette.ColorRole.ButtonText).name() == "#30332f"
            chat.technical_toggle.click()
            assert chat.technical_details.isVisible()
            assert chat.technical_details.palette().color(QPalette.ColorRole.Text).name() == "#30332f"
            assert chat.technical_toggle.font().family() == "Outfit"
            window.theme_controller.select("original", persist=False)
            assert chat.technical_toggle.palette().color(QPalette.ColorRole.ButtonText).name() == "#b1b8c8"
            assert chat.technical_details.palette().color(QPalette.ColorRole.Text).name() == "#c7cad2"
            window.theme_controller.select("an-idea", persist=False)
            assert chat.technical_toggle.palette().color(QPalette.ColorRole.ButtonText).name() == "#30332f"
        duration = chat.set_thinking(False)
        chat.add_message("Agent", "Synthetic answer", duration_seconds=duration)


def test_visualize_eye_uses_answer_text_color_and_follows_theme_switch(window, qt, tmp_path):
    chat = window.chat
    chat.set_interactive_enabled(True)
    chat.set_visualization_available(True)
    band = chat.add_message("Agent", "Synthetic answer for visualization.", message_key=("synthetic", 0))
    button = band.visualize_button
    assert button.isEnabled() and band.can_visualize
    button.show()
    qt.processEvents()

    def ink():
        image = button.grab().toImage()
        image.save(str(tmp_path / "visualize-eye.png"))
        return {image.pixelColor(x, y).name()
                for x in range(5, image.width() - 5) for y in range(5, image.height() - 5)}

    assert "#30332f" in ink()
    window.theme_controller.select("original", persist=False)
    assert "#b7b8bd" in ink()
    window.theme_controller.select("an-idea", persist=False)
    assert "#30332f" in ink()


@pytest.mark.parametrize("focused", [True, False])
def test_selected_history_text_stays_charcoal_with_and_without_focus(window, qt, tmp_path, focused):
    sidebar = window.history_sidebar
    sidebar.populate([
        {"session_id": "synthetic-current", "title": "Current synthetic conversation",
         "updated_at": "2026-11-13T12:00:00+00:00", "current": True},
        {"session_id": "synthetic-previous", "title": "Previous synthetic conversation",
         "updated_at": "2026-11-12T12:00:00+00:00", "current": False},
    ])
    window.history_dock.set_open(True)
    window.history_dock.animation.setCurrentTime(window.history_dock.animation.duration())
    window.activateWindow()
    (sidebar.list if focused else sidebar.search).setFocus()
    qt.processEvents()
    assert sidebar.list.hasFocus() == focused
    item = sidebar.list.currentItem()
    assert item.data(Qt.ItemDataRole.UserRole) == "synthetic-current" and item.isSelected()
    image = sidebar.list.viewport().grab(sidebar.list.visualItemRect(item)).toImage()
    image.save(str(tmp_path / "selected-history.png"))
    ink = sum(image.pixelColor(x, y).name() == "#30332f"
              for x in range(image.width()) for y in range(image.height()))
    assert ink > 30, "Selected conversation loses its charcoal title/date ink"


def test_notification_preview_icon_uses_text_color_and_restores_original(window):
    button = window.notification_sound.preview
    assert button.isEnabled()

    def ink():
        image = button.icon().pixmap(button.iconSize(), QIcon.Mode.Normal).toImage()
        return image.pixelColor(image.width() // 2, image.height() // 2).name()

    assert ink() == "#30332f"
    window.theme_controller.select("original", persist=False)
    assert ink() == "#e4e5eb"
    window.theme_controller.select("an-idea", persist=False)
    assert ink() == "#30332f"


def test_settings_reveal_existing_blur_with_readable_translucent_tint(window, qt, tmp_path):
    window._intro_active = False
    window.startup_greeting.hide()
    window._position_overlays()
    band = window.chat.add_message("Agent", "```text\n" + "Synthetic dark code surface\n" * 14 + "```")
    panel = window.settings_panel
    panel.show_section("About")
    panel.show()
    qt.processEvents()
    shown = window.grab().toImage()
    shown.save(str(tmp_path / "settings-blur.png"))
    assert window._root.graphicsEffect() is panel.backdrop_blur
    assert panel.backdrop_blur.blurRadius() > 0 and panel.graphicsEffect() is None
    tint = color(window.theme_controller.current.palette["settings_overlay"])
    assert 0 < tint.alpha() < 255
    band.hide()
    qt.processEvents()
    hidden = window.grab().toImage()
    changed = sum(shown.pixelColor(x, y) != hidden.pixelColor(x, y)
                  for x in range(300, shown.width() - 30, 8)
                  for y in range(250, shown.height() - 40, 8))
    assert changed > 50, "Opaque settings background still hides the blurred conversation"
    panel.hide()
    qt.processEvents()
    assert window._root.graphicsEffect() is None and window._root.isEnabled()


def test_settings_keeps_taupe_and_softens_a_sharp_edge(window, qt):
    class ToneStep(QWidget):
        def paintEvent(self, event):
            with QPainter(self) as painter:
                painter.fillRect(self.rect(), QColor("#30332f"))
                painter.fillRect(self.width() // 2, 0, self.width(), self.height(), QColor("#c0b8a9"))

    marker = ToneStep(window._root)
    marker.setGeometry(370, 480, 620, 180)
    marker.show()
    marker.raise_()
    qt.processEvents()
    edge = marker.mapTo(window, QPoint(marker.width() // 2, marker.height() // 2))
    backdrop_before = window.grab()
    ratio = backdrop_before.devicePixelRatio()
    backdrop_before = backdrop_before.toImage()
    panel = window.settings_panel
    panel.show_section("About")
    panel.show()
    qt.processEvents()
    backdrop_after = window.grab().toImage()

    def pixel(image, dx):
        return image.pixelColor(round((edge.x() + dx) * ratio), round(edge.y() * ratio))

    assert pixel(backdrop_before, 75) == pixel(backdrop_after, 75) == QColor("#c0b8a9")
    row = [pixel(backdrop_after, x).red() for x in range(-45, 46)]
    assert row == sorted(row)
    assert row[16] < row[29] < row[45] < row[61] < row[74]
    assert max(second - first for first, second in zip(row, row[1:])) <= 2
