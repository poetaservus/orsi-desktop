"""Essential native controls, persistence and live motion-policy checks."""
import os
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QAbstractAnimation, QObject, QPoint, QPointF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QScrollArea, QWidget

from app.settings.motion import SPEEDS
from app.state.storage import JsonStore
from app.ui.localization import language_runtime
from app.ui.main_window import MainWindow


@pytest.fixture
def qt():
    application = QApplication.instance() or QApplication([])
    runtime = language_runtime()
    runtime.apply(runtime.prepare("en"))
    yield application
    runtime.apply(runtime.prepare("en"))
    application.processEvents()


@pytest.fixture
def windows(qt):
    opened = []

    def create(preferences):
        window = MainWindow(None, "SYNTHETIC", preferences_store=preferences)
        opened.append(window)
        window.resize(1000, 800)
        window.show()
        qt.processEvents()
        return window

    yield create
    for window in reversed(opened):
        window.close()
    qt.processEvents()


def appearance(window, qt):
    panel = window.settings_panel
    panel.show_section("Appearance")
    panel.show()
    qt.processEvents()
    return panel


def test_slider_commits_keyboard_and_mouse_changes_and_restores_after_restart(windows, qt, tmp_path):
    preferences = JsonStore(tmp_path / "ui_preferences_v1.json")
    preferences.save({"greeting_message": "Hello", "unrelated": {"keep": True}})
    original = preferences.path.read_bytes()
    window = windows(preferences)
    panel = appearance(window, qt)
    slider = window.animation_speed_slider
    motion_path = tmp_path / "motion_v1.json"
    assert not motion_path.exists()
    assert slider.value() == SPEEDS.index(1.0) and not slider.hasTracking()
    slider.setFocus()
    QTest.keyClick(slider, Qt.Key.Key_Right)
    QTest.keyClick(slider, Qt.Key.Key_Right)
    assert window.motion_controller.speed == 2.0
    assert JsonStore(motion_path).load()["speed"] == 2.0
    before_drag = motion_path.read_bytes()
    left = QPoint(15, slider.height() // 2)
    right = QPoint(slider.width() - 15, slider.height() // 2)
    QTest.mousePress(slider, Qt.MouseButton.LeftButton, pos=left)
    QTest.mouseMove(slider, right)
    assert panel.motion_controls.value_label.text() == "4×"
    assert window.motion_controller.speed == 2.0
    assert motion_path.read_bytes() == before_drag
    QTest.mouseRelease(slider, Qt.MouseButton.LeftButton, pos=right)
    assert window.motion_controller.speed == 4.0
    assert JsonStore(motion_path).load() == {"schema_version": 1, "reduced_motion": False, "speed": 4.0}
    window.close()
    restored = windows(preferences)
    assert restored.motion_controller.speed == 4.0
    assert restored.animation_speed_slider.value() == SPEEDS.index(4.0)
    assert restored.settings_panel.motion_controls.value_label.text() == "4×"
    assert preferences.path.read_bytes() == original


def test_other_animations_keep_speed_scaling_while_settings_navigation_is_immediate(windows, qt, tmp_path):
    window = windows(JsonStore(tmp_path / "ui.json"))
    panel = appearance(window, qt)
    gear = window.settings_button
    original_duration = gear.animation.duration()
    for speed, section in ((2.0, "General"), (1.0, "Appearance")):
        window.motion_controller.select(speed=speed)
        panel.show_section(section)
        index = panel.pages.currentIndex()
        assert panel.navigation_highlight.highlight.geometry() == panel.navigation[index].geometry()
        assert panel.navigation_highlight.animation.state() == QAbstractAnimation.State.Stopped
        assert panel.page_transition.animation.state() == QAbstractAnimation.State.Stopped
        assert panel.page_transition.cover.isHidden() and panel.page_transition.cover.picture.isNull()
        start_angle = gear.angle
        gear.pulse(180.0)
        assert gear.animation.duration() == round(original_duration / speed)
        assert gear.animation.state() == QAbstractAnimation.State.Running
        gear.animation.setCurrentTime(gear.animation.duration() // 2)
        assert start_angle < gear.angle < start_angle + 180.0 and gear.scale < 1.0
        gear.animation.setCurrentTime(gear.animation.duration())
        assert gear.angle == pytest.approx(start_angle + 180.0) and gear.scale == pytest.approx(1.0)


def test_settings_navigation_stays_immediate_and_reduced_motion_close_is_preserved(windows, qt, tmp_path):
    window = windows(JsonStore(tmp_path / "ui.json"))
    panel = appearance(window, qt)
    panel.show_section("General")
    panel.show_section("Appearance")
    assert panel.page_transition.animation.state() == QAbstractAnimation.State.Stopped
    assert panel.navigation_highlight.animation.state() == QAbstractAnimation.State.Stopped
    window.reduced_motion_toggle.click()
    assert window.motion_controller.reduced_motion
    assert panel.page_transition.animation.state() == QAbstractAnimation.State.Stopped
    assert panel.navigation_highlight.animation.state() == QAbstractAnimation.State.Stopped
    assert not panel.page_transition.cover.isVisible() and panel.page_transition.cover.picture.isNull()
    index = panel.pages.currentIndex()
    assert panel.navigation_highlight.highlight.geometry() == panel.navigation[index].geometry()
    panel.show_section("Models")
    assert panel.pages.currentIndex() == panel.section_names.index("Models")
    assert not panel.page_transition.cover.isVisible()
    assert panel.navigation_highlight.animation.state() == QAbstractAnimation.State.Stopped
    panel.close_button.click()
    assert not panel.isVisible() and not panel._close_pending
    assert panel.close_button.animation.state() == QAbstractAnimation.State.Stopped
    assert panel.close_button.scale == pytest.approx(1.0)


def test_reduced_motion_keeps_selected_speed_and_restores_editing(windows, qt, tmp_path):
    preferences = JsonStore(tmp_path / "ui.json")
    window = windows(preferences)
    panel = appearance(window, qt)
    window.motion_controller.select(speed=2.0)
    window.reduced_motion_toggle.click()
    assert not window.animation_speed_slider.isEnabled()
    assert window.animation_speed_slider.value() == SPEEDS.index(2.0)
    assert window.motion_controller.speed == 2.0
    assert panel.motion_controls.value_label.text() == "2×"
    window.reduced_motion_toggle.click()
    assert window.animation_speed_slider.isEnabled()
    assert window.motion_controller.speed == 2.0
    assert JsonStore(tmp_path / "motion_v1.json").load() == {
        "schema_version": 1, "reduced_motion": False, "speed": 2.0}
    assert "Reduced motion" not in panel.future_settings
    assert "High contrast" in panel.future_settings


def test_corrupt_preferences_are_preserved_and_motion_controls_are_unavailable(windows, qt, tmp_path):
    saved = tmp_path / "motion_v1.json"
    original = b'{"schema_version":1,"reduced_motion":false,"speed":true}'
    saved.write_bytes(original)
    window = windows(JsonStore(tmp_path / "ui.json"))
    panel = appearance(window, qt)
    assert window.motion_controller.settings.load_error
    assert not window.animation_speed_slider.isEnabled()
    assert not window.reduced_motion_toggle.isEnabled()
    assert panel.motion_controls.status.isVisible() and panel.motion_controls.status.text()
    window.reduced_motion_toggle.click()
    assert saved.read_bytes() == original
    assert not window.motion_controller.reduced_motion and window.motion_controller.speed == 1.0


def test_reduced_motion_keeps_busy_status_visible_and_semantic_timer_running(windows, qt, tmp_path):
    window = windows(JsonStore(tmp_path / "ui.json"))
    chat = window.chat
    chat.set_thinking(True)
    qt.processEvents()
    dots = chat.thinking_dots
    initial_activity = chat.activity_label.text()
    assert dots._active and dots.isVisible() and dots.is_running
    window.motion_controller.select(reduced_motion=True)
    assert dots._active and dots.isVisible() and not dots.is_running
    assert chat._response_timer.isActive() and chat._response_elapsed.isValid()
    assert chat.activity_label.text() == initial_activity and bool(initial_activity)
    assert chat.working_label.isVisible()
    window.motion_controller.select(reduced_motion=False)
    assert dots._active and dots.isVisible() and dots.is_running
    chat.set_thinking(False)
    assert not dots._active and not dots.isVisible() and not chat._response_timer.isActive()


def test_reduced_motion_finishes_hidden_paused_generated_image_fade(windows, qt, tmp_path):
    from app.ui.generated_image_frame import GeneratedImageFrame

    class LoadedImage(QObject):
        loaded = Signal(str)

        def image(self, reference):
            return image

    window = windows(JsonStore(tmp_path / "ui.json"))
    image = QImage(64, 64, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(QColor("#6272ac"))
    loader = LoadedImage(window)
    frame = GeneratedImageFrame(window)
    frame.hide()
    frame.show_result((SimpleNamespace(id="synthetic-image", name="generated.png"),), loader)
    assert frame.transition.state() == QAbstractAnimation.State.Paused
    assert frame.opacity < 1.0
    window.motion_controller.select(reduced_motion=True)
    assert frame.transition.state() == QAbstractAnimation.State.Stopped
    assert frame.opacity == pytest.approx(1.0)
    frame.show()
    qt.processEvents()
    rendered = frame.grab().toImage()
    assert rendered.pixelColor(rendered.rect().center()) == QColor("#6272ac")
    assert frame.transition.state() == QAbstractAnimation.State.Stopped


def test_reduced_motion_completes_grouped_intro_and_question_reveal_synchronously(windows, qt, tmp_path):
    from app.conversation.questions import QuestionBatch
    from app.ui.questions import QuestionComposer

    window = windows(JsonStore(tmp_path / "ui.json"))
    window.motion_controller.select(reduced_motion=True)
    window._leave_intro_mode()
    assert window._intro_transition is None and not window._intro_active
    assert window.composer.geometry() == window._composer_target_geometry()
    assert window.startup_greeting.isHidden()
    assert window.startup_greeting_opacity.opacity() == pytest.approx(0.0)
    window._activate_intro_mode()
    assert window._intro_transition is None and window._intro_active
    assert window.composer.geometry() == window._composer_target_geometry()
    assert window.startup_greeting.isVisible()
    assert window.startup_greeting_opacity.opacity() == pytest.approx(1.0)

    batch = QuestionBatch.model_validate_json('{"version":1,"questions":['
        '{"id":"details","title":"What would you like to make?","kind":"text"}]}')
    panel = window._question_panel = QuestionComposer(batch, window.composer)
    window._composer_stack.addWidget(panel)
    window._show_questions()
    assert window._approval_transition is None
    assert window._composer_stack.currentWidget() is panel
    assert window.composer.height() == window._question_height()
    assert window.composer.geometry() == window._composer_target_geometry()
    assert panel.minimumHeight() == 0
    assert panel.reveal_effect.opacity() == pytest.approx(1.0)
    assert not panel.reveal_effect.isEnabled()


def test_disabling_motion_completes_active_smooth_scroll_at_exact_target(windows, qt, tmp_path):
    from app.ui.motion import install_smooth_scroll

    window = windows(JsonStore(tmp_path / "ui.json"))
    area = QScrollArea(window)
    area.resize(320, 160)
    content = QWidget()
    content.resize(280, 2000)
    area.setWidget(content)
    area.show()
    qt.processEvents()
    scrolling = install_smooth_scroll(area)
    bar = area.verticalScrollBar()
    bar.setSingleStep(20)
    bar.setValue(200)

    def wheel():
        event = QWheelEvent(QPointF(10, 10), QPointF(10, 10), QPoint(), QPoint(0, -120),
                            Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                            Qt.ScrollPhase.NoScrollPhase, False)
        QApplication.sendEvent(area.viewport(), event)

    wheel()
    target = 200 + 20 * QApplication.wheelScrollLines()
    assert scrolling._animations[bar].state() == QAbstractAnimation.State.Running
    window.motion_controller.select(reduced_motion=True)
    assert bar.value() == target
    assert all(animation.state() == QAbstractAnimation.State.Stopped
               for animation in scrolling._animations.values())
    wheel()
    assert bar.value() == target + 20 * QApplication.wheelScrollLines()
    assert scrolling._animations[bar].state() == QAbstractAnimation.State.Stopped


def test_generation_placeholder_stays_visible_while_its_motion_stops_and_resumes(windows, qt, tmp_path):
    from app.ui.generation_placeholder import GenerationPlaceholder

    window = windows(JsonStore(tmp_path / "ui.json"))
    placeholder = GenerationPlaceholder(window)
    placeholder.show()
    placeholder.start()
    qt.processEvents()
    assert placeholder.active and placeholder.timer.isActive() and placeholder._clock.isValid()
    window.motion_controller.select(reduced_motion=True)
    assert placeholder.active and placeholder.isVisible()
    assert not placeholder.timer.isActive() and not placeholder._clock.isValid()
    assert placeholder.accessibleName() == "Generating image…"
    frozen = placeholder.grab().toImage()
    QTest.qWait(40)
    assert placeholder.grab().toImage() == frozen
    window.motion_controller.select(reduced_motion=False)
    assert placeholder.active and placeholder.isVisible()
    assert placeholder.timer.isActive() and placeholder._clock.isValid()
    placeholder.stop("Image generation stopped")
    window.motion_controller.select(reduced_motion=True)
    window.motion_controller.select(reduced_motion=False)
    assert not placeholder.active and not placeholder.timer.isActive()
