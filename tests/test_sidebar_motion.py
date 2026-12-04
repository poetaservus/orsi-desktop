"""Sidebar motion follows real Settings controls and leaves navigation/state intact."""
import pytest
from PySide6.QtCore import QAbstractAnimation, QEvent, QObject, QPoint, QRectF, QSize, Qt
from PySide6.QtGui import QPainter, QPixmap

from app.settings.motion import SPEEDS
from app.state.storage import JsonStore
from app.conversation.orchestrator import ConversationService
from app.conversation.store import ConversationStore
from app.ui.main_window import MainWindow
from tests.test_conversation import RecordingInference
from tests.test_progress_narrative import app
from tests.test_attachment_composer import wait_for


def create_window(tmp_path):
    preferences = JsonStore(tmp_path / "ui.json")
    preferences.save({"greeting_message": "Hello", "unrelated": {"keep": True}})
    service = ConversationService(RecordingInference(), ConversationStore(tmp_path / "chat.json"))
    window = MainWindow(service, "sidebar motion", preferences_store=preferences)
    window.show()
    return window, preferences


def test_original_wallpaper_cache_preserves_display_pixels_and_region_coordinates(app, tmp_path):
    window, _ = create_window(tmp_path)
    try:
        app.processEvents()
        surface = window._content.parentWidget()
        scale = surface.devicePixelRatioF()
        full = QPixmap(surface.size() * scale)
        full.setDevicePixelRatio(scale)
        painter = QPainter(full)
        surface.paint_background_region(painter, QRectF(surface.rect()), QRectF(surface.rect()))
        painter.end()
        cached = surface._background_cache[1].cacheKey()
        source = QRectF(100, 130, 120, 90)
        region = QPixmap(QSize(120, 90) * scale)
        region.setDevicePixelRatio(scale)
        painter = QPainter(region)
        surface.paint_background_region(painter, QRectF(0, 0, 120, 90), source)
        painter.end()
        assert cached == surface._background_cache[1].cacheKey()
        assert region.toImage() == full.toImage().copy(round(100 * scale), round(130 * scale),
                                                       round(120 * scale), round(90 * scale))
    finally:
        window.close()


@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_sidebar_wallpaper_has_a_smooth_gaussian_falloff(app, tmp_path, monkeypatch, scale):
    window, _ = create_window(tmp_path)
    try:
        window.history_dock.set_open(True, animated=False)
        sidebar = window.history_sidebar
        surface = sidebar._background_surface
        split = sidebar.mapTo(surface, QPoint()).x() + 120

        def split_wallpaper(painter, target, source):
            painter.fillRect(target, Qt.GlobalColor.black)
            edge = target.left() + split - source.left()
            painter.fillRect(QRectF(edge, target.top(), target.right() - edge, target.height()), Qt.GlobalColor.white)

        monkeypatch.setattr(surface, "paint_background_region", split_wallpaper)
        monkeypatch.setattr(sidebar, "devicePixelRatioF", lambda: scale)
        sidebar.invalidate_background()
        offset, pixmap = sidebar._blurred_background()
        image = pixmap.toImage()
        y = round((sidebar.height() // 2 - offset.y()) * scale)

        def value(x, row=y):
            return image.pixelColor(round((x - offset.x()) * scale), row).red()

        assert pixmap.devicePixelRatio() == scale
        values = [value(x) for x in (0, 84, 102, 120, 138, 156, 240)]
        assert values[0] == 0 and values[-1] == 255
        assert sorted(set(values)) == values
        assert 30 < values[2] < 55 and 200 < values[4] < 225
        assert 120 < values[3] < 135
        assert image.pixelColor(round(240 * scale), 0).alpha() == 255
        assert value(240, 0) == 255
    finally:
        window.close()


@pytest.mark.parametrize("size", [(1920, 1080), (760, 650)])
def test_transcript_stays_live_and_bottom_blur_is_bounded_during_slide(app, tmp_path, monkeypatch, size):
    window, _ = create_window(tmp_path)
    try:
        window.resize(*size)
        window._intro_active = False
        window._position_overlays()
        window.chat.add_message("Agent", "The answer must stay visible throughout the sidebar slide. " * 5)
        app.processEvents()
        softens = []
        original = window.bottom_glass._soften
        def soften(pixmap):
            softens.append(pixmap.size())
            return original(pixmap)
        monkeypatch.setattr(window.bottom_glass, "_soften", soften)
        message = window.chat._messages[0]
        for opening in (True, False):
            softens.clear()
            window.history_button.setChecked(opening)
            animation = window.history_dock.animation
            animation.pause()
            for frame in range(1, 12):
                animation.setCurrentTime(round(animation.duration() * frame / 12))
                app.processEvents()
                region = message.rect().translated(message.mapTo(window, QPoint()))
                visible = window.grab(region).toImage()
                message.hide()
                hidden = window.grab(region).toImage()
                message.show()
                assert visible != hidden, "Transcript is blank or obscured by a cached frame"
            assert len(softens) <= 2, f"Blur was recomputed {len(softens)} times during the slide"
            animation.setCurrentTime(animation.duration())
            app.processEvents()
        assert not window.bottom_glass._reuse_blur
        assert window.bottom_glass._transition_blur is None
    finally:
        wait_for(lambda: window._history_list_thread is None)
        window.close()


@pytest.mark.parametrize("size", [(1280, 800), (760, 650)])
@pytest.mark.parametrize("conversation", [False, True])
def test_composer_and_welcome_are_live_through_every_drawer_phase(app, tmp_path, size, conversation):
    window, _ = create_window(tmp_path)
    try:
        window.resize(*size)
        if conversation:
            window.chat.add_message("Agent", "A completed answer in this conversation.")
            window._intro_active = False
            window._position_overlays()
        window.input.setPlainText("Keep this draft visible")
        app.processEvents()
        assert window.startup_greeting.isVisible() == (not conversation)
        for opening in (True, False):
            window.history_button.setChecked(opening)
            animation = window.history_dock.animation
            animation.pause()
            for phase in (.25, .5, .75):
                animation.setCurrentTime(round(animation.duration() * phase))
                app.processEvents()
                assert window.startup_greeting_opacity.opacity() == pytest.approx(1.)
                widgets = (window.composer,) if conversation else (window.composer, window.startup_greeting)
                for widget in widgets:
                    region = widget.rect().translated(widget.mapTo(window, QPoint()))
                    visible = window.grab(region).toImage()
                    widget.hide()
                    hidden = window.grab(region).toImage()
                    widget.show()
                    assert visible != hidden, "A captured transition frame is hiding a live control"
                assert window.input.toPlainText() == "Keep this draft visible"
            animation.setCurrentTime(animation.duration())
            app.processEvents()
        assert window.input.isEnabled() and window.startup_greeting.isVisible() == (not conversation)
    finally:
        wait_for(lambda: window._history_list_thread is None)
        window.close()


def test_drawer_motion_does_not_reflow_a_formatted_conversation(app, tmp_path):
    window, _ = create_window(tmp_path)
    widths = []
    class ResizeWatch(QObject):
        def eventFilter(self, watched, event):
            if event.type() == QEvent.Type.Resize:
                widths.append(event.size().width())
            return False
    watcher = ResizeWatch(window)
    window.chat.viewport().installEventFilter(watcher)
    try:
        window._intro_active = False
        window._position_overlays()
        for index in range(14):
            window.chat.add_message("Agent", f"### Result {index}\n\n" + "A formatted explanation with **important details**. " * 12
                + "\n\n```python\nprint('synthetic')\n```\n")
        app.processEvents()
        widths.clear()
        window.history_button.click()
        animation = window.history_dock.animation
        animation.pause()
        for frame in range(1, 13):
            animation.setCurrentTime(round(animation.duration() * frame / 12))
            app.processEvents()
        assert len(set(widths)) <= 2, f"Drawer caused {len(set(widths))} distinct chat layouts"
        assert window.history_dock.width() == 272
        assert window.chat.width() == window._root.width() - 272
        assert len(window.chat._messages) == 14
        widths.clear()
        window.history_button.click()
        animation.pause()
        for frame in range(1, 13):
            animation.setCurrentTime(round(animation.duration() * frame / 12))
            app.processEvents()
        assert len(set(widths)) <= 2, f"Closing caused {len(set(widths))} distinct chat layouts"
        assert window.history_dock.width() == 0 and window.chat.width() == window._root.width()
        assert window.chat_host._locked_width is None
    finally:
        wait_for(lambda: window._history_list_thread is None)
        window.close()


@pytest.mark.parametrize("change", ["resize", "theme"])
def test_resizing_or_retheming_finishes_slide_and_releases_width_lock(app, tmp_path, change):
    window, _ = create_window(tmp_path)
    try:
        window.chat.add_message("Agent", "An existing answer remains in this conversation.")
        window._intro_active = False
        window._position_overlays()
        window.input.setPlainText("Keep this draft through layout changes")
        window.history_button.click()
        dock = window.history_dock
        dock.animation.pause()
        dock.animation.setCurrentTime(dock.animation.duration() // 2)
        assert dock._moving and window.chat_host._locked_width is not None
        if change == "resize":
            window.resize(980, 740)
        else:
            window.theme_controller.select("conformist", persist=False)
        app.processEvents()
        assert dock.animation.state() == QAbstractAnimation.State.Stopped
        assert dock.width() == 272 and dock.sidebar.isVisible()
        assert dock.parentWidget().layout().isEnabled()
        assert not dock._moving and not window.bottom_glass._reuse_blur
        assert window.chat_host._locked_width is None
        assert window.chat.width() == window._root.width() - 272
        assert window.input.toPlainText() == "Keep this draft through layout changes"
    finally:
        wait_for(lambda: window._history_list_thread is None)
        window.close()


def test_sidebar_reveal_uses_live_settings_speed_and_reduced_motion_without_reblurring(app, tmp_path):
    window, preferences = create_window(tmp_path)
    original = preferences.path.read_bytes()
    animation = window.history_dock.animation
    try:
        window.chat.add_message("Agent", "An existing answer remains in this conversation.")
        window._intro_active = False
        window._position_overlays()
        window.input.setPlainText("Keep this unsent draft")
        panel = window.settings_panel
        panel.show_section("Appearance")
        panel.show()
        app.processEvents()
        window.animation_speed_slider.setValue(SPEEDS.index(0.5))
        panel.hide()
        window.history_button.click()
        assert animation.state() == QAbstractAnimation.State.Running
        assert animation.duration() == 560
        animation.pause()
        animation.setCurrentTime(animation.duration() // 2)
        app.processEvents()
        dock, sidebar = window.history_dock, window.history_sidebar
        assert 0 < dock.width() < sidebar.width() == 272
        assert window.chat.width() == window._root.width() - 272
        cached = sidebar._backdrop[1].cacheKey()
        animation.setCurrentTime(round(animation.duration() * .75))
        app.processEvents()
        assert sidebar._backdrop[1].cacheKey() == cached
        assert 0 < dock.width() < 272

        panel.show()
        app.processEvents()
        window.animation_speed_slider.setValue(SPEEDS.index(2.0))
        assert animation.duration() == 140
        window.reduced_motion_toggle.click()
        assert animation.state() == QAbstractAnimation.State.Stopped
        assert dock.width() == 272 and sidebar.isVisible()
        assert dock.parentWidget().layout().isEnabled()
        assert not dock._moving and not window.bottom_glass._reuse_blur
        assert window.chat_host._locked_width is None
        panel.hide()
        window.history_button.click()
        assert dock.width() == 0 and sidebar.isHidden()
        window.history_button.click()
        assert dock.width() == 272 and sidebar.isVisible()
        assert animation.state() == QAbstractAnimation.State.Stopped

        window.reduced_motion_toggle.click()
        window.animation_speed_slider.setValue(SPEEDS.index(0.5))
        window.history_button.click()
        animation.pause()
        animation.setCurrentTime(animation.duration() // 2)
        interrupted_width = dock.width()
        assert 0 < interrupted_width < 272
        window.history_button.click()
        assert dock.width() == interrupted_width  # Reversal continues from the visible edge.
        assert animation.state() == QAbstractAnimation.State.Running
        animation.setCurrentTime(animation.duration())
        app.processEvents()
        assert dock.width() == 272 and sidebar.isVisible()
        assert window.input.toPlainText() == "Keep this unsent draft"
        assert not window.service.inference.calls
        assert preferences.path.read_bytes() == original
        assert JsonStore(tmp_path / "motion_v1.json").load() == {
            "schema_version": 1, "reduced_motion": False, "speed": 0.5}
        first, second = window.app_controls_separator, window.history_controls_separator
        assert first.size() == second.size() and first.width() == 1 and first.height() == 14
        assert window.settings_button.geometry().right() < second.x() < window.history_button.x()
        assert window.history_button.geometry().right() < window.app_controls.width()
    finally:
        wait_for(lambda: window._history_list_thread is None)
        window.close()


@pytest.mark.parametrize("clear_profile", [False, True])
def test_interrupted_sidebar_reveal_is_cancelled_on_close_or_profile_clear(app, tmp_path, clear_profile):
    window, _ = create_window(tmp_path)
    try:
        window.history_button.click()
        animation = window.history_dock.animation
        animation.pause()
        animation.setCurrentTime(animation.duration() // 2)
        app.processEvents()
        assert 0 < window.history_dock.width() < 272
        if clear_profile:
            window._clear_profile_view()
        else:
            window.close()
        assert animation.state() == QAbstractAnimation.State.Stopped
        assert window.history_dock.width() == 0 and window.history_sidebar.isHidden()
        assert window.history_dock.parentWidget().layout().isEnabled()
        assert not window.history_dock._moving and not window.bottom_glass._reuse_blur
        wait_for(lambda: window._history_list_thread is None)
        app.processEvents()
        assert window.history_sidebar.isHidden() and window.history_dock.width() == 0
        if clear_profile:
            assert window.history_sidebar.list.count() == 0 and not window.history_button.isEnabled()
    finally:
        wait_for(lambda: window._history_list_thread is None)
        window.close()
