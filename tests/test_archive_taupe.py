"""Static archival paper stays local, cached, portable and scoped to An Idea."""
import os
from copy import deepcopy
from uuid import uuid4

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, QRect, QRectF
from PySide6.QtGui import QColor, QPainter, QPixmap
from PySide6.QtWidgets import QApplication

from app.conversation.orchestrator import ConversationService
from app.conversation.store import ConversationStore
from app.state.storage import JsonStore
from app.ui.login_appearance import LoginAppearance
from app.ui.main_window import MainWindow
from app.ui.theme_runtime import PreparedTheme
from app.ui.themes import ThemeError, ThemeRepository, export_folder, import_folder, validate_manifest
from tests.test_conversation import RecordingInference


@pytest.fixture(scope="module")
def qt():
    return QApplication.instance() or QApplication([])


@pytest.mark.parametrize("background", [
    {"type": "solid", "color": "#bdb5a6", "finish": "script"},
    {"type": "solid", "color": "#bdb5a6", "finish": "archive-paper"},
    {"type": "solid", "color": "#bdb5a6", "texture": "grain.png"},
    {"type": "solid", "color": "#bdb5a6", "finish": "archive-paper", "atmosphere": "tone.png", "texture": "../grain.png", "shadow": "shadow.png"},
    {"type": "solid", "color": "#bdb5a6", "finish": "archive-paper", "atmosphere": "tone.png", "texture": "https://example.com/grain.png", "shadow": "shadow.png"},
    {"type": "solid", "color": "#bdb5a6", "finish": "archive-paper", "atmosphere": "tone.png", "texture": "grain.png", "shadow": "shadow.svg"},
])
def test_paper_finish_is_bounded_inert_local_data(background):
    with pytest.raises(ThemeError):
        validate_manifest({"version": 1, "id": "custom", "name": "Custom", "background": background})


@pytest.mark.parametrize("legacy_texture", [False, True])
def test_paper_assets_export_and_custom_login_cache_excludes_images(qt, tmp_path, legacy_texture):
    package = deepcopy(ThemeRepository().packages["an-idea"])
    if legacy_texture:
        # Older custom exports have a texture. Use a local PNG from the package.
        package["manifest"]["background"]["texture"] = "paper-grain.png"
        package["assets"]["paper-grain.png"] = package["assets"]["composer-shadow.png"]
    exported = import_folder(export_folder(package, tmp_path / "export"))
    assert exported["assets"] == package["assets"]
    assert {"paper-atmosphere.png", "composer-shadow.png"} <= set(exported["assets"])
    prepared = PreparedTheme(exported)
    cache = LoginAppearance(tmp_path / "appearance.json")
    profile_id = str(uuid4())
    try:
        assert (prepared.paper_texture is not None) == legacy_texture
        cache.remember(prepared, profile_id)
        value = cache._load()
        assert value["overrides"]["background"] == {"type": "solid", "color": "#bdb5a6"}
        data = cache.store.path.read_bytes()
        assert b"paper-grain" not in data and b"composer-shadow" not in data and b"paper-atmosphere" not in data and b"assets" not in data
        forged = deepcopy(value)
        forged["overrides"]["background"] = deepcopy(exported["manifest"]["background"])
        cache.store.save(forged)
        with pytest.raises(ValueError):
            cache._load()
    finally:
        prepared.close()
    assert prepared.paper_texture is prepared.paper_atmosphere is prepared.paper_shadow is prepared.background_cache is None


def test_static_paper_cache_region_sampling_and_opaque_composer(qt, tmp_path):
    window = MainWindow(None, "SYNTHETIC")
    try:
        window.resize(1280, 800)
        window.show()
        window._intro_active = True
        window.startup_greeting_opacity.setOpacity(1)
        window._position_overlays()
        geometry = window.composer.geometry()
        window.theme_controller.select("an-idea", persist=False)
        qt.processEvents()
        assert window.composer.geometry() == geometry
        theme = window.theme_controller.current
        assert theme.background["color"] == "#bdb5a6"
        assert theme.paper_texture is None and theme.paper_shadow.size().width() == 176
        assert theme.paper_atmosphere.depth() == 64
        assert theme.palette["composer_top"] == theme.palette["composer_middle"] == theme.palette["composer_bottom"] == "#f1ede3"
        surface = window._content
        for width, height in ((1280, 800), (760, 600)):
            window.resize(width, height)
            qt.processEvents()
            full = QPixmap(surface.size())
            painter = QPainter(full)
            surface.paint_background_region(painter, QRectF(full.rect()), QRectF(full.rect()))
            painter.end()
            cache_key = theme.background_cache.cacheKey()
            image = full.toImage()
            assert image.pixelColor(width // 2, height // 4) != image.pixelColor(5, 5)
            region = QPixmap(120, 90)
            painter = QPainter(region)
            source = QRectF(100, 130, 120, 90)
            surface.paint_background_region(painter, QRectF(region.rect()), source)
            painter.end()
            assert region.toImage() == full.copy(source.toRect()).toImage()
            assert theme.background_cache.cacheKey() == cache_key
            picture = window.composer.grab().toImage()
            assert picture.pixelColor(picture.width() // 2, 20) == QColor("#f1ede3")
            shadow_point = window.composer.mapTo(surface, QPoint(window.composer.width() // 2, window.composer.height() + 8))
            actual = surface.grab().toImage().pixelColor(shadow_point)
            backdrop = image.pixelColor(shadow_point)
            assert actual.lightnessF() < backdrop.lightnessF()
            window.grab().save(str(tmp_path / f"archive-home-{width}.png"))
        window.theme_controller.select("original", persist=False)
        assert theme.paper_texture is theme.paper_atmosphere is theme.paper_shadow is theme.background_cache is None
        assert window.theme_controller.current.paper_shadow is None
    finally:
        window.close()


def test_paper_vignette_has_smooth_falloff_at_display_resolution(qt):
    window = MainWindow(None, "SYNTHETIC")
    try:
        window.resize(1200, 820)
        window.theme_controller.select("an-idea", persist=False)
        window.show()
        qt.processEvents()
        pixmap = window.theme_controller.current.background_cache
        assert pixmap.devicePixelRatio() == window.devicePixelRatioF()
        image = pixmap.toImage()
        center = image.width() // 2
        for y in (image.height() // 5, image.height() // 2):
            row = [sum(image.pixelColor(x, y).getRgb()[:3]) for x in range(image.width())]
            assert row[center] - row[0] > 20
            assert row[:center] == sorted(row[:center])
            assert row[center:] == sorted(row[center:], reverse=True)
            assert max(abs(first - second) for first, second in zip(row, row[1:])) <= 3
    finally:
        window.close()


@pytest.mark.parametrize("size", [(1000, 720), (760, 600)])
def test_new_chat_animation_leaves_no_shadow_trails(qt, tmp_path, size):
    store = ConversationStore(tmp_path / "conversation.json")
    store.append("user", "Synthetic previous question")
    store.append("assistant", "Synthetic previous answer")
    service = ConversationService(RecordingInference(), store)
    window = MainWindow(service, "SYNTHETIC", preferences_store=JsonStore(tmp_path / "ui.json"))
    try:
        window.resize(*size)
        window.theme_controller.select("an-idea", persist=False)
        window.show()
        qt.processEvents()
        previous_session = store.session_id
        old_geometry = window.composer.geometry()
        window.new_session_button.click()
        transition = window._intro_transition
        assert transition is not None
        transition.pause()
        # Paint separate animation frames, exercising Qt's normal dirty regions.
        # QWidget.grab() would repaint the widget and could hide this defect.
        duration = transition.duration()
        for time in (*range(0, duration, 17), duration):
            transition.setCurrentTime(time)
            qt.processEvents()
        qt.processEvents()
        composer = window.composer.geometry()
        assert composer.y() < old_geometry.y() and window._intro_active
        assert not window.chat._messages and store.session_id == previous_session
        assert not service.inference.calls
        surface = window._content
        region = QRect(composer.x() + 60, composer.bottom() + 60,
                       composer.width() - 120, surface.height() - composer.bottom() - 60)
        top_left = surface.mapTo(window, region.topLeft())
        screen = window.screen().grabWindow(window.winId())
        assert not screen.isNull()
        ratio = screen.devicePixelRatioF()
        pixels = QRect(round(top_left.x() * ratio), round(top_left.y() * ratio),
                       round(region.width() * ratio), round(region.height() * ratio))
        observed = screen.copy(pixels).toImage()
        # A fresh explicit repaint is the reference for the settled shadow.
        window.bottom_glass.repaint()
        qt.processEvents()
        clean = window.screen().grabWindow(window.winId()).copy(pixels).toImage()
        screen.save(str(tmp_path / "new-chat-after-animation.png"))
        assert observed == clean, "Composer shadow remains at earlier animation positions"
    finally:
        window.close()
        service.shutdown()
        qt.processEvents()


def test_taupe_text_chart_and_focus_contrast(qt):
    theme = PreparedTheme(ThemeRepository().packages["an-idea"])
    try:
        def luminance(value):
            color = QColor(value)
            channels = [color.redF(), color.greenF(), color.blueF()]
            channels = [v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4 for v in channels]
            return sum(v * w for v, w in zip(channels, (.2126, .7152, .0722)))
        def contrast(first, second):
            low, high = sorted((luminance(first), luminance(second)))
            return (high + .05) / (low + .05)
        base = theme.background["color"]
        for role in ("text", "text_muted", "status_text"):
            assert contrast(theme.palette[role], base) >= 4.5
        for role in ("focus", *(f"chart_series_{index}" for index in range(1, 6))):
            assert contrast(theme.palette[role], base) >= 3.0
    finally:
        theme.close()
