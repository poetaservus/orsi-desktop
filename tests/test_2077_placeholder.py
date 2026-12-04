"""2077's procedural glitch stays inside the existing placeholder lifecycle."""
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtTest import QTest

from app.ui.themes import ThemeError, export_folder, import_folder, validate_manifest
from tests.test_conformist_placeholder import qt, scene, still


@pytest.mark.parametrize("ratio", [2 / 3, 1, 3 / 2])
def test_glitch_is_deterministic_opaque_and_changes_locally_across_aspects(scene, ratio):
    window, placeholder = scene
    window.theme_controller.select("cyber2077")
    placeholder.aspect_ratio = ratio
    placeholder.set_frame_width(280)
    quiet = still(placeholder, 1800)
    glitch = still(placeholder, 360)
    assert quiet == still(placeholder, 1800)
    assert quiet != glitch
    assert quiet.size() == glitch.size()
    assert quiet.pixelColor(5, 5).alpha() == 255
    # The dark fill remains unchanged through a burst; changes are confined to
    # narrow scan fragments and the split symbol, never a full-panel flash.
    changed = 0
    cyan = red = 0
    for y in range(14, quiet.height() - 14, 3):
        for x in range(14, quiet.width() - 14, 3):
            one, two = quiet.pixelColor(x, y), glitch.pixelColor(x, y)
            changed += one != two
            assert one.alpha() == two.alpha() == 255
            cyan += two.green() > two.red() + 25 and two.blue() > two.red() + 25
            red += two.red() > two.green() + 20
    pixels = len(range(14, quiet.height() - 14, 3)) * len(range(14, quiet.width() - 14, 3))
    assert 0 < changed < pixels * .35
    assert cyan > 5 and red > 5
    assert placeholder.width() == 280 and placeholder.height() == round(280 / ratio)


def test_glitch_theme_roundtrip_restores_other_placeholder_styles_exactly(scene, tmp_path):
    window, placeholder = scene
    original = still(placeholder, 360)
    window.theme_controller.select("conformist")
    dots = still(placeholder, 360)
    window.theme_controller.select("cyber2077")
    glitch = still(placeholder, 360)
    package = window.theme_controller.repository.packages["cyber2077"]
    imported = import_folder(export_folder(package, tmp_path / "export"))
    assert imported["manifest"]["image_placeholder"] == package["manifest"]["image_placeholder"]
    window.theme_controller.repository.add(imported)
    window.theme_controller.select("my-cyber2077")
    assert still(placeholder, 360) == glitch
    window.theme_controller.select("conformist")
    assert still(placeholder, 360) == dots
    window.theme_controller.select("ocean")
    assert still(placeholder, 360) == original
    window.theme_controller.select("original")
    assert still(placeholder, 360) == original


def test_glitch_uses_shared_pause_stop_and_reduced_motion_policy(scene, qt):
    window, placeholder = scene
    window.theme_controller.select("cyber2077")
    placeholder.start()
    assert placeholder.timer.interval() == 33 and placeholder.timer.isActive()
    window.motion_controller.select(speed=2.0)
    assert placeholder._motion_speed == 2.0
    window.motion_controller.select(reduced_motion=True)
    assert placeholder.active and not placeholder.timer.isActive() and not placeholder._clock.isValid()
    frozen = placeholder.grab().toImage()
    QTest.qWait(50)
    assert placeholder.grab().toImage() == frozen
    window.motion_controller.select(reduced_motion=False)
    assert placeholder.timer.isActive()
    for hide, show in ((lambda: placeholder.set_occluded(True), lambda: placeholder.set_occluded(False)),
                       (placeholder.hide, placeholder.show), (window.showMinimized, window.showNormal)):
        hide()
        qt.processEvents()
        assert not placeholder.timer.isActive() and not placeholder._clock.isValid()
        show()
        qt.processEvents()
        assert placeholder.timer.isActive()
    placeholder.stop("Image generation stopped")
    assert not placeholder.active and not placeholder.timer.isActive()
    assert placeholder.accessibleName() == "Image generation stopped"
    stopped = placeholder.grab().toImage()
    QTest.qWait(40)
    assert placeholder.grab().toImage() == stopped


@pytest.mark.parametrize("appearance", [
    {"style": "cyber_glitch", "accent": "cyan"},
    {"style": "cyber_glitch", "secondary": "#abc"},
    {"style": "cyber_glitch", "frequency": 90},
])
def test_glitch_accepts_only_bounded_cosmetic_colors(appearance):
    with pytest.raises(ThemeError):
        validate_manifest({"version": 1, "id": "custom", "name": "Custom", "image_placeholder": appearance})


def test_glitch_still_reveals_the_actual_source_image(scene, qt, tmp_path):
    from app.conversation.attachments import AttachmentStore
    from app.ui.generated_image_frame import GeneratedImageFrame
    from app.ui.message_images import MessageImageLoader
    from tests.test_message_images import image_bytes, wait_for
    window, _ = scene
    window.theme_controller.select("cyber2077")
    store = AttachmentStore(tmp_path / "images")
    reference = store.import_bytes(image_bytes("#345678", 64, 96), name="synthetic.png")
    loader = MessageImageLoader(store)
    frame = GeneratedImageFrame(window._content, aspect_ratio=2 / 3)
    frame.show()
    frame.start()
    try:
        assert frame.placeholder_appearance()["style"] == "cyber_glitch"
        frame.show_result((reference,), loader)
        wait_for(lambda: frame.opacity == 1.0)
        assert not frame.active and not frame.timer.isActive()
        assert frame.transition.duration() == 650
        picture = frame.grab().toImage()
        assert picture.pixelColor(picture.width() // 2, picture.height() // 2) == QColor("#345678")
        opened = []
        frame.activated.connect(lambda: opened.append(True))
        QTest.keyClick(frame, Qt.Key.Key_Return)
        assert opened == [True]
    finally:
        frame.stop()
        loader.clear()
        wait_for(lambda: loader.pool.activeThreadCount() == 0)
        frame.close()
