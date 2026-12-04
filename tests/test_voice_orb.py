"""Compare the native circle against independently rendered website Canvas frames."""
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image, ImageChops, ImageFilter, ImageStat
from PySide6.QtCore import QByteArray, QBuffer, QIODevice, QRectF
from PySide6.QtGui import QImage, QPainter

from app.ui.voice_orb import paint_wave_circle


FIXTURES = Path(__file__).parent / "fixtures" / "voice_waves"


def render(seconds, size=116):
    image = QImage(size, size, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(0)
    painter = QPainter(image)
    paint_wave_circle(painter, QRectF(0, 0, size, size), seconds)
    painter.end()
    data = QByteArray()
    buffer = QBuffer(data)
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    image.save(buffer, "PNG")
    buffer.close()
    return Image.open(BytesIO(bytes(data))).convert("RGBA")


def composite(image):
    background = Image.new("RGBA", image.size, "#060a14")
    background.alpha_composite(image)
    return background.convert("RGB")


@pytest.mark.parametrize("seconds", [0, 4, 11])
def test_wave_frames_match_original_website_canvas(seconds):
    expected = composite(Image.open(FIXTURES / f"website-{seconds}s.png").convert("RGBA"))
    actual = composite(render(seconds))
    # Skia and Qt antialias subpixel dots differently. Compare their blurred
    # foreground energy so an empty circle or different wave pattern cannot pass.
    expected = expected.filter(ImageFilter.GaussianBlur(0.7))
    actual = actual.filter(ImageFilter.GaussianBlur(0.7))
    error = sum(ImageStat.Stat(ImageChops.difference(actual, expected)).mean)
    background = Image.new("RGB", expected.size, "#060a14")
    signal = sum(ImageStat.Stat(ImageChops.difference(expected, background)).mean)
    assert signal > 4
    assert error / signal < 0.36


@pytest.mark.parametrize("size", [116, 232])
def test_wave_circle_clips_cleanly_and_keeps_reference_background(size):
    image = render(4, size)
    pixels = image.load()
    center, radius = size / 2, size / 2 - 3
    outside = [pixels[x, y][3] for y in range(size) for x in range(size)
               if (x + 0.5 - center)**2 + (y + 0.5 - center)**2 > (radius + 1)**2]
    assert outside and not any(outside)
    assert max(image.getchannel("A").getextrema()) == 255
    assert max(image.getcolors(size * size))[1] == (6, 10, 20, 255)
