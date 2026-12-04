"""Static paper finish and nine-slice shadow for the existing theme painter."""
from PySide6.QtCore import QLineF, QRectF
from PySide6.QtGui import QColor, QPen


def paint_paper(painter, bounds, atmosphere, texture):
    """Called only when the theme's background-size cache is rebuilt."""
    painter.save()
    painter.setRenderHint(painter.RenderHint.SmoothPixmapTransform)
    painter.drawImage(bounds, atmosphere, QRectF(atmosphere.rect()))
    if texture is not None:
        for x in range(0, int(bounds.width()), 24):
            alpha = round(2 + 4 * abs(x - bounds.width() / 2) / max(1, bounds.width() / 2))
            painter.setPen(QPen(QColor(48, 51, 47, alpha), 1))
            painter.drawLine(QLineF(x + .5, 0, x + .5, bounds.height()))
        for y in range(0, int(bounds.height()), 24):
            alpha = round(2 + 4 * abs(y - bounds.height() / 2) / max(1, bounds.height() / 2))
            painter.setPen(QPen(QColor(48, 51, 47, alpha), 1))
            painter.drawLine(QLineF(0, y + .5, bounds.width(), y + .5))
        painter.drawTiledPixmap(bounds, texture)
    painter.restore()


def paint_shadow(painter, rect, image):
    """Stretch only the straight portions of the bundled, already-soft shadow."""
    target = rect.adjusted(-48, -48, 48, 48)
    inset = min(75, image.width() / 2 - 1, image.height() / 2 - 1)
    sx = (0, inset, image.width() - inset, image.width())
    sy = (0, inset, image.height() - inset, image.height())
    dx = (target.left(), target.left() + inset, target.right() - inset, target.right())
    dy = (target.top(), target.top() + inset, target.bottom() - inset, target.bottom())
    for row in range(3):
        for column in range(3):
            painter.drawPixmap(QRectF(dx[column], dy[row], dx[column + 1] - dx[column], dy[row + 1] - dy[row]),
                               image, QRectF(sx[column], sy[row], sx[column + 1] - sx[column], sy[row + 1] - sy[row]))
