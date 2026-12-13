"""Crisp Lucide-style vector icons drawn via QPainter for ESTra light UI."""

from __future__ import annotations

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap


def draw_icon_pixmap(
    name: str,
    color: str = "#2563EB",
    size: int = 20,
    stroke_width: float = 1.8,
) -> QPixmap:
    """Render a minimal vector icon onto a transparent QPixmap."""
    scale = 2  # HiDPI crispness
    px_size = size * scale
    pixmap = QPixmap(px_size, px_size)
    pixmap.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    pen = QPen(QColor(color), stroke_width * scale)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)

    s = float(px_size)
    u = s / 24.0  # 24x24 Lucide coordinate grid

    if name == "overview":
        for x, y, w, h in [(3, 3, 7, 7), (14, 3, 7, 7), (3, 14, 7, 7), (14, 14, 7, 7)]:
            painter.drawRoundedRect(QRectF(x * u, y * u, w * u, h * u), 1.8 * u, 1.8 * u)
    elif name == "explorer":
        painter.drawRoundedRect(QRectF(3 * u, 4 * u, 18 * u, 16 * u), 2 * u, 2 * u)
        painter.drawLine(QPointF(3 * u, 9.5 * u), QPointF(21 * u, 9.5 * u))
        painter.drawLine(QPointF(9.5 * u, 9.5 * u), QPointF(9.5 * u, 20 * u))
    elif name in ("clinical", "pulse"):
        path = QPainterPath()
        path.moveTo(2.5 * u, 12 * u)
        path.lineTo(6.5 * u, 12 * u)
        path.lineTo(9.5 * u, 4.5 * u)
        path.lineTo(14.5 * u, 19.5 * u)
        path.lineTo(17.5 * u, 12 * u)
        path.lineTo(21.5 * u, 12 * u)
        painter.drawPath(path)
    elif name == "preprocessing":
        for y, cx in [(6, 9), (12, 16), (18, 11)]:
            painter.drawLine(QPointF(3 * u, y * u), QPointF(21 * u, y * u))
            painter.setBrush(QColor("#FFFFFF"))
            painter.drawEllipse(QPointF(cx * u, y * u), 2.2 * u, 2.2 * u)
            painter.setBrush(Qt.BrushStyle.NoBrush)
    elif name == "training":
        painter.drawRoundedRect(QRectF(5 * u, 5 * u, 14 * u, 14 * u), 2.2 * u, 2.2 * u)
        painter.drawRoundedRect(QRectF(9 * u, 9 * u, 6 * u, 6 * u), 1 * u, 1 * u)
        for pos in (9, 15):
            painter.drawLine(QPointF(pos * u, 2.5 * u), QPointF(pos * u, 5 * u))
            painter.drawLine(QPointF(pos * u, 19 * u), QPointF(pos * u, 21.5 * u))
            painter.drawLine(QPointF(2.5 * u, pos * u), QPointF(5 * u, pos * u))
            painter.drawLine(QPointF(19 * u, pos * u), QPointF(21.5 * u, pos * u))
    elif name == "evaluation":
        painter.drawLine(QPointF(4 * u, 20 * u), QPointF(20 * u, 20 * u))
        painter.drawLine(QPointF(7 * u, 20 * u), QPointF(7 * u, 13 * u))
        painter.drawLine(QPointF(12 * u, 20 * u), QPointF(12 * u, 6 * u))
        painter.drawLine(QPointF(17 * u, 20 * u), QPointF(17 * u, 10 * u))
    elif name == "prediction":
        painter.drawEllipse(QPointF(12 * u, 8 * u), 3.8 * u, 3.8 * u)
        path = QPainterPath()
        path.moveTo(4.5 * u, 20 * u)
        path.quadTo(12 * u, 13.5 * u, 19.5 * u, 20 * u)
        painter.drawPath(path)
    elif name == "users":
        painter.drawEllipse(QPointF(9.5 * u, 8 * u), 3.3 * u, 3.3 * u)
        path = QPainterPath()
        path.moveTo(3.5 * u, 19.5 * u)
        path.quadTo(9.5 * u, 14 * u, 15.5 * u, 19.5 * u)
        painter.drawPath(path)
        painter.drawEllipse(QPointF(16.8 * u, 9 * u), 2.3 * u, 2.3 * u)
    elif name == "database":
        painter.drawEllipse(QRectF(4.5 * u, 3.5 * u, 15 * u, 5 * u))
        path = QPainterPath()
        path.moveTo(4.5 * u, 6 * u)
        path.lineTo(4.5 * u, 18 * u)
        path.arcTo(QRectF(4.5 * u, 15.5 * u, 15 * u, 5 * u), 180, 180)
        path.lineTo(19.5 * u, 6 * u)
        painter.drawPath(path)
    elif name == "alert":
        path = QPainterPath()
        path.moveTo(12 * u, 3.5 * u)
        path.lineTo(21 * u, 19.5 * u)
        path.lineTo(3 * u, 19.5 * u)
        path.closeSubpath()
        painter.drawPath(path)
        painter.drawLine(QPointF(12 * u, 9.5 * u), QPointF(12 * u, 14 * u))
        painter.drawPoint(QPointF(12 * u, 16.8 * u))
    elif name == "check":
        painter.drawEllipse(QRectF(3 * u, 3 * u, 18 * u, 18 * u))
        path = QPainterPath()
        path.moveTo(8 * u, 12.5 * u)
        path.lineTo(10.8 * u, 15.3 * u)
        path.lineTo(16.5 * u, 9.2 * u)
        painter.drawPath(path)
    elif name == "settings":
        painter.drawEllipse(QPointF(12 * u, 12 * u), 3.2 * u, 3.2 * u)
        painter.drawEllipse(QPointF(12 * u, 12 * u), 7.8 * u, 7.8 * u)
    else:
        painter.drawEllipse(QRectF(4 * u, 4 * u, 16 * u, 16 * u))

    painter.end()
    pixmap.setDevicePixelRatio(scale)
    return pixmap


def get_icon(name: str, color: str = "#2563EB", size: int = 18) -> QIcon:
    """Return a crisp QIcon for buttons or sidebar navigation."""
    return QIcon(draw_icon_pixmap(name, color=color, size=size))
