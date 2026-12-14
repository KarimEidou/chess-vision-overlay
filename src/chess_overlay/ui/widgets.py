"""Custom HiDPI QPainter vector controls for the warm parchment ChessVision HUD."""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetricsF,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QListView,
    QPushButton,
    QSizePolicy,
    QSlider,
    QWidget,
)


def _draw_vector_icon(painter: QPainter, icon_name: str, cx: float, cy: float, size: float, color: QColor) -> None:
    """Render crisp monochrome HiDPI vector icons centered at (cx, cy) within `size x size`."""
    if not icon_name:
        return
    r = size * 0.5
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    if icon_name == "bolt":
        path = QPainterPath()
        path.moveTo(cx + r * 0.12, cy - r * 0.92)
        path.lineTo(cx - r * 0.62, cy + r * 0.08)
        path.lineTo(cx - r * 0.04, cy + r * 0.08)
        path.lineTo(cx - r * 0.16, cy + r * 0.92)
        path.lineTo(cx + r * 0.62, cy - r * 0.10)
        path.lineTo(cx + r * 0.04, cy - r * 0.10)
        path.closeSubpath()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(color))
        painter.drawPath(path)

    elif icon_name == "timer":
        pen = QPen(color, 1.3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        dial_r = r * 0.72
        dial_cy = cy + r * 0.14
        painter.drawEllipse(QPointF(cx, dial_cy), dial_r, dial_r)
        # Top crown button & stem
        painter.drawLine(QPointF(cx - r * 0.24, cy - r * 0.88), QPointF(cx + r * 0.24, cy - r * 0.88))
        painter.drawLine(QPointF(cx, cy - r * 0.88), QPointF(cx, dial_cy - dial_r))
        # Clock hand
        painter.drawLine(QPointF(cx, dial_cy), QPointF(cx + dial_r * 0.48, dial_cy - dial_r * 0.42))

    elif icon_name == "star":
        path = QPainterPath()
        pts = 5
        outer_r = r * 0.92
        inner_r = r * 0.40
        for i in range(pts * 2):
            ang = -math.pi * 0.5 + i * math.pi / pts
            rad = outer_r if i % 2 == 0 else inner_r
            px = cx + math.cos(ang) * rad
            py = cy + math.sin(ang) * rad
            if i == 0:
                path.moveTo(px, py)
            else:
                path.lineTo(px, py)
        path.closeSubpath()
        painter.setPen(QPen(color, 1.15, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)

    elif icon_name == "target":
        pen = QPen(color, 1.25, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        ring_r = r * 0.68
        painter.drawEllipse(QPointF(cx, cy), ring_r, ring_r)
        tick_in = ring_r * 0.58
        tick_out = r * 0.96
        painter.drawLine(QPointF(cx, cy - tick_out), QPointF(cx, cy - tick_in))
        painter.drawLine(QPointF(cx, cy + tick_in), QPointF(cx, cy + tick_out))
        painter.drawLine(QPointF(cx - tick_out, cy), QPointF(cx - tick_in, cy))
        painter.drawLine(QPointF(cx + tick_in, cy), QPointF(cx + tick_out, cy))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(color))
        painter.drawEllipse(QPointF(cx, cy), r * 0.19, r * 0.19)

    elif icon_name == "pause":
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(color))
        bar_w = max(2.0, size * 0.21)
        bar_h = size * 0.78
        gap = size * 0.20
        y0 = cy - bar_h * 0.5
        painter.drawRoundedRect(QRectF(cx - gap * 0.5 - bar_w, y0, bar_w, bar_h), 0.9, 0.9)
        painter.drawRoundedRect(QRectF(cx + gap * 0.5, y0, bar_w, bar_h), 0.9, 0.9)

    elif icon_name == "play":
        path = QPainterPath()
        path.moveTo(cx - r * 0.48, cy - r * 0.72)
        path.lineTo(cx + r * 0.68, cy)
        path.lineTo(cx - r * 0.48, cy + r * 0.72)
        path.closeSubpath()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(color))
        painter.drawPath(path)

    elif icon_name == "minimize":
        pen = QPen(color, 1.45, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.drawLine(QPointF(cx - r * 0.82, cy), QPointF(cx + r * 0.82, cy))

    elif icon_name == "compact":
        pen = QPen(color, 1.35, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        sq = size * 0.78
        painter.drawRoundedRect(QRectF(cx - sq * 0.5, cy - sq * 0.5, sq, sq), 1.6, 1.6)

    elif icon_name == "expand":
        pen = QPen(color, 1.3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        sq = size * 0.62
        # Overlapping double square to indicate restore/expand
        painter.drawRoundedRect(QRectF(cx - sq * 0.62, cy - sq * 0.34, sq, sq), 1.3, 1.3)
        path = QPainterPath()
        x0, y0 = cx - sq * 0.28, cy - sq * 0.66
        path.moveTo(x0, y0 + sq * 0.32)
        path.lineTo(x0, y0)
        path.lineTo(x0 + sq, y0)
        path.lineTo(x0 + sq, y0 + sq)
        path.lineTo(x0 + sq * 0.66, y0 + sq)
        painter.drawPath(path)

    elif icon_name == "close":
        pen = QPen(color, 1.45, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        d = r * 0.72
        painter.drawLine(QPointF(cx - d, cy - d), QPointF(cx + d, cy + d))
        painter.drawLine(QPointF(cx + d, cy - d), QPointF(cx - d, cy + d))

    elif icon_name == "copy":
        pen = QPen(color, 1.25, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        bw = size * 0.58
        bh = size * 0.68
        # Front sheet
        painter.drawRoundedRect(QRectF(cx - bw * 0.32, cy - bh * 0.28, bw, bh), 1.5, 1.5)
        # Back sheet L-edge
        bx0 = cx - bw * 0.68
        by0 = cy - bh * 0.64
        path = QPainterPath()
        path.moveTo(bx0 + bw * 0.36, by0 + bh)
        path.lineTo(bx0, by0 + bh)
        path.lineTo(bx0, by0)
        path.lineTo(bx0 + bw, by0)
        path.lineTo(bx0 + bw, by0 + bh * 0.36)
        painter.drawPath(path)

    elif icon_name == "check":
        pen = QPen(color, 1.65, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        path = QPainterPath()
        path.moveTo(cx - r * 0.68, cy + r * 0.04)
        path.lineTo(cx - r * 0.16, cy + r * 0.56)
        path.lineTo(cx + r * 0.72, cy - r * 0.48)
        painter.drawPath(path)

    painter.restore()


class VectorIconButton(QPushButton):
    """HiDPI QPainter button that centers `[icon + gap + label]` symmetrically inside its bounds."""

    def __init__(
        self,
        text: str = "",
        icon_name: str = "",
        variant: str = "outline",
        icon_size: float = 11.0,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(text, parent)
        self._icon_name = icon_name
        self._variant = variant
        self._icon_size = float(icon_size)
        self._hovered = False
        self._danger = False
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        if variant in ("preset", "outline"):
            self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)

    def set_icon_name(self, icon_name: str) -> None:
        if self._icon_name != icon_name:
            self._icon_name = icon_name
            self.update()

    def set_danger(self, danger: bool) -> None:
        if self._danger != danger:
            self._danger = danger
            self.update()

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        w = float(self.width())
        h = float(self.height())
        pressed = self.isDown()
        checked = self.isChecked()

        bg: QColor | None = None
        border_col: QColor | None = None
        border_w = 1.0
        radius = 8.0
        fg = QColor("#1C1B17")
        font_px = 10.5
        font_weight = QFont.Weight.DemiBold

        if self._variant == "preset":
            font_px = 10.2
            if checked:
                bg = QColor("#F5F2EC")
                border_col = QColor("#1C1B17")
                border_w = 1.15
                fg = QColor("#1C1B17")
                font_weight = QFont.Weight.Bold
            else:
                bg = QColor("#E2DDD5") if pressed else (QColor("#EAE5DE") if self._hovered else QColor(0, 0, 0, 0))
                border_col = QColor("#A59E95") if self._hovered else QColor("#C3BDB5")
                border_w = 1.0
                fg = QColor("#1C1B17") if self._hovered else QColor("#4A453F")
        elif self._variant == "outline":
            font_px = 10.2
            if self._danger:
                bg = QColor("#F3D5CC") if self._hovered else QColor(238, 121, 92, 38)
                border_col = QColor("#EE795C")
                border_w = 1.25
                fg = QColor("#B94127")
                font_weight = QFont.Weight.Bold
            else:
                bg = QColor("#E2DDD5") if pressed else (QColor("#EAE5DE") if self._hovered else QColor(0, 0, 0, 0))
                border_col = QColor("#A59E95") if self._hovered else QColor("#C3BDB5")
                border_w = 1.0
                fg = QColor("#1C1B17")
                font_weight = QFont.Weight.DemiBold
        elif self._variant == "dark":
            font_px = 11.2
            font_weight = QFont.Weight.DemiBold
            if checked:
                bg = QColor("#D95F41") if pressed else (QColor("#E56A4B") if self._hovered else QColor("#EE795C"))
                fg = QColor("#FFF4EF")
            else:
                bg = QColor("#141310") if pressed else (QColor("#2E2C27") if self._hovered else QColor("#1C1B17"))
                fg = QColor("#F4F1EC")
            border_col = None
        elif self._variant in ("header", "header_close"):
            radius = 6.0
            if self._variant == "header_close" and self._hovered:
                bg = QColor("#F2D4CC")
                fg = QColor("#C23D24")
            elif pressed:
                bg = QColor("#DDD7CE")
                fg = QColor("#1C1B17")
            elif self._hovered:
                bg = QColor("#E6E1D9")
                fg = QColor("#1C1B17")
            else:
                bg = None
                fg = QColor("#57524C")
            border_col = None
        elif self._variant == "inline":
            radius = 5.0
            bg = QColor("#E6E1D9") if pressed else (QColor("#F1EDE7") if self._hovered else None)
            fg = QColor("#EE795C") if self._icon_name == "check" else (QColor("#1C1B17") if self._hovered else QColor("#6E6860"))
            border_col = None

        inset = border_w * 0.5 if border_col is not None else 0.0
        box = QRectF(inset, inset, max(1.0, w - 2.0 * inset), max(1.0, h - 2.0 * inset))
        painter.setBrush(QBrush(bg) if bg is not None else Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(border_col, border_w) if border_col is not None else Qt.PenStyle.NoPen)
        painter.drawRoundedRect(box, radius, radius)

        label = self.text()
        font = QFont("Segoe UI")
        font.setPixelSize(int(round(font_px)))
        font.setWeight(font_weight)
        painter.setFont(font)

        cy = h * 0.5
        if self._icon_name and label:
            fm = QFontMetricsF(font)
            text_w = fm.horizontalAdvance(label)
            gap = 4.5
            total_w = self._icon_size + gap + text_w
            start_x = (w - total_w) * 0.5
            _draw_vector_icon(painter, self._icon_name, start_x + self._icon_size * 0.5, cy, self._icon_size, fg)
            painter.setPen(fg)
            text_rect = QRectF(start_x + self._icon_size + gap, 0.0, text_w + 3.0, h)
            painter.drawText(text_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, label)
        elif self._icon_name:
            _draw_vector_icon(painter, self._icon_name, w * 0.5, cy, self._icon_size, fg)
        elif label:
            painter.setPen(fg)
            painter.drawText(QRectF(0.0, 0.0, w, h), Qt.AlignmentFlag.AlignCenter, label)

        painter.end()


class OverlayToggleButton(QPushButton):
    """Coral pill button with embedded iOS-style toggle switch + label centered as one unit."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("OVERLAY: ON", parent)
        self.setCheckable(True)
        self.setChecked(True)
        self._hovered = False
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        w = float(self.width())
        h = float(self.height())
        on = self.isChecked()
        pressed = self.isDown()

        if on:
            bg = QColor("#D85F42") if pressed else (QColor("#E56A4B") if self._hovered else QColor("#EE795C"))
            border_col = None
            fg = QColor("#FFF4EF")
        else:
            bg = QColor("#CFC8BE") if pressed else (QColor("#D5CFC6") if self._hovered else QColor("#DDD7CE"))
            border_col = QColor("#C3BDB5")
            fg = QColor("#57524C")

        inset = 0.5 if border_col is not None else 0.0
        box = QRectF(inset, inset, max(1.0, w - 2.0 * inset), max(1.0, h - 2.0 * inset))
        painter.setBrush(QBrush(bg))
        painter.setPen(QPen(border_col, 1.0) if border_col is not None else Qt.PenStyle.NoPen)
        painter.drawRoundedRect(box, 8.0, 8.0)

        label = self.text()
        font = QFont("Segoe UI")
        font.setPixelSize(11)
        font.setWeight(QFont.Weight.Bold)
        painter.setFont(font)
        fm = QFontMetricsF(font)
        text_w = fm.horizontalAdvance(label)

        track_w = 24.0
        track_h = 14.0
        gap = 6.0
        total_w = track_w + gap + text_w
        start_x = (w - total_w) * 0.5
        track_y = (h - track_h) * 0.5
        track_rect = QRectF(start_x, track_y, track_w, track_h)

        # Mini iOS toggle track
        if on:
            painter.setBrush(QBrush(QColor(255, 244, 239, 78)))
            painter.setPen(QPen(QColor(255, 244, 239, 170), 1.0))
        else:
            painter.setBrush(QBrush(QColor("#BDB6AD")))
            painter.setPen(QPen(QColor("#A9A298"), 1.0))
        painter.drawRoundedRect(track_rect, track_h * 0.5, track_h * 0.5)

        # White circular knob
        knob_d = 10.0
        knob_y = track_y + (track_h - knob_d) * 0.5
        knob_x = (track_rect.right() - knob_d - 2.0) if on else (track_rect.left() + 2.0)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(QColor("#FFFFFF")))
        painter.drawEllipse(QRectF(knob_x, knob_y, knob_d, knob_d))

        # Centered label
        painter.setPen(fg)
        text_rect = QRectF(start_x + track_w + gap, 0.0, text_w + 3.0, h)
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, label)
        painter.end()


class TabPillButton(QPushButton):
    """Full-pill tab selector matching the unified Setup mockup active outline style."""

    def __init__(self, text: str, parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setCheckable(True)
        self.setFixedHeight(29)
        self._hovered = False
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        w = float(self.width())
        h = float(self.height())
        active = self.isChecked()

        fg = QColor("#1C1B17") if active else QColor("#3D3934" if self._hovered else "#7B756D")
        weight = QFont.Weight.Bold if active else QFont.Weight.Medium
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#EE795C" if active else "#D6D0C8"))
        painter.drawRoundedRect(QRectF(0, h-2, w, 2), 1, 1)

        font = QFont("Segoe UI")
        font.setPixelSize(11)
        font.setWeight(weight)
        painter.setFont(font)
        painter.setPen(fg)
        painter.drawText(QRectF(0.0, 0.0, w, h), Qt.AlignmentFlag.AlignCenter, self.text())
        painter.end()


class CoralCheckBox(QCheckBox):
    """Crisp 15x15 rounded coral checkbox with dark checkmark and compact single-line label."""

    _BOX_SIZE = 15.0
    _GAP = 5.5

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self._hovered = False
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        f = QFont("Segoe UI")
        f.setPixelSize(10)
        f.setWeight(QFont.Weight.Medium)
        self.setFont(f)
        self.setFixedHeight(20)

    def sizeHint(self) -> QSize:
        fm = QFontMetricsF(self.font())
        tw = int(math.ceil(fm.horizontalAdvance(self.text())))
        return QSize(int(self._BOX_SIZE + self._GAP) + tw + 2, 20)

    def minimumSizeHint(self) -> QSize:
        return QSize(40, 20)

    def hitButton(self, pos) -> bool:
        return self.rect().contains(pos)

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        h = float(self.height())
        bs = self._BOX_SIZE
        by = (h - bs) * 0.5
        box = QRectF(0.75, by, bs, bs)

        if self.isChecked():
            fill = QColor("#E56A4B") if self._hovered else QColor("#EE795C")
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(fill))
            painter.drawRoundedRect(box, 4.0, 4.0)

            # Crisp dark #1C1B17 checkmark
            pen = QPen(QColor("#1C1B17"), 1.65, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            path = QPainterPath()
            path.moveTo(box.left() + 3.6, box.top() + 7.8)
            path.lineTo(box.left() + 6.4, box.top() + 10.6)
            path.lineTo(box.left() + 11.4, box.top() + 4.8)
            painter.drawPath(path)
        else:
            fill = QColor(28, 27, 23, 12) if self._hovered else QColor(0, 0, 0, 0)
            border = QColor("#8F887F") if self._hovered else QColor("#BDB6AD")
            painter.setBrush(QBrush(fill))
            painter.setPen(QPen(border, 1.15))
            painter.drawRoundedRect(box, 4.0, 4.0)

        painter.setFont(self.font())
        painter.setPen(QColor("#1C1B17") if self.isEnabled() else QColor("#8A847C"))
        tx = bs + self._GAP + 1.0
        text_rect = QRectF(tx, 0.0, max(1.0, float(self.width()) - tx), h)
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self.text())
        painter.end()


class CoralSlider(QSlider):
    """Horizontal slider with rounded coral active track and vertical rounded capsule thumb."""

    _THUMB_W = 9.0
    _THUMB_H = 16.0
    _TRACK_H = 3.6

    def __init__(self, orientation: Qt.Orientation = Qt.Orientation.Horizontal, parent: QWidget | None = None) -> None:
        super().__init__(orientation, parent)
        self._hovered = False
        self.setFixedHeight(20)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    def _value_from_x(self, x: float) -> int:
        lo = self._THUMB_W * 0.5
        hi = max(lo + 1.0, float(self.width()) - self._THUMB_W * 0.5)
        frac = max(0.0, min(1.0, (x - lo) / (hi - lo)))
        return int(round(self.minimum() + frac * (self.maximum() - self.minimum())))

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.setSliderDown(True)
            self.setSliderPosition(self._value_from_x(event.position().x()))
            self.update()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self.isSliderDown() and (event.buttons() & Qt.MouseButton.LeftButton):
            self.setSliderPosition(self._value_from_x(event.position().x()))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.isSliderDown():
            self.setSliderPosition(self._value_from_x(event.position().x()))
            self.setSliderDown(False)
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        w = float(self.width())
        h = float(self.height())
        cy = h * 0.5
        lo = self._THUMB_W * 0.5
        hi = max(lo + 1.0, w - self._THUMB_W * 0.5)

        span = max(1, self.maximum() - self.minimum())
        frac = max(0.0, min(1.0, (self.sliderPosition() - self.minimum()) / float(span)))
        thumb_cx = lo + frac * (hi - lo)

        th = self._TRACK_H
        tr = th * 0.5
        track_y = cy - th * 0.5

        # Unfilled right groove
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(QColor("#D2CCC4")))
        painter.drawRoundedRect(QRectF(lo, track_y, hi - lo, th), tr, tr)

        # Active coral left track
        active_w = max(0.0, thumb_cx - lo)
        if active_w > 0.5:
            painter.setBrush(QBrush(QColor("#E88B72")))
            painter.drawRoundedRect(QRectF(lo, track_y, active_w, th), tr, tr)

        # Vertical rounded capsule coral thumb (9x16px, radius 4.5px)
        thumb_rect = QRectF(
            thumb_cx - self._THUMB_W * 0.5,
            cy - self._THUMB_H * 0.5,
            self._THUMB_W,
            self._THUMB_H,
        )
        thumb_col = QColor("#E56A4B") if (self._hovered or self.isSliderDown()) else QColor("#EE795C")
        painter.setBrush(QBrush(thumb_col))
        painter.setPen(QPen(QColor("#D66347"), 0.75))
        painter.drawRoundedRect(thumb_rect, 4.5, 4.5)
        painter.end()


class WarmComboBox(QComboBox):
    """White rounded combo box with custom crisp downward chevron and warm-styled popup list."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._hovered = False
        self.setFixedHeight(26)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        view = QListView(self)
        view.setStyleSheet(
            "QListView {"
            "  background-color: #FFFFFF;"
            "  color: #1C1B17;"
            "  border: 1px solid #C4BDBA;"
            "  border-radius: 7px;"
            "  padding: 3px;"
            "  outline: none;"
            "  font-family: 'Segoe UI', system-ui, sans-serif;"
            "  font-size: 10.5px;"
            "}"
            "QListView::item {"
            "  padding: 5px 8px;"
            "  border-radius: 5px;"
            "  color: #1C1B17;"
            "}"
            "QListView::item:hover {"
            "  background-color: #F1EDE7;"
            "}"
            "QListView::item:selected {"
            "  background-color: #FCE9E3;"
            "  color: #1C1B17;"
            "  font-weight: 600;"
            "}"
        )
        self.setView(view)

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        w = float(self.width())
        h = float(self.height())
        border_col = QColor("#9C958D") if self._hovered else QColor("#C4BDBA")

        box = QRectF(0.5, 0.5, max(1.0, w - 1.0), max(1.0, h - 1.0))
        painter.setBrush(QBrush(QColor("#FFFFFF")))
        painter.setPen(QPen(border_col, 1.0))
        painter.drawRoundedRect(box, 7.0, 7.0)

        # Text with clean elision so long monitor/engine names never collide with chevron
        font = QFont("Segoe UI")
        font.setPixelSize(11)
        font.setWeight(QFont.Weight.Medium)
        painter.setFont(font)
        painter.setPen(QColor("#1C1B17") if self.isEnabled() else QColor("#8A847C"))

        text_rect = QRectF(8.0, 0.0, max(10.0, w - 28.0), h)
        fm = QFontMetricsF(font)
        elided = fm.elidedText(self.currentText(), Qt.TextElideMode.ElideRight, text_rect.width())
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, elided)

        # Crisp thin downward chevron on the right
        cx = w - 12.0
        cy = h * 0.5 + 0.5
        pen = QPen(QColor("#57524C"), 1.35, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        chev = QPainterPath()
        chev.moveTo(cx - 3.6, cy - 1.8)
        chev.lineTo(cx, cy + 2.0)
        chev.lineTo(cx + 3.6, cy - 1.8)
        painter.drawPath(chev)
        painter.end()
