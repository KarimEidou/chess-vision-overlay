"""Interactive crisp SVG mini-chessboard preview showing detected pieces, arrows, and confidence."""

from __future__ import annotations

import math
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPainterPathStroker, QPen
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QSizePolicy, QWidget

from ..config import get_default_pieces_dir
from ..models import AnalysisResult, EngineLine, RecognizedState, uci_to_grid_coords
from .theme import ARROW_RANK_COLORS, THREAT_ARROW_COLOR

PIECE_TO_SVG_NAME = {
    "P": "wP", "N": "wN", "B": "wB", "R": "wR", "Q": "wQ", "K": "wK",
    "p": "bP", "n": "bN", "b": "bB", "r": "bR", "q": "bQ", "k": "bK",
}

UNICODE_FALLBACK = {
    "P": "♙", "N": "♘", "B": "♗", "R": "♖", "Q": "♕", "K": "♔",
    "p": "♟", "n": "♞", "b": "♝", "r": "♜", "q": "♛", "k": "♚",
}


class MiniBoardWidget(QWidget):
    """Renders the live-recognized 8x8 chess board with crisp SVG pieces and engine arrows."""

    def __init__(self, pieces_dir: Path | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(220, 220)

        self._renderers: dict[str, QSvgRenderer] = {}
        pdir = pieces_dir or get_default_pieces_dir()
        for ch, fname in PIECE_TO_SVG_NAME.items():
            svg_path = pdir / f"{fname}.svg"
            if svg_path.exists():
                r = QSvgRenderer(str(svg_path), self)
                if r.isValid():
                    self._renderers[ch] = r

        self._state: RecognizedState | None = None
        self._analysis: AnalysisResult | None = None
        self._selected_rank: int = 1
        self._show_confidence: bool = False
        self._num_arrows: int = 2
        self._show_threat: bool = True
        self._knight_l_arrows: bool = True
        self._show_coordinates: bool = True

    def set_state(self, state: RecognizedState | None) -> None:
        self._state = state
        self.update()

    def set_analysis(self, analysis: AnalysisResult | None) -> None:
        self._analysis = analysis
        self.update()

    def set_selected_rank(self, rank: int) -> None:
        self._selected_rank = max(1, min(3, rank))
        self.update()

    def set_display_options(
        self,
        show_confidence: bool | None = None,
        num_arrows: int | None = None,
        show_threat: bool | None = None,
        knight_l_arrows: bool | None = None,
        show_coordinates: bool | None = None,
    ) -> None:
        if show_confidence is not None:
            self._show_confidence = show_confidence
        if num_arrows is not None:
            self._num_arrows = max(1, min(3, num_arrows))
        if show_threat is not None:
            self._show_threat = show_threat
        if knight_l_arrows is not None:
            self._knight_l_arrows = knight_l_arrows
        if show_coordinates is not None:
            self._show_coordinates = show_coordinates
        self.update()

    def _board_rect(self) -> QRectF:
        side = float(min(self.width(), self.height())) - 4.0
        side = max(64.0, side)
        x0 = (self.width() - side) * 0.5
        y0 = (self.height() - side) * 0.5
        return QRectF(x0, y0, side, side)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        brect = self._board_rect()
        sq = brect.width() / 8.0

        clip = QPainterPath()
        clip.addRoundedRect(brect, 8.0, 8.0)
        painter.setClipPath(clip)

        light_sq = QColor(225, 232, 232)
        dark_sq = QColor(112, 144, 122)

        orientation_source = self._state or self._analysis
        white_at_bottom = orientation_source.white_at_bottom if orientation_source else True
        hl_set = set(self._state.highlighted_squares[:2]) if self._state else set()
        check_sq = self._state.in_check_square if self._state else None

        # Adjacent antialiased fills leave translucent seams at fractional square edges.
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        for r in range(8):
            for c in range(8):
                cell = QRectF(brect.left() + c * sq, brect.top() + r * sq, sq, sq)
                painter.fillRect(cell, light_sq if (r + c) % 2 == 0 else dark_sq)

                if (r, c) in hl_set:
                    painter.fillRect(cell, QColor(245, 220, 70, 95))

                if check_sq == (r, c):
                    painter.fillRect(cell, QColor(244, 63, 94, 125))

        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if self._show_coordinates:
            coord_font = QFont("Segoe UI", max(6, int(sq * 0.22)))
            coord_font.setBold(True)
            painter.setFont(coord_font)
            files = "abcdefgh" if white_at_bottom else "hgfedcba"
            ranks = "87654321" if white_at_bottom else "12345678"
            for i in range(8):
                is_light = (i + 0) % 2 == 0
                painter.setPen(dark_sq.darker(115) if is_light else light_sq)
                painter.drawText(
                    QRectF(brect.left() + 2, brect.top() + i * sq + 1, sq * 0.4, sq * 0.4),
                    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop,
                    ranks[i],
                )
                is_light_b = (7 + i) % 2 == 0
                painter.setPen(dark_sq.darker(115) if is_light_b else light_sq)
                painter.drawText(
                    QRectF(brect.left() + i * sq, brect.top() + 7 * sq, sq - 2, sq - 1),
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom,
                    files[i],
                )

        if self._state is not None:
            pad = sq * 0.06
            for r in range(8):
                for c in range(8):
                    ch = self._state.grid[r][c]
                    cell = QRectF(brect.left() + c * sq, brect.top() + r * sq, sq, sq)
                    if ch != ".":
                        piece_rect = cell.adjusted(pad, pad, -pad, -pad)
                        rend = self._renderers.get(ch)
                        if rend is not None:
                            rend.render(painter, piece_rect)
                        else:
                            pf = QFont("Segoe UI Symbol", max(10, int(sq * 0.65)))
                            painter.setFont(pf)
                            painter.setPen(QColor(255, 255, 255) if ch.isupper() else QColor(15, 20, 30))
                            painter.drawText(piece_rect, Qt.AlignmentFlag.AlignCenter, UNICODE_FALLBACK.get(ch, ch))

                    if self._show_confidence:
                        conf = self._state.confidences[r][c]
                        if conf < 0.85:
                            col = QColor(244, 63, 94, 210) if conf < 0.65 else QColor(245, 158, 11, 200)
                            painter.setPen(QPen(col, 2.0))
                            painter.setBrush(Qt.BrushStyle.NoBrush)
                            painter.drawRect(cell.adjusted(1.5, 1.5, -1.5, -1.5))
                            cf = QFont("Segoe UI", max(6, int(sq * 0.21)))
                            cf.setBold(True)
                            painter.setFont(cf)
                            painter.drawText(cell, Qt.AlignmentFlag.AlignCenter, f"{int(conf * 100)}%")

        if self._analysis is not None and self._analysis.lines:
            primary = next(
                (ln for ln in self._analysis.lines if ln.rank == self._selected_rank),
                self._analysis.lines[0],
            )
            lines_to_draw: list[EngineLine] = [primary]
            for ln in self._analysis.lines:
                if ln.rank != primary.rank and len(lines_to_draw) < self._num_arrows:
                    lines_to_draw.append(ln)

            # Match OverlayWindow: opponent reply threat arrow uses primary.ponder_uci
            if self._show_threat and primary.ponder_uci:
                try:
                    (fr, fc), (tr, tc) = uci_to_grid_coords(primary.ponder_uci, white_at_bottom)
                    self._draw_move_arrow(
                        painter,
                        brect,
                        (fr, fc),
                        (tr, tc),
                        QColor(*THREAT_ARROW_COLOR, 165),
                        width=sq * 0.10,
                        dashed=False,
                    )
                except ValueError:
                    pass

            lines_to_draw.sort(key=lambda ln: (ln.rank == primary.rank, -ln.rank))
            for line in lines_to_draw:
                if not line.best_uci:
                    continue
                try:
                    (fr, fc), (tr, tc) = uci_to_grid_coords(line.best_uci, white_at_bottom)
                except ValueError:
                    continue
                rgb = ARROW_RANK_COLORS[min(line.rank - 1, len(ARROW_RANK_COLORS) - 1)]
                is_primary = line.rank == primary.rank
                alpha = 225 if is_primary else 145
                self._draw_move_arrow(
                    painter,
                    brect,
                    (fr, fc),
                    (tr, tc),
                    QColor(rgb[0], rgb[1], rgb[2], alpha),
                    width=sq * (0.17 if is_primary else 0.12),
                )
        elif self._state is None:
            painter.fillRect(brect, QColor(11, 14, 20, 150))
            ef = QFont("Segoe UI", 10)
            ef.setBold(True)
            painter.setFont(ef)
            painter.setPen(QColor(148, 163, 184))
            painter.drawText(
                brect.adjusted(16, 0, -16, 0),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                "Waiting for chessboard on screen...\nOpen any chess board or click Select Region",
            )

        painter.setClipping(False)
        painter.setPen(QPen(QColor(42, 53, 77), 1.5))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(brect, 8.0, 8.0)
        painter.end()

    def _draw_move_arrow(
        self,
        painter: QPainter,
        brect: QRectF,
        from_rc: tuple[int, int],
        to_rc: tuple[int, int],
        color: QColor,
        width: float,
        dashed: bool = False,
    ) -> None:
        sq = brect.width() / 8.0
        fr, fc = from_rc
        tr, tc = to_rc
        start = QPointF(brect.left() + (fc + 0.5) * sq, brect.top() + (fr + 0.5) * sq)
        end = QPointF(brect.left() + (tc + 0.5) * sq, brect.top() + (tr + 0.5) * sq)

        dr, dc = tr - fr, tc - fc
        is_knight = (abs(dr) == 2 and abs(dc) == 1) or (abs(dr) == 1 and abs(dc) == 2)
        if is_knight and self._knight_l_arrows:
            elbow = QPointF(start.x(), end.y()) if abs(dr) == 2 else QPointF(end.x(), start.y())
            dx1, dy1 = elbow.x() - start.x(), elbow.y() - start.y()
            d1 = math.hypot(dx1, dy1)
            dx2, dy2 = end.x() - elbow.x(), end.y() - elbow.y()
            d2 = math.hypot(dx2, dy2)
            if d1 < 2.0 or d2 < 4.0:
                return
            ux1, uy1 = dx1 / d1, dy1 / d1
            ux2, uy2 = dx2 / d2, dy2 / d2
            px2, py2 = -uy2, ux2
            hw = width * 0.5
            head_len = max(width * 2.0, min(d2 * 0.55, width * 2.6))
            head_w = width * 1.42
            neck_depth = head_len * 0.84
            bend_r = min(width * 0.95, d1 * 0.38, max(0.0, d2 - neck_depth) * 0.50)

            center = QPainterPath()
            center.moveTo(start)
            if bend_r >= 2.0:
                center.lineTo(QPointF(elbow.x() - ux1 * bend_r, elbow.y() - uy1 * bend_r))
                center.quadTo(elbow, QPointF(elbow.x() + ux2 * bend_r, elbow.y() + uy2 * bend_r))
            else:
                center.lineTo(elbow)
            center.lineTo(QPointF(end.x() - ux2 * (head_len * 0.72), end.y() - uy2 * (head_len * 0.72)))

            stroker = QPainterPathStroker()
            stroker.setWidth(width)
            stroker.setCapStyle(Qt.PenCapStyle.FlatCap)
            stroker.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            shaft = stroker.createStroke(center)

            tail_cap = QPainterPath()
            tail_cap.addEllipse(start, hw, hw)

            head = QPainterPath()
            head.moveTo(end)
            head.lineTo(QPointF(end.x() - ux2 * head_len + px2 * head_w, end.y() - uy2 * head_len + py2 * head_w))
            head.lineTo(QPointF(end.x() - ux2 * neck_depth, end.y() - uy2 * neck_depth))
            head.lineTo(QPointF(end.x() - ux2 * head_len - px2 * head_w, end.y() - uy2 * head_len - py2 * head_w))
            head.closeSubpath()

            unified = shaft.united(tail_cap).united(head).simplified()
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(color))
            painter.drawPath(unified)
            return

        dx = end.x() - start.x()
        dy = end.y() - start.y()
        dist = math.hypot(dx, dy)
        if dist < 4.0:
            return
        ux, uy = dx / dist, dy / dist
        px, py = -uy, ux
        hw = width * 0.5
        head_len = max(width * 2.2, min(dist * 0.42, width * 2.8))
        head_w = width * 1.45
        neck_depth = min(head_len * 0.84, max(0.0, dist - hw * 0.5))
        kappa = 0.5522847498

        left_w = QPointF(end.x() - ux * head_len + px * head_w, end.y() - uy * head_len + py * head_w)
        right_w = QPointF(end.x() - ux * head_len - px * head_w, end.y() - uy * head_len - py * head_w)
        neck_l = QPointF(end.x() - ux * neck_depth + px * hw, end.y() - uy * neck_depth + py * hw)
        neck_r = QPointF(end.x() - ux * neck_depth - px * hw, end.y() - uy * neck_depth - py * hw)
        tail_l = QPointF(start.x() + px * hw, start.y() + py * hw)
        tail_r = QPointF(start.x() - px * hw, start.y() - py * hw)
        tail_tip = QPointF(start.x() - ux * hw, start.y() - uy * hw)

        unified = QPainterPath()
        unified.moveTo(end)
        unified.lineTo(left_w)
        unified.lineTo(neck_l)
        unified.lineTo(tail_l)
        unified.cubicTo(
            QPointF(tail_l.x() - ux * hw * kappa, tail_l.y() - uy * hw * kappa),
            QPointF(tail_tip.x() + px * hw * kappa, tail_tip.y() + py * hw * kappa),
            tail_tip,
        )
        unified.cubicTo(
            QPointF(tail_tip.x() - px * hw * kappa, tail_tip.y() - py * hw * kappa),
            QPointF(tail_r.x() - ux * hw * kappa, tail_r.y() - uy * hw * kappa),
            tail_r,
        )
        unified.lineTo(neck_r)
        unified.lineTo(right_w)
        unified.closeSubpath()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(color))
        painter.drawPath(unified)
