"""Smoothly animated vertical chess evaluation bar widget."""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

from .motion import EvaluationMotion
from ..models import EngineLine


class EvalBarWidget(QWidget):
    """Animated vertical evaluation bar (White vs Black advantage)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumWidth(26)
        self.setMaximumWidth(32)
        self._white_at_bottom: bool = True
        self._target_white_ratio: float = 0.5
        self._display_white_ratio: float = 0.5
        self._score_text: str = "0.0"
        self._white_winning: bool = True

        self._motion = EvaluationMotion()
        self._anim_timer = QTimer(self)
        self._anim_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._anim_timer.setInterval(16)
        self._anim_timer.timeout.connect(self._step_animation)

    def set_orientation(self, white_at_bottom: bool) -> None:
        if self._white_at_bottom != white_at_bottom:
            self._white_at_bottom = white_at_bottom
            self.update()

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        self._finish_animation()

    def _finish_animation(self) -> None:
        self._anim_timer.stop()
        self._display_white_ratio = self._target_white_ratio
        self._motion.reset(self._target_white_ratio)

    def set_evaluation(self, line: EngineLine | None) -> None:
        if line is None:
            self._target_white_ratio = 0.5
            self._score_text = "—"
            self._white_winning = True
        else:
            self._target_white_ratio = max(0.03, min(0.97, line.win_probability_white()))
            self._score_text = line.format_score().replace("+", "")
            if line.mate_in is not None:
                self._white_winning = line.mate_in > 0
            else:
                self._white_winning = (line.score_cp or 0) >= 0
        if not self.isVisible() or self._display_white_ratio == self._target_white_ratio:
            self._finish_animation()
        else:
            self._motion.aim(self._display_white_ratio, self._target_white_ratio)
            if not self._anim_timer.isActive():
                self._anim_timer.start()
        if self.isVisible():
            self.update()

    def _step_animation(self) -> None:
        self._display_white_ratio = self._motion.sample()
        if self._display_white_ratio == self._target_white_ratio:
            self._anim_timer.stop()
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        w = float(self.width())
        h = float(self.height())
        if w < 4 or h < 20:
            painter.end()
            return

        rect = QRectF(1.0, 1.0, w - 2.0, h - 2.0)
        clip = QPainterPath()
        clip.addRoundedRect(rect, 7.0, 7.0)
        painter.setClipPath(clip)

        black_col = QColor(30, 36, 48)
        white_col = QColor(238, 242, 247)

        # Fill dark base
        painter.fillRect(rect, black_col)

        # Compute white region height
        white_h = rect.height() * self._display_white_ratio
        if self._white_at_bottom:
            white_rect = QRectF(rect.left(), rect.bottom() - white_h, rect.width(), white_h)
        else:
            white_rect = QRectF(rect.left(), rect.top(), rect.width(), white_h)
        painter.fillRect(white_rect, white_col)

        # Subtle center equality tick
        mid_y = rect.center().y()
        painter.setPen(QPen(QColor(16, 185, 129, 150), 1.5))
        painter.drawLine(rect.left() + 2, mid_y, rect.right() - 2, mid_y)

        # Crisp score label placed in the winning side's end of the bar
        font = QFont("Segoe UI", 7)
        font.setBold(True)
        painter.setFont(font)

        if self._white_winning:
            painter.setPen(QColor(18, 24, 34))
            text_rect = (
                QRectF(rect.left(), rect.bottom() - 22, rect.width(), 20)
                if self._white_at_bottom
                else QRectF(rect.left(), rect.top() + 2, rect.width(), 20)
            )
        else:
            painter.setPen(QColor(232, 238, 246))
            text_rect = (
                QRectF(rect.left(), rect.top() + 2, rect.width(), 20)
                if self._white_at_bottom
                else QRectF(rect.left(), rect.bottom() - 22, rect.width(), 20)
            )

        painter.drawText(text_rect, Qt.AlignmentFlag.AlignCenter, self._score_text)

        # Outer border
        painter.setClipping(False)
        painter.setPen(QPen(QColor(42, 53, 77), 1.2))
        painter.drawRoundedRect(rect, 7.0, 7.0)
        painter.end()
