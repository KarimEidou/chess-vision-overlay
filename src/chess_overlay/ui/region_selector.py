"""Interactive per-monitor mixed-DPI-safe manual board-region selector with live 8x8 grid preview."""

from __future__ import annotations

from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QFont, QGuiApplication, QPainter, QPen, QScreen
from PySide6.QtWidgets import QWidget

from ..capture.screen_capture import ScreenCoordinateMapper


class _ScreenSelectorPane(QWidget):
    """Single-screen snipping pane anchored to one QScreen at its exact native DPI."""

    pane_selected = Signal(list)  # [phys_left, phys_top, phys_width, phys_height]
    pane_cancelled = Signal()

    def __init__(self, screen: QScreen | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._target_screen = screen
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setMouseTracking(True)

        self._origin: QPoint | None = None
        self._current: QPoint | None = None
        self._dragging: bool = False

    def show_on_screen(self, screen: QScreen) -> None:
        self._target_screen = screen
        self._reset_drag()
        self.setGeometry(screen.geometry())
        self.show()
        self.raise_()

    def _reset_drag(self) -> None:
        self._origin = self._current = None
        self._dragging = False

    def hideEvent(self, event) -> None:
        self._reset_drag()
        super().hideEvent(event)

    def closeEvent(self, event) -> None:
        # The window manager can close any pane while the HUD is paused.
        if self.isVisible():
            self.pane_cancelled.emit()
        super().closeEvent(event)

    def _selection_rect(self, start: QPoint, end: QPoint) -> QRect:
        # QRect.normalized() drops both inclusive endpoints when an axis is reversed.
        left, right = sorted((start.x(), end.x()))
        top, bottom = sorted((start.y(), end.y()))
        return QRect(QPoint(left, top), QPoint(right, bottom)).intersected(self.rect())

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.pane_cancelled.emit()
            return
        super().keyPressEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.RightButton:
            self.pane_cancelled.emit()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._origin = event.position().toPoint()
            self._current = self._origin
            self._dragging = True
            self.update()

    def mouseMoveEvent(self, event) -> None:
        if self._dragging:
            self._current = event.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._dragging and self._origin is not None:
            self._dragging = False
            rect = self._selection_rect(self._origin, event.position().toPoint())
            if rect.isEmpty():
                self.pane_cancelled.emit()
                return
            global_tl = self.mapToGlobal(rect.topLeft())
            mapper = ScreenCoordinateMapper.from_qt_screens(QGuiApplication.screens())
            px, py, pw, ph = mapper.logical_to_physical_rect(
                float(global_tl.x()),
                float(global_tl.y()),
                float(rect.width()),
                float(rect.height()),
            )
            if pw < 112 or ph < 112:
                self.pane_cancelled.emit()
                return
            self.pane_selected.emit([px, py, pw, ph])

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        painter.fillRect(self.rect(), QColor(8, 12, 20, 125))

        banner_w = min(460, max(240, self.width() - 32))
        banner = QRect((self.width() - banner_w) // 2, 28, banner_w, 42)
        painter.setPen(QPen(QColor(16, 185, 129, 210), 1.4))
        painter.setBrush(QColor(15, 20, 32, 235))
        painter.drawRoundedRect(banner, 10, 10)
        font = QFont("Segoe UI", 10)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QColor(241, 245, 249))
        painter.drawText(
            banner,
            Qt.AlignmentFlag.AlignCenter,
            "Drag a box around the chessboard (auto-snaps to 8×8) • ESC to cancel",
        )

        if self._dragging and self._origin is not None and self._current is not None:
            sel = self._selection_rect(self._origin, self._current)
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
            painter.fillRect(sel, Qt.GlobalColor.transparent)
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)

            dpr = float(self.devicePixelRatioF()) if self.devicePixelRatioF() > 0 else 1.0
            phys_w = int(round(sel.width() * dpr))
            phys_h = int(round(sel.height() * dpr))

            if phys_w >= 40 and phys_h >= 40:
                grid_pen = QPen(QColor(16, 185, 129, 130), 1.0, Qt.PenStyle.DashLine)
                painter.setPen(grid_pen)
                for k in range(1, 8):
                    gx = sel.left() + int(round(sel.width() * k / 8.0))
                    gy = sel.top() + int(round(sel.height() * k / 8.0))
                    painter.drawLine(gx, sel.top(), gx, sel.bottom())
                    painter.drawLine(sel.left(), gy, sel.right(), gy)

            painter.setPen(QPen(QColor(16, 185, 129, 245), 2.2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(sel)

            dim_text = f"{phys_w} × {phys_h} px"
            badge = QRect(sel.left(), max(4, sel.top() - 28), 120, 22)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(16, 185, 129, 235))
            painter.drawRoundedRect(badge, 6, 6)
            df = QFont("Segoe UI", 8)
            df.setBold(True)
            painter.setFont(df)
            painter.setPen(QColor(6, 28, 20))
            painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, dim_text)

        painter.end()


class RegionSelectorOverlay(_ScreenSelectorPane):
    """Multi-monitor mixed-DPI-safe region selector spawning one native-DPI pane per monitor."""

    region_selected = Signal(list)  # [phys_left, phys_top, phys_width, phys_height]
    cancelled = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(screen=None, parent=parent)
        self._extra_panes: list[_ScreenSelectorPane] = []
        self.pane_selected.connect(self._handle_selected)
        self.pane_cancelled.connect(self._handle_cancelled)

    def _clear_extra_panes(self) -> None:
        for pane in self._extra_panes:
            try:
                pane.hide()
                pane.pane_selected.disconnect(self._handle_selected)
                pane.pane_cancelled.disconnect(self._handle_cancelled)
                pane.deleteLater()
            except Exception:
                pass
        self._extra_panes.clear()

    def begin_selection(self) -> None:
        self._clear_extra_panes()
        screens = list(QGuiApplication.screens())
        if not screens:
            self._reset_drag()
            self.show()
            self.activateWindow()
            return

        # Primary screen uses `self`; each additional monitor gets its own native-DPI pane
        primary = QGuiApplication.primaryScreen() or screens[0]
        self.show_on_screen(primary)
        for scr in screens:
            if scr is primary:
                continue
            pane = _ScreenSelectorPane(screen=scr)
            pane.pane_selected.connect(self._handle_selected)
            pane.pane_cancelled.connect(self._handle_cancelled)
            self._extra_panes.append(pane)
            pane.show_on_screen(scr)
        self.activateWindow()

    def _hide_all(self) -> None:
        self.hide()
        self._clear_extra_panes()

    def _handle_selected(self, region: list) -> None:
        if not self.isVisible():
            return
        self._hide_all()
        self.region_selected.emit(region)

    def _handle_cancelled(self) -> None:
        if not self.isVisible():
            return
        self._hide_all()
        self.cancelled.emit()

    def closeEvent(self, event) -> None:
        self._clear_extra_panes()
        super().closeEvent(event)
