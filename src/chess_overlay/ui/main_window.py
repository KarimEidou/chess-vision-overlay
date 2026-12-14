"""Floating HUD with custom HiDPI vector controls, Mini-Pill mode, Tray, and Hotkeys."""

from __future__ import annotations

import json
import logging
import sys
import threading
import time
from pathlib import Path

from PySide6.QtCore import QPoint, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QCloseEvent,
    QColor,
    QFont,
    QGuiApplication,
    QHideEvent,
    QIcon,
    QMoveEvent,
    QPainter,
    QPixmap,
    QResizeEvent,
    QShowEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QSizePolicy,
    QSlider,
    QStackedWidget,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

from .. import __version__
from ..capture.screen_capture import ScreenCapturer, ScreenCoordinateMapper
from ..config import (
    ARROWS_MAX,
    ARROWS_MIN,
    DEPTH_MAX,
    DEPTH_MIN,
    OPACITY_MAX,
    OPACITY_MIN,
    SCAN_INTERVAL_MAX,
    SCAN_INTERVAL_MIN,
    AppConfig,
    SpeedPreset,
    get_default_config_path,
    get_default_pieces_dir,
)
from ..engine.stockfish_engine import StockfishEngine
from ..models import AnalysisResult, BoardDetection, EngineLine, PipelineTelemetry, RecognizedState
from ..pipeline.controller import PipelineController
from .eval_bar import EvalBarWidget
from .hotkeys import GlobalHotkeyManager
from .mini_board import MiniBoardWidget
from .overlay_window import OverlayWindow
from .region_selector import RegionSelectorOverlay
from .theme import DARK_STYLESHEET
from .widgets import (
    CoralCheckBox,
    CoralSlider,
    OverlayToggleButton,
    TabPillButton,
    VectorIconButton,
    WarmComboBox,
)

logger = logging.getLogger(__name__)

HUD_WIDTH = 300
_STARTUP_REG_SUBKEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
_STARTUP_REG_NAME = "ChessVisionOverlay"


def _interval_ms_to_hz(interval_ms: int) -> int:
    ms = max(SCAN_INTERVAL_MIN, min(SCAN_INTERVAL_MAX, int(interval_ms)))
    if ms <= 16:
        return 60
    return max(1, min(60, int(round(1000.0 / ms))))


def _hz_to_interval_ms(hz: int) -> int:
    h = max(1, min(60, int(hz)))
    if h >= 60:
        return 16
    return max(SCAN_INTERVAL_MIN, min(SCAN_INTERVAL_MAX, int(round(1000.0 / h))))


def _set_windows_startup_enabled(enabled: bool) -> None:
    """Update HKCU Run registry key for launch-on-startup (Windows only)."""
    if sys.platform != "win32":
        return
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _STARTUP_REG_SUBKEY, 0, winreg.KEY_SET_VALUE) as key:
            if enabled:
                exe = Path(sys.executable)
                pythonw = exe.with_name("pythonw.exe")
                launcher = pythonw if pythonw.is_file() else exe
                cmd = f'"{launcher}" -m chess_overlay.main'
                winreg.SetValueEx(key, _STARTUP_REG_NAME, 0, winreg.REG_SZ, cmd)
            else:
                try:
                    winreg.DeleteValue(key, _STARTUP_REG_NAME)
                except FileNotFoundError:
                    pass
    except Exception as exc:
        logger.warning("Could not update Windows startup entry: %s", exc)


def _create_app_icon() -> QIcon:
    """Render a crisp 32x32 coral chess knight application icon dynamically (zero external .ico dependency)."""
    pix = QPixmap(32, 32)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setBrush(QColor("#EE795C"))
    p.setPen(Qt.PenStyle.NoPen)
    p.drawRoundedRect(2, 2, 28, 28, 8, 8)
    font = QFont("Segoe UI Symbol", 17)
    font.setBold(True)
    p.setFont(font)
    p.setPen(QColor("#1C1B17"))
    p.drawText(pix.rect(), Qt.AlignmentFlag.AlignCenter, "♞")
    p.end()
    return QIcon(pix)


class _EngineLineCard(QFrame):
    """Clickable principal variation row."""

    clicked = Signal(int)

    def __init__(self, rank: int, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.rank = rank
        self._has_line = False
        self.setObjectName("LineCard")
        self.setProperty("selected", rank == 1)
        self.setFixedHeight(28)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(7, 3, 7, 3)
        layout.setSpacing(7)

        self._rank_badge = QLabel(f"#{rank}")
        self._rank_badge.setFixedSize(24, 19)
        self._rank_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._rank_badge.setStyleSheet(
            "background-color: #E3DDD5; color: #3D3934; border: none;"
            "border-radius: 5px; font-weight: 700; font-size: 10px;"
        )

        self._moves_lbl = QLabel("—")
        self._moves_lbl.setStyleSheet("color: #7A746C; font-size: 10.5px; font-weight: 500;")
        self._moves_lbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

        self._depth_lbl = QLabel("")
        self._depth_lbl.setStyleSheet("color: #969087; font-size: 9.5px; font-weight: 500;")

        self._score_lbl = QLabel("—")
        self._score_lbl.setMinimumWidth(40)
        self._score_lbl.setFixedHeight(19)
        self._score_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._score_lbl.setStyleSheet(
            "background-color: #E3DDD5; color: #6E6860; border: none;"
            "border-radius: 5px; font-weight: 700; font-size: 10px; padding: 0px 5px;"
        )

        layout.addWidget(self._rank_badge)
        layout.addWidget(self._moves_lbl, 1)
        layout.addWidget(self._depth_lbl)
        layout.addWidget(self._score_lbl)

    def set_selected(self, selected: bool) -> None:
        if self.property("selected") == selected:
            return
        self.setProperty("selected", selected)
        self.style().unpolish(self)
        self.style().polish(self)
        if selected:
            self._rank_badge.setStyleSheet(
                "background-color: #E3DDD5; color: #1C1B17; border: none;"
                "border-radius: 5px; font-weight: 700; font-size: 10px;"
            )
        else:
            self._rank_badge.setStyleSheet(
                "background-color: #E6E1D9; color: #6E6860; border: none;"
                "border-radius: 5px; font-weight: 700; font-size: 10px;"
            )

    def set_line(self, line: EngineLine | None) -> None:
        if getattr(self, "_rendered_line", False) == line:
            return
        self._rendered_line = line
        self._has_line = line is not None
        self.setCursor(Qt.CursorShape.PointingHandCursor if self._has_line else Qt.CursorShape.ArrowCursor)
        if line is None:
            self._score_color = None
            self._score_lbl.setText("—")
            self._score_lbl.setStyleSheet(
                "background-color: #E3DDD5; color: #6E6860; border: none;"
                "border-radius: 5px; font-weight: 700; font-size: 10px; padding: 0px 5px;"
            )
            self._moves_lbl.setText("—")
            self._moves_lbl.setStyleSheet("color: #7A746C; font-size: 10.5px; font-weight: 500;")
            self._depth_lbl.setText("")
            return

        score_s = line.format_score()
        self._score_lbl.setText(score_s)
        is_pos = (line.mate_in is not None and line.mate_in > 0) or (
            line.mate_in is None and (line.score_cp or 0) >= 0
        )
        fg = "#1D7A4D" if is_pos else "#C94A2E"
        if getattr(self, "_score_color", None) != fg:
            self._score_color = fg
            self._score_lbl.setStyleSheet(
                f"background-color: #E3DDD5; color: {fg}; border: none;"
                "border-radius: 5px; font-weight: 700; font-size: 10px; padding: 0px 5px;"
            )
        if line.san_moves:
            lead = f"<b style='color:#1C1B17;'>{line.san_moves[0]}</b>"
            rest = " ".join(line.san_moves[1:4])
            self._moves_lbl.setText(f"{lead} <span style='color:#7A746C;'>{rest}</span>" if rest else lead)

        else:
            self._moves_lbl.setText("—")
        self._depth_lbl.setText(f"d{line.depth}")

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._has_line:
            self.clicked.emit(self.rank)
        super().mousePressEvent(event)


class _DraggableHeaderBar(QFrame):
    """Frameless title bar supporting smooth drag-to-move and double-click to toggle Mini Pill."""

    double_clicked = Signal()

    def __init__(self, target_window: QMainWindow, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._target = target_window
        self._drag_offset: QPoint | None = None
        self.setObjectName("HeaderBar")
        self.setCursor(Qt.CursorShape.SizeAllCursor)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self._target.frameGeometry().topLeft()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._drag_offset is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            self._target.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        self._drag_offset = None
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.double_clicked.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


class MainWindow(QMainWindow):
    """Warm parchment 300px floating HUD with unified Setup-style tabs, Mini Pill, Tray, and Hotkeys."""

    def __init__(
        self,
        config: AppConfig,
        capturer: ScreenCapturer,
        controller: PipelineController,
        engine: StockfishEngine,
        config_path: Path | None = None,
        enable_system_integrations: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._config = config
        self._config_path = config_path
        self._capturer = capturer
        self._controller = controller
        self._engine = engine
        self._pending_engine_name = False
        self._enable_system_integrations = enable_system_integrations

        self._loading_ui = True
        self._closing = False
        self._selected_rank = 1
        self._current_fen: str = ""
        self._current_orientation = True
        self._current_detection: BoardDetection | None = None
        self._current_analysis: AnalysisResult | None = None
        self._last_saved_study_fen: str = ""
        self._last_notified_fen: str = ""
        self._tray_hint_shown: bool = False
        self._preview_active: bool = False
        self._was_paused_before_preview: bool = False
        self._was_paused_before_select: bool | None = None
        self._tray_menu: QMenu | None = None
        self._last_dot_color: str = ""
        self._last_foot_status: str = ""
        self._last_foot_error: str = ""
        self._auto_active = False
        self._auto_registered = False
        self._auto_status = ""
        self._auto_notice = QTimer(self)
        self._auto_notice.setSingleShot(True)
        self._auto_notice.timeout.connect(self._refresh_footer)
        self._scan_rate = "1Hz"

        # Thread-safe cached physical bounds of HUD so BoardDetector never self-detects HUD widgets
        self._bounds_lock = threading.Lock()
        self._window_phys_rect: tuple[float, float, float, float] | None = None

        icon = _create_app_icon()
        QApplication.setWindowIcon(icon)
        self.setWindowIcon(icon)
        self.setWindowTitle(f"ChessVision Overlay v{__version__}")
        flags = Qt.WindowType.FramelessWindowHint | Qt.WindowType.Window
        if config.ui.always_on_top:
            flags |= Qt.WindowType.WindowStaysOnTopHint
        self.setWindowFlags(flags)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFixedWidth(HUD_WIDTH)
        self.setStyleSheet(DARK_STYLESHEET)

        self.overlay = OverlayWindow(config.overlay)
        self.region_selector = RegionSelectorOverlay()

        # Hidden auxiliary widgets preserved for API/test compatibility without cluttering the 3 tabs
        self.eval_bar = EvalBarWidget()
        self.eval_bar.resize(28, 170)
        self.mini_board = MiniBoardWidget()

        # Debounced config persistence timer
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(350)
        self._save_timer.timeout.connect(self._persist_config)

        # Debounced engine settings timer
        self._engine_apply_timer = QTimer(self)
        self._engine_apply_timer.setSingleShot(True)
        self._engine_apply_timer.setInterval(220)
        self._engine_apply_timer.timeout.connect(self._flush_engine_settings)

        self._copy_reset_timer = QTimer(self)
        self._copy_reset_timer.setSingleShot(True)
        self._copy_reset_timer.setInterval(1200)
        self._copy_reset_timer.timeout.connect(self._reset_copy_icon)

        self._tray: QSystemTrayIcon | None = None
        self._hotkeys: GlobalHotkeyManager | None = None

        self._build_ui()
        self._sync_ui_from_config()
        self._connect_signals()
        self._controller.enable_clear_ack(True)
        self._controller.set_excluded_rects_provider(self.get_excluded_screen_rects)

        if self._enable_system_integrations:
            self._setup_system_tray()
            self._setup_global_hotkeys()

        self._apply_compact_mode(config.ui.compact_mode, save=False)
        self._loading_ui = False

        # Position cleanly on screen edge (never dead center over the chessboard)
        self._position_initial_window()

    def _position_initial_window(self) -> None:
        screens = QGuiApplication.screens()
        wx = self._config.ui.window_x
        wy = self._config.ui.window_y
        if wx is not None and wy is not None:
            for screen in screens:
                avail = screen.availableGeometry()
                if avail.contains(wx + 24, wy + 24):
                    x = max(avail.left(), min(wx, avail.right() + 1 - self.width()))
                    y = max(avail.top(), min(wy, avail.bottom() + 1 - self.height()))
                    self.move(x, y)
                    return

        primary = QGuiApplication.primaryScreen()
        if primary is not None:
            avail = primary.availableGeometry()
            x = max(avail.left() + 8, avail.right() - self.width() - 14)
            y = avail.top() + 18
            self.move(x, y)

    # ---------------------------------------------------- Own-Window Exclusion
    def _refresh_cached_phys_rect(self) -> None:
        if not self.isVisible() or self.isMinimized():
            with self._bounds_lock:
                self._window_phys_rect = None
            return
        fg = self.frameGeometry()
        mapper = ScreenCoordinateMapper.from_qt_screens(QGuiApplication.screens())
        px, py, pw, ph = mapper.logical_to_physical_rect(
            float(fg.x()), float(fg.y()), float(fg.width()), float(fg.height())
        )
        with self._bounds_lock:
            self._window_phys_rect = (float(px), float(py), float(pw), float(ph))

    def get_excluded_screen_rects(self) -> list[tuple[float, float, float, float]]:
        with self._bounds_lock:
            rect = self._window_phys_rect
        return [rect] if rect is not None else []

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self._refresh_cached_phys_rect()

    def hideEvent(self, event: QHideEvent) -> None:
        super().hideEvent(event)
        self._refresh_cached_phys_rect()

    def moveEvent(self, event: QMoveEvent) -> None:
        super().moveEvent(event)
        self._refresh_cached_phys_rect()
        if not self._loading_ui and self.isVisible() and not self.isMinimized():
            # Hiding the HUD before the debounce timer fires must preserve this move.
            self._config.ui.window_x = event.pos().x()
            self._config.ui.window_y = event.pos().y()
            self._schedule_save()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._refresh_cached_phys_rect()

    # ---------------------------------------------------- System Tray & Hotkeys
    def _setup_system_tray(self) -> None:
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return
        tray = QSystemTrayIcon(self.windowIcon(), self)
        tray.setToolTip(f"ChessVision Overlay v{__version__} (Alt+H: Show/Hide HUD • Alt+O: Overlay)")

        menu = QMenu(self)
        self._tray_menu = menu
        act_ver = QAction(f"ChessVision Overlay v{__version__}", self)
        act_ver.setEnabled(False)
        menu.addAction(act_ver)
        menu.addSeparator()
        act_show = QAction("Show / Hide HUD  (Alt+H)", self)
        act_show.triggered.connect(self.toggle_hud_visibility)
        menu.addAction(act_show)

        act_compact = QAction("Mini Pill Mode  (Alt+M)", self)
        act_compact.triggered.connect(self.toggle_compact_mode)
        menu.addAction(act_compact)

        act_ov = QAction("Toggle Overlay Arrows  (Alt+O)", self)
        act_ov.triggered.connect(self._toggle_overlay_shortcut)
        menu.addAction(act_ov)

        menu.addSeparator()
        speed_menu = menu.addMenu("Speed Mode")
        for preset, label in (("bullet", "Bullet (Ultra-Fast)"), ("blitz", "Blitz (Fast)"), ("deep", "Deep Analysis")):
            a = QAction(label, self)
            a.triggered.connect(lambda _chk=False, p=preset: self._apply_speed_preset(p))  # type: ignore[arg-type]
            speed_menu.addAction(a)

        act_reg = QAction("Select Board Region...", self)
        act_reg.triggered.connect(self._on_begin_region_select)
        menu.addAction(act_reg)

        act_pause = QAction("Pause / Resume  (Alt+P)", self)
        act_pause.triggered.connect(self._on_pause_clicked)
        menu.addAction(act_pause)

        menu.addSeparator()
        act_quit = QAction("Quit ChessVision", self)
        act_quit.triggered.connect(self.close)
        menu.addAction(act_quit)

        tray.setContextMenu(menu)
        tray.activated.connect(self._on_tray_activated)
        tray.show()
        self._tray = tray

    def _on_tray_activated(self, reason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self.toggle_hud_visibility()

    def _setup_global_hotkeys(self) -> None:
        app = QApplication.instance()
        if app is None:
            return
        hk = GlobalHotkeyManager(app, parent=self)
        hk.toggle_hud.connect(self.toggle_hud_visibility)
        hk.toggle_overlay.connect(self._toggle_overlay_shortcut)
        hk.toggle_compact.connect(self.toggle_compact_mode)
        hk.toggle_autoplay.connect(self._toggle_autoplay)
        hk.toggle_pause.connect(self._on_pause_clicked)
        hk.force_rescan.connect(self._controller.request_force_rescan)
        if self._config.ui.global_hotkeys:
            self._register_shortcuts(hk)
        self._hotkeys = hk

    def toggle_hud_visibility(self) -> None:
        """Show or completely hide the HUD while keeping transparent overlay arrows live."""
        if self._closing:
            return
        if self.isVisible() and not self.isMinimized():
            self.hide()
            if self._tray is not None and not self._tray_hint_shown:
                self._tray_hint_shown = True
                self._tray.showMessage(
                    "ChessVision Overlay",
                    "HUD hidden — overlay arrows stay active. Press Alt+H or click tray icon to show.",
                    QSystemTrayIcon.MessageIcon.Information,
                    2500,
                )
        else:
            self.showNormal()
            self.raise_()
            self.activateWindow()

    def _on_minimize_clicked(self) -> None:
        if self._config.ui.minimize_to_tray and self._tray is not None:
            self.toggle_hud_visibility()
        else:
            self.showMinimized()

    def toggle_compact_mode(self) -> None:
        self._apply_compact_mode(not self._config.ui.compact_mode, save=True)

    def _toggle_overlay_shortcut(self) -> None:
        self._overlay_toggle_btn.setChecked(not self._overlay_toggle_btn.isChecked())

    # ------------------------------------------------------------------ UI Build
    def _build_ui(self) -> None:
        shell = QFrame()
        shell.setObjectName("HudShell")
        self.setCentralWidget(shell)

        outer = QVBoxLayout(shell)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # ---- 1. Persistent Header Bar (42px, draggable, doubles as Mini Pill) ----
        self._header_bar = _DraggableHeaderBar(self)
        self._header_bar.setFixedHeight(42)
        hlay = QHBoxLayout(self._header_bar)
        hlay.setContentsMargins(13, 6, 10, 6)
        hlay.setSpacing(5)

        mark = QLabel()
        mark.setPixmap(self.windowIcon().pixmap(22, 22))
        self._title_lbl = QLabel("ChessVision")
        self._title_lbl.setStyleSheet("font-size: 13px; font-weight: 700; color: #1C1B17;")

        # Compact inline move readout (visible in Mini Pill mode)
        self._pill_move_lbl = QLabel("—")
        self._pill_move_lbl.setStyleSheet("font-size: 13px; font-weight: 800; color: #1C1B17;")
        self._pill_move_lbl.setVisible(False)

        self._pill_score_lbl = QLabel("")
        self._pill_score_lbl.setStyleSheet("font-size: 11px; font-weight: 700; color: #57524C;")
        self._pill_score_lbl.setVisible(False)

        self._compact_turn = QLabel()
        self._compact_turn.setStyleSheet("color: #57524C; font-size: 10px; font-weight: 600;")
        self._compact_turn.hide()
        self._version_badge = QLabel(f"v{__version__}")
        self._version_badge.setObjectName("VersionBadge")
        self._version_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._version_badge.setToolTip(f"ChessVision Overlay v{__version__}")

        self._hide_btn = VectorIconButton("", icon_name="minimize", variant="header", icon_size=10.5)
        self._hide_btn.setFixedSize(24, 24)
        self._hide_btn.setToolTip("Hide HUD to Tray — Overlay stays ON (Alt+H)")

        self._compact_btn = VectorIconButton("", icon_name="compact", variant="header", icon_size=10.0)
        self._compact_btn.setFixedSize(24, 24)
        self._compact_btn.setToolTip("Collapse to Mini Pill (Alt+M)")

        self._close_btn = VectorIconButton("", icon_name="close", variant="header_close", icon_size=10.0)
        self._close_btn.setFixedSize(24, 24)
        self._close_btn.setToolTip("Quit ChessVision")

        hlay.addWidget(mark)
        hlay.addWidget(self._title_lbl)
        hlay.addWidget(self._compact_turn)
        hlay.addWidget(self._pill_move_lbl)
        hlay.addWidget(self._pill_score_lbl)
        hlay.addWidget(self._version_badge)
        hlay.addStretch(1)
        hlay.addWidget(self._hide_btn)
        hlay.addWidget(self._compact_btn)
        hlay.addWidget(self._close_btn)
        outer.addWidget(self._header_bar)

        # ---- 2. Expandable Body ----
        self._body_widget = QWidget()
        body = QVBoxLayout(self._body_widget)
        body.setContentsMargins(12, 8, 12, 8)
        body.setSpacing(8)

        hero_card = QFrame()
        hero_card.setObjectName("HeroCard")
        hero_card.setFixedHeight(72)
        hero_lay = QHBoxLayout(hero_card)
        hero_lay.setContentsMargins(10, 8, 10, 10)
        self._piece_tile = QLabel()
        self._piece_tile.setFixedSize(46, 46)
        self._piece_tile.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._piece_tile.setStyleSheet("background: #FCE9E3; border-radius: 10px;")
        self._piece_icons = {}
        self._show_piece("wN")
        hero_lay.addWidget(self._piece_tile)
        hero_lay.setSpacing(8)

        hero_left = QVBoxLayout()
        hero_left.setContentsMargins(0, 0, 0, 0)
        hero_left.setSpacing(2)
        hero_left.setAlignment(Qt.AlignmentFlag.AlignVCenter)
        self._hero_move_lbl = QLabel("Finding board")
        self._hero_move_lbl.setObjectName("HeroMove")
        self._hero_sub_lbl = QLabel("Open a game to start")
        self._hero_sub_lbl.setObjectName("HeroSub")
        hero_left.addWidget(self._hero_move_lbl)
        hero_left.addWidget(self._hero_sub_lbl)

        hero_right = QVBoxLayout()
        hero_right.setContentsMargins(0, 0, 0, 0)
        hero_right.setSpacing(0)
        hero_right.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._hero_score_lbl = QLabel("0.0")
        self._hero_score_lbl.setObjectName("ScoreBadge")
        self._hero_score_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._hero_turn_lbl = QLabel("EVAL")
        self._hero_turn_lbl.setObjectName("HeroEvalCaption")
        self._hero_turn_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hero_right.addWidget(self._hero_score_lbl)
        hero_right.addWidget(self._hero_turn_lbl)

        hero_lay.addLayout(hero_left, 1)
        hero_lay.addLayout(hero_right)
        self._balance = QFrame(hero_card)
        self._balance.setGeometry(11, 64, 252, 3)
        self._balance.setStyleSheet("background: #57524C; border-radius: 1px;")
        self._white_share = QFrame(self._balance)
        self._white_share.setGeometry(0, 0, 126, 3)
        self._white_share.setStyleSheet("background: #EE795C; border-radius: 1px;")
        self._balance.hide()
        body.addWidget(hero_card)

        # -- Speed Preset Row (3 symmetrically centered equal buttons) --
        speed_row = QHBoxLayout()
        speed_row.setContentsMargins(0, 0, 0, 0)
        speed_row.setSpacing(7)
        self._speed_group = QButtonGroup(self)
        self._speed_bullet_btn = VectorIconButton("BULLET", icon_name="bolt", variant="preset", icon_size=11.0)
        self._speed_blitz_btn = VectorIconButton("BLITZ", icon_name="timer", variant="preset", icon_size=11.0)
        self._speed_deep_btn = VectorIconButton("DEEP", icon_name="star", variant="preset", icon_size=11.0)
        self._speed_bullet_btn.setToolTip("Ultra-fast for 1-2 min games (~140ms max engine time, 1 arrow)")
        self._speed_blitz_btn.setToolTip("Fast & accurate for 3-5 min games (~300ms max, 2 arrows)")
        self._speed_deep_btn.setToolTip("Deep MultiPV analysis (depth 18, 3 arrows)")
        for b in (self._speed_bullet_btn, self._speed_blitz_btn, self._speed_deep_btn):
            b.setCheckable(True)
            b.setFixedHeight(30)
            self._speed_group.addButton(b)
            speed_row.addWidget(b, 1)
        body.addLayout(speed_row)

        # -- Action Row (centered: OVERLAY: ON ~2x | REGION 1x | PAUSE 1x) --
        action_row = QHBoxLayout()
        action_row.setContentsMargins(0, 0, 0, 0)
        action_row.setSpacing(6)
        self._overlay_toggle_btn = OverlayToggleButton()
        self._overlay_toggle_btn.setFixedHeight(30)
        self._overlay_toggle_btn.setToolTip("Toggle transparent screen arrows (Alt+O)")

        self._select_region_btn = VectorIconButton("REGION", icon_name="target", variant="outline", icon_size=11.0)
        self._select_region_btn.setFixedHeight(30)
        self._select_region_btn.setToolTip("Manually drag a box around your chessboard")

        self._pause_btn = VectorIconButton("PAUSE", icon_name="pause", variant="outline", icon_size=10.0)
        self._pause_btn.setFixedHeight(30)
        self._pause_btn.setToolTip("Pause / Resume scanning (Alt+P)")

        action_row.addWidget(self._overlay_toggle_btn, 11)
        action_row.addWidget(self._select_region_btn, 6)
        action_row.addWidget(self._pause_btn, 6)
        body.addLayout(action_row)

        # -- TOP MOVES Section --
        moves_wrap = QVBoxLayout()
        moves_wrap.setContentsMargins(0, 1, 0, 0)
        moves_wrap.setSpacing(5)

        lines_head = QHBoxLayout()
        lines_head.setContentsMargins(1, 0, 1, 0)
        lh_lbl = QLabel("ENGINE LINES")
        lh_lbl.setObjectName("TopMovesHeader")
        self._nps_lbl = QLabel("")
        self._nps_lbl.setObjectName("MutedLabel")
        self._confidence_lbl = QLabel()
        self._confidence_lbl.setObjectName("MutedLabel")
        lines_head.setSpacing(6)
        lines_head.addWidget(lh_lbl)
        lines_head.addWidget(self._confidence_lbl)
        lines_head.addStretch(1)
        lines_head.addWidget(self._nps_lbl)
        moves_wrap.addLayout(lines_head)

        self._line_cards: list[_EngineLineCard] = []
        for rank in (1, 2, 3):
            card = _EngineLineCard(rank)
            self._line_cards.append(card)
            moves_wrap.addWidget(card)
        body.addLayout(moves_wrap)

        # -- 3-Tab Pill Row (ALL THREE unified Setup active outline style) --
        tab_row = QHBoxLayout()
        tab_row.setContentsMargins(0, 2, 0, 0)
        tab_row.setSpacing(7)
        self._tab_group = QButtonGroup(self)
        self._tab_group.setExclusive(True)

        self._tab_overlay_btn = TabPillButton("Overlay")
        self._tab_board_btn = TabPillButton("Board")
        self._tab_setup_btn = TabPillButton("Setup")
        self._tab_buttons = (self._tab_overlay_btn, self._tab_board_btn, self._tab_setup_btn)
        for idx, tb in enumerate(self._tab_buttons):
            self._tab_group.addButton(tb, idx)
            tab_row.addWidget(tb, 1)
        self._tab_overlay_btn.setChecked(True)
        body.addLayout(tab_row)

        # -- Stacked Tab Content (Overlay | Board | Setup) --
        self._tabs = QStackedWidget()
        self._tabs.addWidget(self._build_overlay_tab())
        self._tabs.addWidget(self._build_board_tab())
        self._tabs.addWidget(self._build_setup_tab())
        # Let the tallest tab reserve enough room for every control row.
        self._tabs.setMinimumHeight(180)
        body.addWidget(self._tabs)

        # -- Persistent Full-Width Centered Dark Preview Button --
        self._preview_ov_btn = VectorIconButton("Preview arrows", variant="dark")
        self._preview_ov_btn.setCheckable(True)
        self._preview_ov_btn.setFixedHeight(33)
        self._preview_ov_btn.setToolTip("Show sample arrows on the detected board so you can tune overlay visuals live")
        quick = QHBoxLayout()
        quick.setSpacing(10)
        self._rescan_btn = VectorIconButton("Rescan", icon_name="target", variant="outline", icon_size=11.0)
        self._rescan_btn.setToolTip("Verify the current board again (Alt+R)")
        self._rescan_btn.setFixedHeight(33)
        self._rescan_btn.clicked.connect(self._controller.request_force_rescan)
        quick.addWidget(self._rescan_btn, 2)
        quick.addWidget(self._preview_ov_btn, 3)
        body.addLayout(quick)

        outer.addWidget(self._body_widget)

        # ---- 3. Persistent Status Footer ----
        self._footer = QFrame()
        self._footer.setObjectName("FooterBar")
        self._footer.setFixedHeight(32)
        flay = QHBoxLayout(self._footer)
        flay.setContentsMargins(13, 4, 12, 4)
        flay.setSpacing(6)

        self._status_dot = QLabel("●")
        self._status_dot.setStyleSheet("color: #EE795C; font-size: 10px; font-weight: 800; padding-bottom: 1px;")
        self._status_dot.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._foot_status_lbl = QLabel("Scanning • No Board")
        self._foot_status_lbl.setObjectName("FooterStatus")

        self._foot_perf_lbl = QLabel("1Hz • Alt+A off")
        self._foot_perf_lbl.setToolTip("Focus a practice board and press Alt+A to start or stop. Alt+H hides the HUD.")
        self._foot_perf_lbl.setObjectName("FooterBadge")
        self._foot_perf_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)

        flay.addWidget(self._status_dot)
        flay.addWidget(self._foot_status_lbl, 1)
        flay.addWidget(self._foot_perf_lbl)
        outer.addWidget(self._footer)

    def _make_field_label(self, text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setObjectName("FieldLabel")
        return lbl

    def _build_overlay_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 2, 0, 0)
        lay.setSpacing(7)

        title = QLabel("ARROW DISPLAY")
        title.setObjectName("SectionTitle")
        lay.addWidget(title)

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)
        grid.setColumnStretch(0, 0)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(2, 0)

        self._opacity_val_lbl = QLabel("90%")
        self._opacity_val_lbl.setObjectName("ValueLabel")
        self._opacity_val_lbl.setFixedWidth(34)
        self._opacity_val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._opacity_slider = CoralSlider(Qt.Orientation.Horizontal)
        self._opacity_slider.setRange(int(round(OPACITY_MIN * 100)), int(round(OPACITY_MAX * 100)))
        grid.addWidget(self._make_field_label("Opacity"), 0, 0)
        grid.addWidget(self._opacity_slider, 0, 1)
        grid.addWidget(self._opacity_val_lbl, 0, 2)

        self._style_combo = WarmComboBox()
        self._style_combo.addItem("Classic", "classic")
        self._style_combo.addItem("Modern Glow", "glow")
        self._style_combo.addItem("Minimal Flat", "flat")
        grid.addWidget(self._make_field_label("Style"), 1, 0)
        grid.addWidget(self._style_combo, 1, 1, 1, 2)

        self._arrows_combo = WarmComboBox()
        for n in range(ARROWS_MIN, ARROWS_MAX + 1):
            self._arrows_combo.addItem("1 Best Arrow" if n == 1 else f"Top {n} Arrows", n)
        grid.addWidget(self._make_field_label("Arrows"), 2, 0)
        grid.addWidget(self._arrows_combo, 2, 1, 1, 2)
        lay.addLayout(grid)

        cb_grid = QGridLayout()
        cb_grid.setContentsMargins(0, 2, 0, 0)
        cb_grid.setHorizontalSpacing(8)
        cb_grid.setVerticalSpacing(4)
        cb_grid.setColumnStretch(0, 1)
        cb_grid.setColumnStretch(1, 1)

        self._cb_highlights = CoralCheckBox("Highlights")
        self._cb_eval_bar = CoralCheckBox("Eval Bar")
        self._cb_move_pill = CoralCheckBox("Move Pill")
        self._cb_threat = CoralCheckBox("Reply Arrow")
        self._cb_brackets = CoralCheckBox("Brackets")
        self._cb_knight_l = CoralCheckBox("Knight L")

        cb_grid.addWidget(self._cb_highlights, 0, 0)
        cb_grid.addWidget(self._cb_eval_bar, 0, 1)
        cb_grid.addWidget(self._cb_move_pill, 1, 0)
        cb_grid.addWidget(self._cb_threat, 1, 1)
        cb_grid.addWidget(self._cb_brackets, 2, 0)
        cb_grid.addWidget(self._cb_knight_l, 2, 1)
        lay.addLayout(cb_grid)
        lay.addStretch(1)
        return w

    def _build_board_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 2, 0, 0)
        lay.setSpacing(7)

        title = QLabel("BOARD TRACKING")
        title.setObjectName("SectionTitle")
        lay.addWidget(title)

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)
        grid.setColumnStretch(0, 0)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(2, 0)

        self._monitor_combo = WarmComboBox()
        self._populate_monitors()
        grid.addWidget(self._make_field_label("Capture Method"), 0, 0)
        grid.addWidget(self._monitor_combo, 0, 1, 1, 2)

        self._orientation_combo = WarmComboBox()
        self._orientation_combo.addItem("White Perspective", "white")
        self._orientation_combo.addItem("Black Perspective", "black")
        self._orientation_combo.addItem("Auto-Detect", "auto")
        grid.addWidget(self._make_field_label("Orientation"), 1, 0)
        grid.addWidget(self._orientation_combo, 1, 1, 1, 2)

        self._freq_val_lbl = QLabel("60Hz")
        self._freq_val_lbl.setObjectName("ValueLabel")
        self._freq_val_lbl.setFixedWidth(34)
        self._freq_val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._freq_slider = CoralSlider(Qt.Orientation.Horizontal)
        self._freq_slider.setRange(1, 60)
        grid.addWidget(self._make_field_label("Scan Frequency"), 2, 0)
        grid.addWidget(self._freq_slider, 2, 1)
        grid.addWidget(self._freq_val_lbl, 2, 2)
        lay.addLayout(grid)

        cb_grid = QGridLayout()
        cb_grid.setContentsMargins(0, 4, 0, 4)
        cb_grid.setHorizontalSpacing(12)
        cb_grid.setVerticalSpacing(6)
        cb_grid.setColumnStretch(0, 1)
        cb_grid.setColumnStretch(1, 1)

        self._cb_board_borders = CoralCheckBox("Board borders")
        self._cb_focus_board = CoralCheckBox("Focus board")
        self._cb_auto_flip = CoralCheckBox("Auto Flip Board")
        self._cb_continuous_scan = CoralCheckBox("Continuous scan")
        self._cb_ignore_cursor = CoralCheckBox("Ignore cursor")
        self._cb_coordinates = CoralCheckBox("Coordinates")

        cb_grid.addWidget(self._cb_board_borders, 0, 0)
        cb_grid.addWidget(self._cb_focus_board, 0, 1)
        cb_grid.addWidget(self._cb_auto_flip, 1, 0)
        cb_grid.addWidget(self._cb_continuous_scan, 1, 1)
        cb_grid.addWidget(self._cb_ignore_cursor, 2, 0)
        cb_grid.addWidget(self._cb_coordinates, 2, 1)
        self._cb_win = CoralCheckBox("Play for win")
        self._cb_win.setToolTip("Autoplay avoids repeated positions when Stockfish finds a sound alternative. History starts with autoplay.")
        self._cb_win.setChecked(self._config.ui.play_for_win)
        self._cb_win.toggled.connect(self._on_win_toggled)
        cb_grid.addWidget(self._cb_win, 3, 0, 1, 2)
        self._auto_label = QLabel("Alt+A  /  Play the bottom side")
        self._auto_label.setObjectName("MutedLabel")
        cb_grid.addWidget(self._auto_label, 4, 0, 1, 2)
        lay.addLayout(cb_grid)
        lay.addStretch(1)
        return w

    def _build_setup_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 2, 0, 0)
        lay.setSpacing(7)

        title = QLabel("ENGINE & APP")
        title.setObjectName("SectionTitle")
        lay.addWidget(title)

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)
        grid.setColumnStretch(0, 0)
        grid.setColumnStretch(1, 1)

        # Position FEN container with borderless QLineEdit + inline right copy button
        fen_container = QFrame()
        fen_container.setObjectName("FenContainer")
        fen_container.setFixedHeight(26)
        fen_lay = QHBoxLayout(fen_container)
        fen_lay.setContentsMargins(2, 1, 2, 1)
        fen_lay.setSpacing(2)

        self._fen_edit = QLineEdit()
        self._fen_edit.setObjectName("FenInput")
        self._fen_edit.setReadOnly(True)
        self._fen_edit.setPlaceholderText("rnbqkbnr/pppppppp/8...")

        self._copy_fen_btn = VectorIconButton("", icon_name="copy", variant="inline", icon_size=11.5)
        self._copy_fen_btn.setFixedSize(22, 22)
        self._copy_fen_btn.setToolTip("Copy current position FEN to clipboard")

        fen_lay.addWidget(self._fen_edit, 1)
        fen_lay.addWidget(self._copy_fen_btn)
        grid.addWidget(self._make_field_label("Position FEN"), 0, 0)
        grid.addWidget(fen_container, 0, 1)

        # Engine selector combo
        self._engine_combo = WarmComboBox()
        self._populate_engine_combo()
        grid.addWidget(self._make_field_label("Engine"), 1, 0)
        grid.addWidget(self._engine_combo, 1, 1)

        # Search Depth combo (bi-directionally synced with hidden self._depth_slider for tests)
        self._depth_combo = WarmComboBox()
        for ply in range(DEPTH_MIN, DEPTH_MAX + 1):
            self._depth_combo.addItem(f"{ply} Ply", ply)
        self._depth_slider = QSlider(Qt.Orientation.Horizontal, self)
        self._depth_slider.setRange(DEPTH_MIN, DEPTH_MAX)
        self._depth_slider.setVisible(False)
        grid.addWidget(self._make_field_label("Search Depth"), 2, 0)
        grid.addWidget(self._depth_combo, 2, 1)
        lay.addLayout(grid)

        cb_grid = QGridLayout()
        cb_grid.setContentsMargins(0, 2, 0, 0)
        cb_grid.setHorizontalSpacing(6)
        cb_grid.setVerticalSpacing(4)
        cb_grid.setColumnStretch(0, 1)
        cb_grid.setColumnStretch(1, 1)

        self._cb_global_hotkeys = CoralCheckBox("Global hotkeys")
        self._cb_deep_mode = CoralCheckBox("Deep Analysis Mode")
        self._cb_launch_startup = CoralCheckBox("Launch on Startup")
        self._cb_audio_notif = CoralCheckBox("Audio Notifications")
        self._cb_min_tray = CoralCheckBox("Minimize to Tray")
        self._cb_auto_save = CoralCheckBox("Auto-Save Studies")

        cb_grid.addWidget(self._cb_global_hotkeys, 0, 0)
        cb_grid.addWidget(self._cb_deep_mode, 0, 1)
        cb_grid.addWidget(self._cb_launch_startup, 1, 0)
        cb_grid.addWidget(self._cb_audio_notif, 1, 1)
        cb_grid.addWidget(self._cb_min_tray, 2, 0)
        cb_grid.addWidget(self._cb_auto_save, 2, 1)
        lay.addLayout(cb_grid)
        lay.addStretch(1)
        return w

    def _format_engine_display_name(self) -> str:
        raw_name = "" if self._pending_engine_name else str(getattr(self._engine, "engine_name", "") or "").strip()
        if not raw_name or raw_name.lower() == "stockfish":
            path = self._config.engine.stockfish_path
            stem = Path(path).stem if path else ""
            raw_name = "Stockfish" if (not stem or stem.lower() == "stockfish") else stem
        if "(Local)" not in raw_name:
            return f"{raw_name} (Local)"
        return raw_name

    def _populate_engine_combo(self) -> None:
        self._engine_combo.clear()
        self._engine_combo.addItem(self._format_engine_display_name(), self._config.engine.stockfish_path)
        self._engine_combo.addItem("Browse Engine...", "__browse__")
        self._engine_combo.setCurrentIndex(0)

    def _populate_monitors(self) -> None:
        self._monitor_combo.clear()
        added_zero = False
        try:
            for mon in self._capturer.list_monitors():
                if mon.index == 0:
                    self._monitor_combo.addItem("All monitors", 0)
                    added_zero = True
                else:
                    self._monitor_combo.addItem(f"Monitor {mon.index} ({mon.width}×{mon.height})", mon.index)
        except Exception:
            pass
        if not added_zero:
            self._monitor_combo.insertItem(0, "All monitors", 0)
        saved = self._config.vision.monitor_index
        if self._monitor_combo.findData(saved) < 0:
            self._monitor_combo.addItem(f"Monitor {saved} (unavailable)", saved)
        self._monitor_combo.addItem("Manual Region...", "manual")

    def _clear_speed_preset_buttons(self) -> None:
        """Uncheck all speed preset pills cleanly even when QButtonGroup is exclusive."""
        self._speed_group.setExclusive(False)
        for btn in (self._speed_bullet_btn, self._speed_blitz_btn, self._speed_deep_btn):
            btn.setChecked(False)
        self._speed_group.setExclusive(True)

    def _clamp_to_current_screen(self) -> None:
        """Keep the expanded HUD comfortably inside the current screen's available area."""
        screens = QGuiApplication.screens()
        if not screens:
            return
        center = self.frameGeometry().center()
        screen = QGuiApplication.screenAt(center) or QGuiApplication.primaryScreen() or screens[0]
        avail = screen.availableGeometry()
        w = max(self.width(), HUD_WIDTH)
        h = self.height()
        x = max(avail.left() + 4, min(self.x(), avail.right() - w - 4))
        y = max(avail.top() + 4, min(self.y(), avail.bottom() - h - 4))
        if x != self.x() or y != self.y():
            self.move(x, y)

    # ------------------------------------------------------------- Config Sync
    def _sync_ui_from_config(self) -> None:
        ov = self._config.overlay
        eng = self._config.engine
        vis = self._config.vision
        ui = self._config.ui

        self._overlay_toggle_btn.setChecked(ov.enabled)
        self._update_overlay_btn_style(ov.enabled)
        self.mini_board.set_display_options(
            show_confidence=ui.show_confidence_overlay,
            num_arrows=ov.num_arrows,
            show_threat=ov.show_threat_arrow,
            knight_l_arrows=ov.knight_l_arrows,
            show_coordinates=ov.show_coordinates,
        )

        # Speed preset highlight
        if ui.speed_preset in ("bullet", "blitz", "deep"):
            self._speed_bullet_btn.setChecked(ui.speed_preset == "bullet")
            self._speed_blitz_btn.setChecked(ui.speed_preset == "blitz")
            self._speed_deep_btn.setChecked(ui.speed_preset == "deep")
        else:
            self._clear_speed_preset_buttons()

        # Overlay controls
        op_pct = int(round(ov.opacity * 100))
        self._opacity_slider.setValue(op_pct)
        self._opacity_val_lbl.setText(f"{op_pct}%")
        idx = self._style_combo.findData(ov.arrow_style)
        if idx >= 0:
            self._style_combo.setCurrentIndex(idx)
        idx = self._arrows_combo.findData(ov.num_arrows)
        if idx >= 0:
            self._arrows_combo.setCurrentIndex(idx)

        self._cb_highlights.setChecked(ov.show_square_highlights)
        self._cb_eval_bar.setChecked(ov.show_eval_bar)
        self._cb_move_pill.setChecked(ov.show_move_pill)
        self._cb_threat.setChecked(ov.show_threat_arrow)
        self._cb_brackets.setChecked(ov.show_corner_brackets)
        self._cb_knight_l.setChecked(ov.knight_l_arrows)

        # Board controls
        if vis.manual_region is not None:
            midx = self._monitor_combo.findData("manual")
        else:
            midx = self._monitor_combo.findData(vis.monitor_index)
        if midx >= 0:
            self._monitor_combo.setCurrentIndex(midx)
        oidx = self._orientation_combo.findData(vis.orientation_mode)
        if oidx >= 0:
            self._orientation_combo.setCurrentIndex(oidx)
        hz = _interval_ms_to_hz(vis.scan_interval_ms)
        self._freq_slider.setValue(hz)
        self._freq_val_lbl.setText(f"{hz}Hz")

        self._cb_board_borders.setChecked(ov.show_corner_brackets)
        self._cb_focus_board.setChecked(vis.focus_detected_board)
        self._cb_auto_flip.setChecked(vis.auto_flip_board and vis.orientation_mode == "auto")
        self._cb_continuous_scan.setChecked(vis.continuous_scanning)
        self._cb_ignore_cursor.setChecked(vis.ignore_mouse_cursor)
        self._cb_coordinates.setChecked(ov.show_coordinates)

        # Setup controls
        self._fen_edit.setText(self._current_fen)
        self._populate_engine_combo()
        self._depth_slider.setValue(eng.depth)
        didx = self._depth_combo.findData(eng.depth)
        if didx >= 0:
            self._depth_combo.setCurrentIndex(didx)
        self._cb_global_hotkeys.setChecked(ui.global_hotkeys)
        self._cb_deep_mode.setChecked(not eng.use_movetime)
        self._cb_launch_startup.setChecked(ui.launch_on_startup)
        self._cb_audio_notif.setChecked(ui.audio_notifications)
        self._cb_min_tray.setChecked(ui.minimize_to_tray)
        self._cb_auto_save.setChecked(ui.auto_save_studies)

        for idx, card in enumerate(self._line_cards):
            card.setVisible(idx < eng.multipv)

        self._scan_rate = f"{hz}Hz"
        self._refresh_footer()

    def _fit_expanded_height(self) -> None:
        if self._config.ui.compact_mode:
            return
        self.setMinimumHeight(0)
        self.setMaximumHeight(16777215)
        self.setFixedWidth(HUD_WIDTH)
        if self._body_widget.layout() is not None:
            self._body_widget.layout().invalidate()
            self._body_widget.layout().activate()
        if self.centralWidget() is not None and self.centralWidget().layout() is not None:
            self.centralWidget().layout().invalidate()
            self.centralWidget().layout().activate()
        target_h = self.centralWidget().sizeHint().height() if self.centralWidget() is not None else self.sizeHint().height()
        self.resize(HUD_WIDTH, target_h)
        self._clamp_to_current_screen()

    def _apply_compact_mode(self, compact: bool, save: bool = True) -> None:
        self._config.ui.compact_mode = compact
        self._body_widget.setVisible(not compact)
        self._footer.setVisible(not compact)
        self._title_lbl.setVisible(not compact)
        self._compact_turn.setVisible(compact and bool(self._current_fen))
        self._pill_move_lbl.setVisible(compact)
        self._pill_score_lbl.setVisible(compact)
        self._compact_btn.set_icon_name("expand" if compact else "compact")
        self._compact_btn.setToolTip("Expand HUD (Alt+M)" if compact else "Collapse to Mini Pill (Alt+M)")
        self._header_bar.setProperty("compact", compact)
        self._header_bar.style().unpolish(self._header_bar)
        self._header_bar.style().polish(self._header_bar)
        if compact:
            self.setFixedSize(HUD_WIDTH, 44)
        else:
            self._fit_expanded_height()
        if save and not self._loading_ui:
            self._schedule_save()

    # ------------------------------------------------------------ Signal Wiring
    def _connect_signals(self) -> None:
        if hasattr(self._controller, "autoplay_changed"):
            self._controller.autoplay_changed.connect(self._show_autoplay)
            self._controller.autoplay_status.connect(self._on_autoplay_status)
        self._controller.board_detected.connect(self._on_board_detected)
        self._controller.state_updated.connect(self._on_state_updated)
        self._controller.analysis_updated.connect(self._on_analysis_updated)
        self._controller.telemetry_updated.connect(self._on_telemetry_updated)
        self._controller.clear_overlay_requested.connect(self._on_clear_overlay_requested)
        self._controller.calibration_finished.connect(self._on_calibration_finished)
        if hasattr(self._controller, "capture_exclusion_failed"):
            self._controller.capture_exclusion_failed.connect(self._on_capture_exclusion_failed)

        self._header_bar.double_clicked.connect(self.toggle_compact_mode)
        self._hide_btn.clicked.connect(self._on_minimize_clicked)
        self._compact_btn.clicked.connect(self.toggle_compact_mode)
        self._close_btn.clicked.connect(self.close)

        self._speed_bullet_btn.clicked.connect(lambda: self._apply_speed_preset("bullet"))
        self._speed_blitz_btn.clicked.connect(lambda: self._apply_speed_preset("blitz"))
        self._speed_deep_btn.clicked.connect(lambda: self._apply_speed_preset("deep"))

        self._overlay_toggle_btn.toggled.connect(self._on_overlay_toggled)
        self._select_region_btn.clicked.connect(self._on_begin_region_select)
        self._pause_btn.clicked.connect(self._on_pause_clicked)

        self.region_selector.region_selected.connect(self._on_region_selected)
        self.region_selector.cancelled.connect(self._on_region_cancelled)

        for card in self._line_cards:
            card.clicked.connect(self._on_line_selected)

        # Tab pills <-> QStackedWidget
        self._tab_group.idClicked.connect(self._tabs.setCurrentIndex)
        self._tabs.currentChanged.connect(self._on_tab_index_changed)

        # Tab 1: Overlay Settings
        self._opacity_slider.valueChanged.connect(self._on_overlay_settings_changed)
        self._style_combo.currentIndexChanged.connect(self._on_overlay_settings_changed)
        self._arrows_combo.currentIndexChanged.connect(self._on_overlay_settings_changed)
        self._cb_eval_bar.toggled.connect(self._on_eval_bar_toggled)
        for cb in (
            self._cb_highlights,
            self._cb_move_pill,
            self._cb_threat,
            self._cb_brackets,
            self._cb_knight_l,
        ):
            cb.toggled.connect(self._on_overlay_settings_changed)

        # Tab 2: Board Settings
        self._monitor_combo.currentIndexChanged.connect(self._on_capture_method_changed)
        self._orientation_combo.currentIndexChanged.connect(self._on_orientation_combo_changed)
        self._freq_slider.valueChanged.connect(self._on_scan_freq_changed)
        self._cb_board_borders.toggled.connect(self._on_board_borders_toggled)
        self._cb_focus_board.toggled.connect(self._on_board_toggles_changed)
        self._cb_auto_flip.toggled.connect(self._on_auto_flip_toggled)
        self._cb_continuous_scan.toggled.connect(self._on_board_toggles_changed)
        self._cb_ignore_cursor.toggled.connect(self._on_board_toggles_changed)
        self._cb_coordinates.toggled.connect(self._on_coordinates_toggled)

        # Tab 3: Setup Settings
        self._copy_fen_btn.clicked.connect(self._on_copy_fen)
        self._engine_combo.activated.connect(self._on_engine_combo_activated)
        self._depth_combo.currentIndexChanged.connect(self._on_depth_combo_changed)
        self._depth_slider.valueChanged.connect(self._on_depth_slider_changed)
        self._cb_global_hotkeys.toggled.connect(self._on_global_hotkeys_toggled)
        self._cb_deep_mode.toggled.connect(self._on_deep_mode_toggled)
        self._cb_launch_startup.toggled.connect(self._on_launch_startup_toggled)
        self._cb_audio_notif.toggled.connect(self._on_setup_ui_toggles_changed)
        self._cb_min_tray.toggled.connect(self._on_setup_ui_toggles_changed)
        self._cb_auto_save.toggled.connect(self._on_setup_ui_toggles_changed)

        # Bottom preview toggle
        self._preview_ov_btn.toggled.connect(self._on_preview_overlay_toggled)

    def _on_tab_index_changed(self, index: int) -> None:
        if 0 <= index < len(self._tab_buttons):
            self._tab_buttons[index].setChecked(True)

    # --------------------------------------------------------- Pipeline Slots
    def _on_clear_overlay_requested(self) -> None:
        if not self._preview_active and not self._auto_active:
            self.overlay.clear_drawings()
        self._controller.notify_overlay_cleared()

    def _on_capture_exclusion_failed(self) -> None:
        self.overlay.set_capture_exclusion_enabled(False)

    def _sync_capture_exclusion_to_controller(self) -> None:
        if not hasattr(self._controller, "set_overlay_capture_excluded"):
            return
        cap_supports = bool(getattr(self._capturer, "supports_capture_exclusion", False))
        self._controller.set_overlay_capture_excluded(
            cap_supports and self.overlay.is_excluded_from_capture
        )

    def _show_piece(self, key):
        if key not in self._piece_icons:
            icon = QIcon(str(get_default_pieces_dir() / f"{key}.svg"))
            self._piece_icons[key] = icon.pixmap(QSize(36, 36), self.devicePixelRatioF())
        self._piece_tile.setPixmap(self._piece_icons[key])

    def _set_hero_move_style(self, text: str, live: bool) -> None:
        self._hero_move_lbl.setText(text)
        if not live:
            self._balance.hide()
            self._show_piece("wN")
        target_name = "HeroMoveLive" if live else "HeroMove"
        if self._hero_move_lbl.objectName() != target_name:
            self._hero_move_lbl.setObjectName(target_name)
            self._hero_move_lbl.style().unpolish(self._hero_move_lbl)
            self._hero_move_lbl.style().polish(self._hero_move_lbl)

    def _reset_score_badge(self, text: str = "0.0", is_positive: bool = True) -> None:
        self._hero_score_lbl.setText(text)
        target = "ScoreBadge" if is_positive else "ScoreBadgeNeg"
        if self._hero_score_lbl.objectName() != target:
            self._hero_score_lbl.setObjectName(target)
            self._hero_score_lbl.style().unpolish(self._hero_score_lbl)
            self._hero_score_lbl.style().polish(self._hero_score_lbl)

    def _on_board_detected(self, det: BoardDetection | None) -> None:
        if self._closing:
            return
        self._current_detection = det
        self.overlay.set_board_detection(det)
        if det is not None:
            self._sync_capture_exclusion_to_controller()
        if det is None:
            self._current_analysis = None
            if self._preview_active:
                self._exit_preview_silent()
                self.overlay.set_paused_blank(self._was_paused_before_preview)
                if not self._was_paused_before_preview:
                    self._controller.set_paused(False)
            self._current_fen = ""
            self._confidence_lbl.clear()
            self._confidence_lbl.setToolTip("")
            self._compact_turn.hide()
            self._fen_edit.setText("")
            self._selected_rank = 1
            self._controller.set_selected_rank(1)
            if not self._controller.is_capture_exclusion_verified:
                self._controller.set_overlay_interior_snapshot(None, None, None)
            for card in self._line_cards:
                card.set_selected(card.rank == 1)
                card.set_line(None)
            self.mini_board.set_selected_rank(1)
            self.mini_board.set_state(None)
            self.mini_board.set_analysis(None)
            self.eval_bar.set_evaluation(None)
            self._set_hero_move_style("Finding board", live=False)
            self._hero_sub_lbl.setText("Open a game to start")
            self._hero_turn_lbl.setText("EVAL")
            self._hero_turn_lbl.setToolTip("")
            self._nps_lbl.setText("")
            self._pill_move_lbl.setText("No Board")
            self._pill_score_lbl.setText("")
            self._reset_score_badge("0.0", True)
            status = "Paused" if self._controller.is_paused else "Scanning • No Board"
            self._on_telemetry_updated(PipelineTelemetry(status=status))

    def _on_state_updated(self, state: RecognizedState, det: BoardDetection) -> None:
        if self._closing:
            return
        fen_changed = state.fen != self._current_fen or state.white_at_bottom != self._current_orientation
        self._current_orientation = state.white_at_bottom
        self._current_fen = state.fen
        if fen_changed:
            self._fen_edit.setText(state.fen)
            self._fen_edit.setCursorPosition(0)
        self._current_detection = det
        self._confidence_lbl.setText(f"{state.mean_confidence:.0%} vision")
        self._confidence_lbl.setToolTip(
            f"Average square confidence {state.mean_confidence:.1%} • Lowest {state.min_confidence:.1%}\n"
            + state.status_note
        )

        if fen_changed:
            self._current_analysis = None
            self._set_hero_move_style("Analyzing", live=False)
            self._hero_sub_lbl.setText("White to move" if state.turn == "w" else "Black to move")
            self._reset_score_badge("—")
            self._nps_lbl.clear()
            self._pill_move_lbl.setText("…")
            self._pill_score_lbl.clear()
            for card in self._line_cards:
                card.set_line(None)
            self._selected_rank = 1
            self._controller.set_selected_rank(1)
            for card in self._line_cards:
                card.set_selected(card.rank == 1)
            self.mini_board.set_selected_rank(1)
            self.mini_board.set_analysis(None)
            self.eval_bar.set_evaluation(None)
            self.overlay.set_selected_rank(1)
            # Remove moves belonging to the previous position even if the next
            # engine result is delayed. Autoplay only shows the continuous eval bar.
            if not self._preview_active and not self._auto_active:
                changed = self.overlay.set_analysis(None)
                if changed and not self._controller.is_capture_exclusion_verified:
                    self._sync_overlay_interior_to_controller()
                    self._controller.mark_overlay_updated(settle_ms=40.0)

        self.mini_board.set_state(state)
        self.eval_bar.set_orientation(state.white_at_bottom)
        self.overlay.set_board_detection(det)
        side = "WHITE" if state.turn == "w" else "BLACK"
        self._compact_turn.setText(side.title() if state.turn_confirmed else side.title() + "?")
        self._compact_turn.setVisible(self._config.ui.compact_mode)
        self._hero_turn_lbl.setText(side if state.turn_confirmed else side + "?")
        self._hero_turn_lbl.setToolTip(state.status_note if state.turn_confirmed else "Turn unconfirmed. Waiting for a move or highlights.")

    def _render_hero_for_analysis(self, analysis: AnalysisResult) -> None:
        if analysis.error:
            self._set_hero_move_style("Engine Error", live=False)
            self._hero_sub_lbl.setText(analysis.error)
            self._pill_move_lbl.setText("Err")
            self._pill_score_lbl.setText("")
            self._reset_score_badge("ERR", False)
            self._nps_lbl.setText("")
            self.eval_bar.set_evaluation(None)
            return

        if not analysis.lines:
            import chess
            try:
                outcome = chess.Board(analysis.fen).outcome()
            except ValueError:
                outcome = None
            title = "Game over" if not outcome else outcome.termination.name.replace("_", " ").title()
            self._set_hero_move_style(title, live=False)
            self._hero_sub_lbl.setText(outcome.result() if outcome else "No legal moves available")
            self._pill_move_lbl.setText("End")
            self._pill_score_lbl.setText("")
            self._reset_score_badge("—", True)
            self._nps_lbl.setText("")
            self.eval_bar.set_evaluation(None)
            return

        primary = next((ln for ln in analysis.lines if ln.rank == self._selected_rank), analysis.lines[0])
        self.eval_bar.set_evaluation(analysis.lines[0])

        self._set_hero_move_style(primary.best_san, live=True)
        symbol = primary.best_san[:1]
        piece = "K" if symbol == "O" else symbol if symbol in "KQRBN" else "P"
        self._show_piece(analysis.turn + piece)
        share = primary.win_probability_white()
        self._white_share.resize(round(self._balance.width()*share), 3)
        self._balance.setToolTip("White evaluation share, estimated from engine score")
        self._balance.show()
        uci = primary.best_uci
        move_route = f"{uci[:2]} → {uci[2:4]}" + (f"={uci[4].upper()}" if len(uci) == 5 else "")
        rank_tag = f" • #{primary.rank}" if primary.rank > 1 else ""
        self._hero_sub_lbl.setText(f"{move_route}{rank_tag}   /   Depth {analysis.depth}")

        score_s = primary.format_score()
        self._pill_move_lbl.setText(primary.best_san)
        self._pill_score_lbl.setText(score_s)

        is_pos = (primary.mate_in is not None and primary.mate_in > 0) or (
            primary.mate_in is None and (primary.score_cp or 0) >= 0
        )
        self._reset_score_badge(score_s, is_pos)

        if primary.nps > 0:
            nps_k = primary.nps / 1000.0
            nps_str = f"{nps_k / 1000.0:.1f}M" if nps_k >= 1000 else f"{nps_k:.0f}k"
            self._nps_lbl.setText(f"{nps_str} nps")
        else:
            self._nps_lbl.setText(f"d{analysis.depth}")

    def _sync_overlay_interior_to_controller(self) -> None:
        """Push exact Qt-rendered board-interior alpha, BGR, and touch mask to PipelineController."""
        snap = self.overlay.render_board_interior_overlay(size=0)
        if snap is None:
            self._controller.set_overlay_interior_snapshot(None, None, None)
        else:
            self._controller.set_overlay_interior_snapshot(snap[0], snap[1], snap[2])

    def _set_overlay_paused(self, paused: bool) -> None:
        self.overlay.set_paused_blank(paused)
        if self._current_detection is not None and not self._controller.is_capture_exclusion_verified:
            self._sync_overlay_interior_to_controller()

    def _maybe_autosave_study(self, analysis: AnalysisResult) -> None:
        if not self._config.ui.auto_save_studies or not analysis.is_final or not analysis.lines:
            return
        if analysis.fen == self._last_saved_study_fen:
            return
        self._last_saved_study_fen = analysis.fen
        try:
            base = (self._config_path or get_default_config_path()).parent
            study_path = base / "studies.jsonl"
            top = analysis.lines[0]
            rec = {
                "ts": round(time.time(), 2),
                "fen": analysis.fen,
                "best_uci": top.best_uci,
                "best_san": top.best_san,
                "score": top.format_score(),
                "depth": analysis.depth,
            }
            with study_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
        except Exception as exc:
            logger.debug("Auto-save study failed: %s", exc)

    def _maybe_play_audio_notification(self, analysis: AnalysisResult) -> None:
        if (
            not self._config.ui.audio_notifications
            or not self._enable_system_integrations
            or not analysis.is_final
            or not analysis.lines
        ):
            return
        if analysis.fen == self._last_notified_fen:
            return
        self._last_notified_fen = analysis.fen
        try:
            QApplication.beep()
        except Exception:
            pass

    def _on_analysis_updated(self, analysis: AnalysisResult) -> None:
        if self._closing or analysis.fen != self._current_fen or analysis.white_at_bottom != self._current_orientation:
            return
        if self._pending_engine_name and not analysis.error:
            self._pending_engine_name = False
            self._engine_combo.setItemText(0, self._format_engine_display_name())
        self._current_analysis = analysis
        if self._preview_active:
            return

        if analysis.lines and self._selected_rank > len(analysis.lines):
            self._selected_rank = 1
            self._controller.set_selected_rank(1)
            self.mini_board.set_selected_rank(1)
            self.overlay.set_selected_rank(1)

        self.mini_board.set_analysis(analysis)
        will_paint_overlay = (
            self._config.overlay.enabled
            and self._current_detection is not None
            and not self.overlay._paused_blank
            and bool(analysis.lines)
        )
        interior_changed = self.overlay.set_analysis(analysis, repaint_now=will_paint_overlay)
        cap_excl_verified = bool(getattr(self._controller, "is_capture_exclusion_verified", False))
        if not cap_excl_verified:
            if will_paint_overlay and interior_changed:
                self._sync_overlay_interior_to_controller()
                self._controller.mark_overlay_updated(settle_ms=40.0)
            elif will_paint_overlay:
                # Keep cached Qt interior snapshot synced so _overlay_bgr_u8 is never left None during settle
                self._sync_overlay_interior_to_controller()
            elif not analysis.lines and interior_changed:
                self._sync_overlay_interior_to_controller()
                self._controller.mark_overlay_updated(settle_ms=40.0)

        for idx, card in enumerate(self._line_cards):
            line = analysis.lines[idx] if idx < len(analysis.lines) else None
            card.set_line(line)
            card.set_selected(line is not None and card.rank == self._selected_rank)

        self._render_hero_for_analysis(analysis)
        self._maybe_autosave_study(analysis)
        self._maybe_play_audio_notification(analysis)

    def _on_telemetry_updated(self, t: PipelineTelemetry) -> None:
        if self._closing:
            return
        if t.error or "Blocked" in t.status:
            dot_color = "#D94126"
        elif "Locked" in t.status:
            dot_color = "#2E9E6B"
        elif any(word in t.status for word in ("Scan", "Track", "Stab", "Found")):
            dot_color = "#EE795C"
        else:
            dot_color = "#9A938A"
        if dot_color != self._last_dot_color:
            self._last_dot_color = dot_color
            self._status_dot.setStyleSheet(f"color: {dot_color}; font-size: 10px; font-weight: 800; padding-bottom: 1px;")
        self._last_foot_status = t.status
        self._last_foot_error = t.error
        if t.status == "Scanning • No Board" and not self._config.vision.manual_region:
            monitor = self._config.vision.monitor_index
            self._last_foot_status = f"No board on monitor {monitor}" if monitor else "Scanning all monitors"
        hz = t.fps
        if hz < 1 and not t.error and t.status != "Waiting for Desktop":
            hz = _interval_ms_to_hz(self._config.vision.scan_interval_ms)
        self._scan_rate = "Paused" if t.status == "Paused" else f"{hz:.0f}Hz"
        self._refresh_footer()

    def _refresh_footer(self):
        if self._auto_notice.isActive():
            return
        self._foot_status_lbl.setToolTip("" if self._auto_active else self._last_foot_error)
        if self._auto_active:
            shortcut = "Alt+A stop"
        elif not self._config.ui.global_hotkeys:
            shortcut = "Keys off"
        elif not self._auto_registered:
            shortcut = "Alt+A busy"
        elif self._controller.is_paused:
            shortcut = "Paused"
        else:
            shortcut = "Alt+A start"
        if not self._auto_active:
            self._version_badge.setText(f"v{__version__}")
            self._version_badge.setToolTip(f"ChessVision Overlay v{__version__}")
        status = self._auto_status if self._auto_active else self._last_foot_status
        self._foot_status_lbl.setText(status or "Scanning")
        self._foot_perf_lbl.setText(shortcut if shortcut == self._scan_rate else f"{self._scan_rate} • {shortcut}")

    def _on_calibration_finished(self, ok: bool, msg: str) -> None:
        if self._closing:
            return
        self._foot_status_lbl.setText(msg)
        if ok:
            self._config.vision.use_calibration = True
            self._schedule_save()

    # ---------------------------------------------------------- User Actions
    def _apply_speed_preset(self, preset: SpeedPreset) -> None:
        self._engine_apply_timer.stop()
        self._config.apply_speed_preset(preset)
        self._loading_ui = True
        self._sync_ui_from_config()
        self._loading_ui = False
        if not self._config.ui.compact_mode:
            self._fit_expanded_height()
        self.overlay.update_config(self._config.overlay)
        self.mini_board.set_display_options(
            num_arrows=self._config.overlay.num_arrows,
            show_threat=self._config.overlay.show_threat_arrow,
        )
        if not bool(getattr(self._controller, "is_capture_exclusion_verified", False)):
            self._sync_overlay_interior_to_controller()
            self._controller.notify_overlay_settings_changed(settle_ms=250.0)
        self._controller.apply_config(self._config, reanalyze=True)
        self._schedule_save()

    def _update_overlay_btn_style(self, enabled: bool) -> None:
        self._overlay_toggle_btn.setText("OVERLAY: ON" if enabled else "OVERLAY: OFF")
        self._overlay_toggle_btn.update()

    def _on_overlay_toggled(self, checked: bool) -> None:
        if self._loading_ui:
            return
        self._config.overlay.enabled = checked
        self._update_overlay_btn_style(checked)
        self.overlay.update_config(self._config.overlay)
        if checked:
            self._sync_capture_exclusion_to_controller()
        if not bool(getattr(self._controller, "is_capture_exclusion_verified", False)):
            self._sync_overlay_interior_to_controller()
            self._controller.notify_overlay_settings_changed(settle_ms=320.0)
        self._controller.apply_config(self._config, reanalyze=False)
        self._schedule_save()

    def _exit_preview_silent(self) -> None:
        """Internal helper to exit Preview arrows and restore saved analysis."""
        self._preview_active = False
        self._loading_ui = True
        self._preview_ov_btn.setChecked(False)
        self._loading_ui = False
        # A queued position change or lost board can invalidate the pre-preview arrows.
        if self._current_analysis is not None:
            self._on_analysis_updated(self._current_analysis)
        else:
            self.overlay.set_analysis(None)
            self.mini_board.set_analysis(None)

    def _on_preview_overlay_toggled(self, checked: bool) -> None:
        if self._loading_ui:
            return
        if checked:
            if self._current_detection is None:
                self._loading_ui = True
                self._preview_ov_btn.setChecked(False)
                self._loading_ui = False
                self._preview_active = False
                self._foot_status_lbl.setText("Detect or select a board first")
                return
            self._preview_active = True
            self._was_paused_before_preview = self._controller.is_paused
            self._controller.set_paused(True)
            self.overlay.set_paused_blank(False)
            demo = AnalysisResult(
                fen="r1bqkbnr/pppp1ppp/2n5/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 2 3",
                turn="w",
                white_at_bottom=self._current_orientation if self._current_fen else True,
                depth=16,
                is_final=True,
                lines=(
                    EngineLine(1, ("g1f3", "g8f6"), ("Nf3", "Nf6"), 45, None, 16),
                    EngineLine(2, ("f1b5", "a7a6"), ("Bb5", "a6"), 36, None, 16),
                    EngineLine(3, ("f1c4", "f8c5"), ("Bc4", "Bc5"), 28, None, 16),
                ),
            )
            self._controller.notify_overlay_settings_changed(settle_ms=350.0)
            self.overlay.set_analysis(demo)
            self.mini_board.set_analysis(demo)
        else:
            if not self._preview_active:
                return
            self._controller.notify_overlay_settings_changed(settle_ms=300.0)
            self._exit_preview_silent()
            if self._was_paused_before_preview:
                self._set_overlay_paused(True)
            else:
                self._controller.set_paused(False)

    def _register_shortcuts(self, manager):
        self._auto_registered = "Alt+A" in manager.register_all(autoplay=True)
        if not self._auto_registered:
            self._show_autoplay(False, "Alt+A unavailable")
        else:
            self._refresh_footer()

    def _on_win_toggled(self, enabled: bool) -> None:
        self._config.ui.play_for_win = enabled
        self._controller.set_play_for_win(enabled)
        self._schedule_save()

    def _toggle_autoplay(self):
        if self._closing or self._was_paused_before_select is not None or not self._config.ui.global_hotkeys:
            return
        if self._auto_active:
            # A worker may have stopped the session while its Qt signal is still queued.
            self._controller.disable_autoplay()
        elif self._preview_active:
            self._show_autoplay(False, "Exit preview first")
        else:
            self._controller.toggle_autoplay()

    def _on_autoplay_status(self, side, message):
        if self._auto_active and not self._closing:
            self._auto_status = message
            self._version_badge.setText("AUTO")
            self._version_badge.setToolTip(message)
            self._auto_label.setText(f"Alt+A to stop  /  {message}")
            self._refresh_footer()

    def _show_autoplay(self, active, message):
        if self._closing:
            return
        was_active = self._auto_active
        self._auto_active = active
        logger.info("Autoplay %s: %s", "active" if active else "inactive", message)
        self._auto_notice.stop()
        if active:
            self._version_badge.setStyleSheet(
                "QLabel#VersionBadge { background-color: transparent; color: #000000; "
                "border: 1px solid #000000; border-radius: 10px; "
                "min-height: 18px; max-height: 18px; padding: 0 7px; }"
            )
            self.overlay.set_eval_only(True)
            self.overlay.set_paused_blank(False)
            if not self._controller.is_capture_exclusion_verified:
                self._sync_overlay_interior_to_controller()
            self._on_autoplay_status("?", message)
            return
        if was_active:
            if self._current_analysis is None:
                self.overlay.set_analysis(None)
            self.overlay.set_eval_only(False)
        if was_active and not self._preview_active and not self._controller.is_paused:
            self.overlay.set_paused_blank(False)
            if self._current_analysis is not None:
                self._on_analysis_updated(self._current_analysis)
        self._auto_label.setText("Alt+A  /  Play the bottom side")
        self._version_badge.setStyleSheet("")
        self._version_badge.setText("A OFF")
        self._version_badge.setToolTip(message)
        self._foot_status_lbl.setText(message)
        self._foot_status_lbl.setToolTip(message)
        self._foot_perf_lbl.setText("Alt+A")
        self._auto_notice.start(5000)
        if self._tray is not None and message != "Stopped":
            self._tray.showMessage("Autoplay off", message, QSystemTrayIcon.MessageIcon.Information, 2000)

    def _on_pause_clicked(self) -> None:
        if self._closing or self._was_paused_before_select is not None:
            return
        if self._preview_active:
            self._exit_preview_silent()
            new_paused = not self._was_paused_before_preview
        else:
            new_paused = not self._controller.is_paused
        self._controller.set_paused(new_paused)
        self._pause_btn.setText("RESUME" if new_paused else "PAUSE")
        self._pause_btn.set_icon_name("play" if new_paused else "pause")
        self._pause_btn.set_danger(new_paused)
        self._set_overlay_paused(new_paused)

    def _on_begin_region_select(self) -> None:
        if self._closing or self._was_paused_before_select is not None:
            return
        if self._preview_active:
            self._was_paused_before_select = self._was_paused_before_preview
            self._exit_preview_silent()
        else:
            self._was_paused_before_select = self._controller.is_paused
        self._controller.set_paused(True)
        self._set_overlay_paused(True)
        try:
            self.region_selector.begin_selection()
        except (RuntimeError, OSError) as exc:
            logger.warning("Unable to select a board region: %s", exc)
            self.region_selector.close()
            self._on_region_cancelled()
            self._foot_status_lbl.setText("Region selection failed")

    def _on_region_selected(self, region: list) -> None:
        if self._was_paused_before_select is None:
            return
        # Do not restore arrows for the previous board while the worker resets its lock.
        self._on_board_detected(None)
        self._config.vision.manual_region = [int(v) for v in region]
        self._foot_status_lbl.setText(f"Region {region[2]}×{region[3]}")
        self._controller.set_manual_region(self._config.vision.manual_region)
        self._finish_region_select()
        self._schedule_save()

    def _on_region_cancelled(self) -> None:
        if self._was_paused_before_select is not None:
            self._finish_region_select()

    def _finish_region_select(self) -> None:
        was_paused = self._was_paused_before_select
        self._was_paused_before_select = None
        vis = self._config.vision
        self._loading_ui = True
        target = "manual" if vis.manual_region is not None else vis.monitor_index
        self._monitor_combo.setCurrentIndex(self._monitor_combo.findData(target))
        self._loading_ui = False
        if not was_paused:
            self._set_overlay_paused(False)
            self._controller.set_paused(False)

    def _reset_copy_icon(self) -> None:
        self._copy_fen_btn.set_icon_name("copy")

    def _on_copy_fen(self) -> None:
        text = self._current_fen or self._fen_edit.text().strip()
        if text:
            QApplication.clipboard().setText(text)
            self._copy_fen_btn.set_icon_name("check")
            self._copy_reset_timer.start()

    def _on_line_selected(self, rank: int) -> None:
        if self._current_analysis is None or rank > len(self._current_analysis.lines):
            return
        self._selected_rank = rank
        for card in self._line_cards:
            card.set_selected(card.rank == rank)
        self.mini_board.set_selected_rank(rank)
        self._controller.set_selected_rank(rank)
        self.overlay.set_selected_rank(rank)
        if not bool(getattr(self._controller, "is_capture_exclusion_verified", False)):
            self._sync_overlay_interior_to_controller()
            self._controller.notify_overlay_settings_changed(settle_ms=260.0)
        self._render_hero_for_analysis(self._current_analysis)

    # -------------------------------------------------- Tab 1: Overlay Actions
    def _on_eval_bar_toggled(self, checked: bool) -> None:
        if self._loading_ui:
            return
        # The docked bar is outside the captured board and needs no engine reset.
        self._config.overlay.show_eval_bar = checked
        self.overlay.update_config(self._config.overlay)
        self._schedule_save()

    def _on_overlay_settings_changed(self) -> None:
        if self._loading_ui or self._style_combo.currentIndex() < 0 or self._arrows_combo.currentIndex() < 0:
            return
        ov = self._config.overlay
        ov.opacity = self._opacity_slider.value() / 100.0
        self._opacity_val_lbl.setText(f"{self._opacity_slider.value()}%")
        ov.arrow_style = self._style_combo.currentData()
        ov.num_arrows = int(self._arrows_combo.currentData())
        ov.show_square_highlights = self._cb_highlights.isChecked()
        ov.show_eval_bar = self._cb_eval_bar.isChecked()
        ov.show_move_pill = self._cb_move_pill.isChecked()
        ov.show_threat_arrow = self._cb_threat.isChecked()
        ov.show_corner_brackets = self._cb_brackets.isChecked()
        ov.knight_l_arrows = self._cb_knight_l.isChecked()

        # Keep Board tab's "Board borders" in sync with Overlay tab's "Brackets"
        self._loading_ui = True
        self._cb_board_borders.setChecked(ov.show_corner_brackets)
        self._loading_ui = False

        self.overlay.update_config(ov)
        if not bool(getattr(self._controller, "is_capture_exclusion_verified", False)):
            self._sync_overlay_interior_to_controller()
            self._controller.notify_overlay_settings_changed(settle_ms=420.0)
        self.mini_board.set_display_options(
            num_arrows=ov.num_arrows,
            show_threat=ov.show_threat_arrow,
            knight_l_arrows=ov.knight_l_arrows,
        )

        # Auto-bump engine MultiPV if user requested more arrows than active lines
        if ov.num_arrows > self._config.engine.multipv:
            self._config.engine.multipv = ov.num_arrows
            self._config.ui.speed_preset = "custom"
            self._loading_ui = True
            self._clear_speed_preset_buttons()
            for idx, card in enumerate(self._line_cards):
                card.setVisible(idx < ov.num_arrows)
            self._loading_ui = False
            if not self._config.ui.compact_mode:
                self._fit_expanded_height()
            self._controller.apply_config(self._config, reanalyze=True)
        else:
            self._controller.apply_config(self._config, reanalyze=False)

        self._schedule_save()

    # ---------------------------------------------------- Tab 2: Board Actions
    def _on_capture_method_changed(self) -> None:
        if self._loading_ui:
            return
        data = self._monitor_combo.currentData()
        if data is None:
            return
        if data == "manual":
            self._on_begin_region_select()
            return
        vis = self._config.vision
        new_idx = int(data)
        changed = (new_idx != vis.monitor_index) or (vis.manual_region is not None)
        vis.monitor_index = new_idx
        vis.manual_region = None
        if changed:
            self._on_board_detected(None)
            self._controller.apply_config(self._config, reanalyze=False)
            self._controller.request_reset_board_lock()
            self._foot_status_lbl.setText("Scanning • No Board")
            self._schedule_save()

    def _on_orientation_combo_changed(self) -> None:
        if self._loading_ui:
            return
        mode = self._orientation_combo.currentData()
        if mode not in ("auto", "white", "black"):
            return
        self._config.vision.orientation_mode = mode
        self._config.vision.auto_flip_board = mode == "auto"
        self._loading_ui = True
        self._cb_auto_flip.setChecked(mode == "auto")
        self._loading_ui = False
        self._controller.apply_config(self._config, reanalyze=True)
        self._schedule_save()

    def _on_scan_freq_changed(self, hz: int) -> None:
        if self._loading_ui:
            return
        new_interval = _hz_to_interval_ms(hz)
        # Settings store whole milliseconds. Show the same effective frequency
        # before and after reload without snapping the slider during a drag.
        self._freq_val_lbl.setText(f"{_interval_ms_to_hz(new_interval)}Hz")
        if new_interval != self._config.vision.scan_interval_ms:
            self._config.vision.scan_interval_ms = new_interval
            self._config.ui.speed_preset = "custom"
            self._loading_ui = True
            self._clear_speed_preset_buttons()
            self._loading_ui = False
            self._controller.apply_config(self._config, reanalyze=False)
            self._schedule_save()

    def _on_board_borders_toggled(self, checked: bool) -> None:
        if self._loading_ui:
            return
        self._loading_ui = True
        self._cb_brackets.setChecked(checked)
        self._loading_ui = False
        self._on_overlay_settings_changed()

    def _on_auto_flip_toggled(self, checked: bool) -> None:
        if self._loading_ui:
            return
        self._config.vision.auto_flip_board = checked
        if checked:
            target_mode = "auto"
        else:
            # Lock current detected side when turning Auto Flip Board off
            target_mode = "white" if self._current_orientation else "black"
        self._config.vision.orientation_mode = target_mode  # type: ignore[assignment]
        self._loading_ui = True
        oidx = self._orientation_combo.findData(target_mode)
        if oidx >= 0:
            self._orientation_combo.setCurrentIndex(oidx)
        self._loading_ui = False
        self._controller.apply_config(self._config, reanalyze=True)
        self._schedule_save()

    def _on_board_toggles_changed(self) -> None:
        if self._loading_ui:
            return
        vis = self._config.vision
        vis.focus_detected_board = self._cb_focus_board.isChecked()
        vis.continuous_scanning = self._cb_continuous_scan.isChecked()
        vis.ignore_mouse_cursor = self._cb_ignore_cursor.isChecked()
        self._controller.apply_config(self._config, reanalyze=False)
        self._schedule_save()

    def _on_coordinates_toggled(self, checked: bool) -> None:
        if self._loading_ui:
            return
        self._config.overlay.show_coordinates = checked
        self.mini_board.set_display_options(show_coordinates=checked)
        self.overlay.update_config(self._config.overlay)
        self._schedule_save()

    # ---------------------------------------------------- Tab 3: Setup Actions
    def _on_engine_combo_activated(self, index: int) -> None:
        if self._loading_ui:
            return
        if self._engine_combo.itemData(index) == "__browse__":
            self._on_browse_stockfish()

    def _on_browse_stockfish(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Stockfish UCI Executable",
            str(Path(self._config.engine.stockfish_path).parent) if self._config.engine.stockfish_path else "",
            "Executables (*.exe);;All Files (*)",
        )
        if path:
            # The engine process still advertises the old name until its restart finishes.
            self._pending_engine_name = True
            self._config.engine.stockfish_path = path
            self._loading_ui = True
            self._populate_engine_combo()
            self._loading_ui = False
            self._controller.apply_config(self._config, reanalyze=True)
            self._schedule_save()
        else:
            self._loading_ui = True
            self._engine_combo.setCurrentIndex(0)
            self._loading_ui = False

    def _apply_depth_value(self, depth: int) -> None:
        clamped = max(DEPTH_MIN, min(DEPTH_MAX, int(depth)))
        self._config.engine.depth = clamped
        self._config.ui.speed_preset = "custom"
        self._loading_ui = True
        self._depth_slider.setValue(clamped)
        didx = self._depth_combo.findData(clamped)
        if didx >= 0:
            self._depth_combo.setCurrentIndex(didx)
        self._clear_speed_preset_buttons()
        self._loading_ui = False
        self._engine_apply_timer.start()
        self._schedule_save()

    def _on_depth_combo_changed(self) -> None:
        if self._loading_ui:
            return
        val = self._depth_combo.currentData()
        if val is not None:
            self._apply_depth_value(int(val))

    def _on_depth_slider_changed(self, value: int) -> None:
        if self._loading_ui:
            return
        self._apply_depth_value(value)

    def _on_global_hotkeys_toggled(self, checked: bool) -> None:
        if self._loading_ui:
            return
        if not checked:
            if self._auto_active or self._auto_registered:
                self._controller.disable_autoplay()
            self._auto_registered = False
        self._auto_notice.stop()
        self._config.ui.global_hotkeys = checked
        if self._hotkeys is not None:
            if checked:
                self._register_shortcuts(self._hotkeys)
            else:
                self._hotkeys.unregister_all()
        self._refresh_footer()
        self._schedule_save()

    def _on_deep_mode_toggled(self, checked: bool) -> None:
        if self._loading_ui:
            return
        self._config.engine.use_movetime = not checked
        self._config.ui.speed_preset = "custom"
        self._loading_ui = True
        self._clear_speed_preset_buttons()
        self._loading_ui = False
        self._engine_apply_timer.start()
        self._schedule_save()

    def _on_launch_startup_toggled(self, checked: bool) -> None:
        if self._loading_ui:
            return
        self._config.ui.launch_on_startup = checked
        if self._enable_system_integrations:
            _set_windows_startup_enabled(checked)
        self._schedule_save()

    def _on_setup_ui_toggles_changed(self) -> None:
        if self._loading_ui:
            return
        self._config.ui.audio_notifications = self._cb_audio_notif.isChecked()
        self._config.ui.minimize_to_tray = self._cb_min_tray.isChecked()
        self._config.ui.auto_save_studies = self._cb_auto_save.isChecked()
        self._schedule_save()

    def _flush_engine_settings(self) -> None:
        self._controller.apply_config(self._config, reanalyze=True)

    # ------------------------------------------------------------ Persistence
    def _schedule_save(self) -> None:
        self._save_timer.start()

    def _persist_config(self) -> None:
        try:
            if self.isVisible() and not self.isMinimized():
                pos = self.pos()
                self._config.ui.window_x = int(pos.x())
                self._config.ui.window_y = int(pos.y())
            self._config.save(self._config_path)
        except Exception as exc:
            logger.warning("Failed to save config: %s", exc)

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._closing:
            super().closeEvent(event)
            return
        self._closing = True
        self._was_paused_before_select = None
        if self._auto_active:
            self._controller.disable_autoplay()
        self._controller.enable_clear_ack(False)
        self._controller.set_excluded_rects_provider(None)
        self._save_timer.stop()
        self._engine_apply_timer.stop()
        self._copy_reset_timer.stop()
        self._auto_notice.stop()
        self._persist_config()
        if self._hotkeys is not None:
            self._hotkeys.unregister_all()
        if self._tray is not None:
            self._tray.hide()
        self.region_selector.close()
        self.overlay.close()
        self.eval_bar.close()
        self.mini_board.close()
        super().closeEvent(event)
        if self._enable_system_integrations:
            QApplication.quit()
