"""Tests for the redesigned three-tab floating HUD, custom vector controls, and persistent Board/Setup wiring."""

from __future__ import annotations

from pathlib import Path
import tomllib

from PySide6.QtCore import QCoreApplication, QObject

from chess_overlay import __version__
from chess_overlay.config import SCAN_INTERVAL_MAX, AppConfig
from chess_overlay.models import MonitorInfo
from chess_overlay.pipeline.controller import PipelineController
from chess_overlay.ui.main_window import HUD_WIDTH, MainWindow
from chess_overlay.ui.theme import DARK_STYLESHEET, LIGHT_STYLESHEET

from .conftest import STOCKFISH_PATH


def test_redesigned_hud_all_tabs_wiring_persistence_and_dimensions(qapp, tmp_path: Path):
    """Verify all 3 tabs, unified active tab state, new Board/Setup config fields, and compact dimensions."""
    assert DARK_STYLESHEET is LIGHT_STYLESHEET
    assert SCAN_INTERVAL_MAX == 1000

    cfg = AppConfig()
    cfg.engine.stockfish_path = str(STOCKFISH_PATH)

    class _StubEngine:
        engine_name = "Stockfish 19"
        def update_config(self, _c): pass
        def cancel_current(self): pass
        def close(self): pass

    class _StubCapturer:
        def list_monitors(self):
            return [MonitorInfo(0, 0, 0, 1920, 1080), MonitorInfo(1, 0, 0, 1920, 1080)]
        def close_thread(self): pass

    applied: list[tuple[AppConfig, bool]] = []
    resets: list[bool] = []

    class _StubCtrl(PipelineController):
        def __init__(self):
            QObject.__init__(self)
            self._paused = False
        @property
        def is_paused(self): return self._paused
        def start(self): pass
        def stop(self): pass
        def set_paused(self, p): self._paused = p
        def set_excluded_rects_provider(self, p): pass
        def enable_clear_ack(self, enabled=True): pass
        def notify_overlay_cleared(self): pass
        def set_selected_rank(self, rank): pass
        def request_force_rescan(self): pass
        def request_reset_board_lock(self): resets.append(True)
        def request_calibration(self): pass
        def request_clear_calibration(self): pass
        def mark_overlay_updated(self, settle_ms=75.0): pass
        def notify_overlay_settings_changed(self, settle_ms=320.0): pass
        def set_manual_region(self, r): pass
        def apply_config(self, c, reanalyze=False): applied.append((c, reanalyze))

    cfg_path = tmp_path / "hud_redesign.json"
    win = MainWindow(
        cfg,
        _StubCapturer(),  # type: ignore[arg-type]
        _StubCtrl(),  # type: ignore[arg-type]
        _StubEngine(),  # type: ignore[arg-type]
        config_path=cfg_path,
        enable_system_integrations=False,
    )
    win.show()
    QCoreApplication.processEvents()

    # 1. Exact dimensions, version badge visibility, & tab sync across all 3 tabs
    pyproject = tomllib.loads((Path(__file__).resolve().parent.parent / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["version"] == __version__
    assert not win.windowIcon().isNull()
    assert win.windowIcon().cacheKey() == qapp.windowIcon().cacheKey()
    assert win._version_badge.text() == f"v{__version__}"
    assert win._version_badge.isVisible() is True
    assert f"v{__version__}" in win.windowTitle()

    assert win.width() == HUD_WIDTH <= 300
    blitz_height = win.height()
    assert blitz_height == win.centralWidget().sizeHint().height()
    assert 400 <= blitz_height - win._tabs.height() <= 435

    # Version badge stays visible in Compact Mini Pill mode without overflowing 300px width
    win._apply_compact_mode(True, save=False)
    QCoreApplication.processEvents()
    assert win._version_badge.isVisible() is True
    assert win.width() == HUD_WIDTH <= 300
    assert win.height() == 44
    assert win._version_badge.geometry().right() < win._hide_btn.geometry().left()
    win._apply_compact_mode(False, save=False)
    QCoreApplication.processEvents()

    for idx in (0, 1, 2):
        win._tabs.setCurrentIndex(idx)
        QCoreApplication.processEvents()
        assert win._tab_buttons[idx].isChecked() is True
        assert sum(1 for b in win._tab_buttons if b.isChecked()) == 1

    # 2. Board tab controls: Orientation, Scan Frequency (1Hz -> 1000ms), Borders <-> Brackets, toggles
    win._tabs.setCurrentIndex(1)
    QCoreApplication.processEvents()

    def bounds(widget):
        assert widget.isVisible()
        rect = widget.rect().translated(widget.mapTo(win, widget.rect().topLeft()))
        assert win.rect().contains(rect)
        assert rect.height() >= widget.sizeHint().height()
        return rect

    rows = [
        (win._cb_board_borders, win._cb_focus_board),
        (win._cb_auto_flip, win._cb_continuous_scan),
        (win._cb_ignore_cursor, win._cb_coordinates),
        (win._cb_win,),
        (win._auto_label,),
    ]
    bottom = bounds(win._freq_slider).bottom()
    for row in rows:
        rects = [bounds(widget) for widget in row]
        assert min(r.top() for r in rects) - bottom - 1 >= 6
        if len(rects) == 2:
            assert rects[1].left() - rects[0].right() - 1 >= 12
        bottom = max(r.bottom() for r in rects)
    rescan, preview = bounds(win._rescan_btn), bounds(win._preview_ov_btn)
    assert min(rescan.top(), preview.top()) - bottom - 1 >= 6
    assert preview.left() - rescan.right() - 1 >= 10
    assert max(rescan.bottom(), preview.bottom()) < bounds(win._footer).top()

    win._orientation_combo.setCurrentIndex(win._orientation_combo.findData("black"))
    assert win._config.vision.orientation_mode == "black"
    assert win._config.vision.auto_flip_board is False
    assert win._cb_auto_flip.isChecked() is False

    win._cb_auto_flip.setChecked(True)
    assert win._config.vision.orientation_mode == "auto"
    assert win._orientation_combo.currentData() == "auto"

    win._freq_slider.setValue(1)
    assert win._config.vision.scan_interval_ms == 1000
    assert win._freq_val_lbl.text() == "1Hz"
    win._freq_slider.setValue(60)
    assert win._config.vision.scan_interval_ms == 16
    assert win._freq_val_lbl.text() == "60Hz"

    win._cb_board_borders.setChecked(False)
    assert win._config.overlay.show_corner_brackets is False
    assert win._cb_brackets.isChecked() is False
    win._cb_brackets.setChecked(True)
    assert win._config.overlay.show_corner_brackets is True
    assert win._cb_board_borders.isChecked() is True

    win._cb_focus_board.setChecked(False)
    win._cb_continuous_scan.setChecked(False)
    win._cb_ignore_cursor.setChecked(False)
    win._cb_coordinates.setChecked(False)
    assert win._config.vision.focus_detected_board is False
    assert win._config.vision.continuous_scanning is False
    assert win._config.vision.ignore_mouse_cursor is False
    assert win._config.overlay.show_coordinates is False

    # 3. Setup tab controls: Depth combo <-> hidden _depth_slider, Deep Analysis Mode, Startup/Audio/Tray/Auto-Save
    win._tabs.setCurrentIndex(2)
    win._depth_combo.setCurrentIndex(win._depth_combo.findData(20))
    assert win._config.engine.depth == 20
    assert win._depth_slider.value() == 20

    win._depth_slider.setValue(14)
    assert win._config.engine.depth == 14
    assert win._depth_combo.currentData() == 14

    win._cb_deep_mode.setChecked(True)
    assert win._config.engine.use_movetime is False
    win._cb_launch_startup.setChecked(True)
    win._cb_audio_notif.setChecked(True)
    win._cb_min_tray.setChecked(False)
    win._cb_auto_save.setChecked(True)

    # Persist & reload config round-trip
    win._persist_config()
    reloaded = AppConfig.load(cfg_path)
    assert reloaded.overlay.show_coordinates is False
    assert reloaded.vision.focus_detected_board is False
    assert reloaded.vision.continuous_scanning is False
    assert reloaded.vision.ignore_mouse_cursor is False
    assert reloaded.ui.launch_on_startup is True
    assert reloaded.ui.audio_notifications is True
    assert reloaded.ui.minimize_to_tray is False
    assert reloaded.ui.auto_save_studies is True
    assert reloaded.engine.depth == 14
    assert reloaded.engine.use_movetime is False

    # Deep adds exactly one row and switching back restores the original height.
    win._apply_speed_preset("deep")
    QCoreApplication.processEvents()
    second, third = win._line_cards[1:]
    assert third.isVisible()
    assert win.height() == blitz_height + third.y() - second.y()
    win._apply_speed_preset("blitz")
    QCoreApplication.processEvents()
    assert win.height() == blitz_height

    win.close()
