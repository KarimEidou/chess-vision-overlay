"""Exercise the Qt event paths without registering shortcuts or sending real input."""

import ctypes
from dataclasses import replace
from unittest.mock import Mock

import chess
import numpy as np
import pytest

from chess_overlay.config import AppConfig
from chess_overlay.models import AnalysisResult, BoardDetection, BoardRect, EngineLine, RecognizedState
from chess_overlay.pipeline.controller import PipelineController
from chess_overlay.ui import hotkeys, overlay_window
from chess_overlay.ui.main_window import MainWindow


@pytest.fixture
def hud(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(overlay_window, "_USER32", None)
    monkeypatch.setattr(overlay_window, "_GET_WIN_LONG_PTR", None)
    cfg = AppConfig()
    capturer = Mock(supports_capture_exclusion=False)
    capturer.list_monitors.return_value = []
    engine = Mock(engine_name="Test engine")
    controller = PipelineController(cfg, capturer, Mock(), Mock(), engine)
    win = MainWindow(cfg, capturer, controller, engine, config_path=tmp_path / "settings.json",
                     enable_system_integrations=False)
    win.show()
    try:
        yield win
    finally:
        win.close()


DETECTION = BoardDetection(BoardRect(80, 80, 320, 320), 1, (255,) * 3, (0,) * 3)
STATE = RecognizedState(chess.STARTING_FEN, ((".",) * 8,) * 8, ((1.0,) * 8,) * 8, 1, 1, True, "w")
RESULT = AnalysisResult(STATE.fen, "w", True, (EngineLine(1, ("e2e4",), ("e4",), 32, None, 12),))


def test_preview_cannot_resurrect_old_arrows_after_board_loss(hud):
    ctl = hud._controller
    ctl.state_updated.emit(STATE, DETECTION)
    ctl.analysis_updated.emit(RESULT)
    hud._preview_ov_btn.setChecked(True)
    ctl.board_detected.emit(None)
    ctl.board_detected.emit(DETECTION)
    assert not ctl.is_paused and not hud._preview_active
    assert hud.overlay.board_interior_signature() == ("blank",)


def test_preview_discards_old_orientation_and_locks_detected_side(hud):
    ctl = hud._controller
    ctl.state_updated.emit(STATE, DETECTION)
    ctl.analysis_updated.emit(RESULT)
    hud._preview_ov_btn.setChecked(True)
    ctl.state_updated.emit(replace(STATE, white_at_bottom=False), DETECTION)
    ctl.analysis_updated.emit(RESULT)  # late white-side callback
    hud._preview_ov_btn.setChecked(False)
    assert hud.overlay.board_interior_signature() == ("blank",)
    hud._cb_auto_flip.setChecked(False)
    assert hud._config.vision.orientation_mode == "black"


def test_late_analysis_and_arrows_are_rejected_together(hud):
    ctl = hud._controller
    ctl.state_updated.emit(STATE, DETECTION)
    ctl.analysis_updated.emit(RESULT)
    board = chess.Board()
    board.push_uci("e2e4")
    ctl.state_updated.emit(replace(STATE, fen=board.fen(), turn="b"), DETECTION)
    for _ in range(50):
        ctl.analysis_updated.emit(RESULT)
    assert hud._hero_move_lbl.text() == "Analyzing"
    assert hud.overlay.board_interior_signature() == ("blank",)
    assert ctl._overlay_alpha_u8 is None


def test_preview_restores_matching_analysis_in_both_views(hud):
    ctl = hud._controller
    ctl.state_updated.emit(STATE, DETECTION)
    hud._preview_ov_btn.setChecked(True)
    ctl.analysis_updated.emit(RESULT)
    hud._preview_ov_btn.setChecked(False)
    assert hud.overlay._analysis == RESULT
    assert hud._hero_move_lbl.text() == "e4"


def test_minimize_without_system_tray_stays_reachable(hud, qapp):
    hud._cb_global_hotkeys.setChecked(False)
    hud._hide_btn.click()
    qapp.processEvents()
    assert hud.isMinimized()
    hud.toggle_hud_visibility()
    assert hud.isVisible() and not hud.isMinimized()


@pytest.mark.skipif(hotkeys.sys.platform != "win32", reason="Win32 MSG structures")
def test_hotkeys_accept_only_registered_messages_for_own_sink(qapp, monkeypatch):
    user32 = Mock()
    monkeypatch.setattr(hotkeys, "_USER32", user32)
    manager = hotkeys.GlobalHotkeyManager(Mock())
    sent = []
    manager.toggle_autoplay.connect(lambda: sent.append("auto"))
    msg = hotkeys.wintypes.MSG()
    msg.message = hotkeys.WM_HOTKEY
    msg.wParam = hotkeys.HOTKEY_AUTOPLAY
    msg.lParam = (ord("A") << 16) | hotkeys.MOD_ALT

    def deliver(hwnd):
        msg.hWnd = hwnd
        return manager._filter.nativeEventFilter(b"windows_generic_MSG", ctypes.addressof(msg))[0]

    try:
        for i in range(24):
            manager.register_all(autoplay=bool(i % 2))
            sink = manager.sink_hwnd
            assert sink
            assert not deliver(sink + 1)
            assert deliver(sink) == bool(i % 2)
            manager.unregister_all()
            assert not deliver(sink)
        assert sent == ["auto"] * 12
        assert user32.RegisterHotKey.call_count == user32.UnregisterHotKey.call_count
    finally:
        manager.unregister_all()


def test_overlay_snapshot_matches_premultiplied_layer_across_rapid_changes(hud):
    overlay = hud.overlay
    overlay.set_board_detection(DETECTION)
    for i in range(24):
        cfg = hud._config.overlay
        cfg.arrow_style = ("glow", "flat", "classic")[i % 3]
        cfg.opacity = (0.25, 0.7, 0.9, 1.0)[i % 4]
        overlay.update_config(cfg)
        overlay.set_analysis(replace(RESULT, white_at_bottom=bool(i % 2)))
        snap = overlay.render_board_interior_overlay()
        assert snap is overlay.render_board_interior_overlay()
        alpha, bgr, touched = snap
        img = overlay._cached_paint_layer_img
        pm = np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.width(), 4)
        a = pm[:, :, 3].astype(np.float32)
        expected_alpha = np.rint(a * (cfg.opacity * overlay_window.BOARD_INTERIOR_MAX_ALPHA))
        np.testing.assert_array_equal(alpha, expected_alpha)
        # Reapplying alpha must recover the Qt layer within one channel level.
        restored = np.rint(bgr * (a[:, :, None] / 255))
        assert np.abs(restored - pm[:, :, :3]).max() <= 1
        start, end = ((6, 4), (4, 4)) if i % 2 else ((1, 3), (3, 3))
        assert touched[start] and touched[end]
