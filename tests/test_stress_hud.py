"""Offscreen HUD transitions with synthetic controller events and no OS input."""

import ctypes
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from unittest.mock import Mock

import pytest
from PySide6.QtCore import QPointF, Qt

from chess_overlay.models import PipelineTelemetry
from chess_overlay.pipeline import controller
from chess_overlay.ui import hotkeys, main_window
from chess_overlay.ui.widgets import CoralSlider
from .test_ui_stress import DETECTION, RESULT, STATE, hud as hud


def _queue_from_worker(callback):
    with ThreadPoolExecutor(max_workers=1) as worker:
        worker.submit(callback).result(timeout=5)


def test_scan_frequency_label_matches_the_saved_interval(hud):
    for requested in range(1, 61):
        hud._freq_slider.setValue(requested)
        interval = hud._config.vision.scan_interval_ms
        assert interval == main_window._hz_to_interval_ms(requested)
        assert hud._freq_val_lbl.text() == f"{main_window._interval_ms_to_hz(interval)}Hz"


def test_closed_hud_ignores_pending_worker_events(hud, qapp):
    ctl = hud._controller
    hud._show_autoplay(False, "Paused")

    def publish():
        ctl.state_updated.emit(STATE, DETECTION)
        ctl.analysis_updated.emit(RESULT)

    _queue_from_worker(publish)
    hud.close()
    qapp.processEvents()
    assert not hud.overlay.isVisible()
    assert not hud._auto_notice.isActive()
    assert not ctl._use_clear_ack and ctl._excluded_rects_provider is None


def test_stop_shortcut_cannot_restart_autoplay_while_worker_stop_is_queued(hud, qapp, monkeypatch):
    mouse = Mock()
    monkeypatch.setattr(controller, "WindowsMouse", mouse)
    ctl = hud._controller
    ctl.state_updated.emit(STATE, DETECTION)
    ctl.analysis_updated.emit(RESULT)
    hud._toggle_autoplay()
    assert hud._auto_active and ctl._autoplay is not None
    assert ctl._overlay_alpha_u8 is None
    _queue_from_worker(lambda: ctl.disable_autoplay("Board lost"))
    assert hud._auto_active and ctl._autoplay is None
    hud._toggle_autoplay()
    qapp.processEvents()
    assert not hud._auto_active and ctl._autoplay is None
    assert ctl._overlay_alpha_u8 is not None
    mouse.assert_called_once()


def test_board_loss_and_errors_replace_locked_status(hud):
    ctl = hud._controller
    ctl.state_updated.emit(STATE, DETECTION)
    ctl.analysis_updated.emit(RESULT)
    ctl.telemetry_updated.emit(PipelineTelemetry(status="Locked • Ready"))
    ctl.state_updated.emit(replace(STATE, white_at_bottom=False), DETECTION)
    assert hud.eval_bar._score_text == "—"
    ctl.board_detected.emit(None)
    assert "Locked" not in hud._foot_status_lbl.text()
    assert not hud._hero_turn_lbl.toolTip() and not hud._confidence_lbl.toolTip()
    ctl.telemetry_updated.emit(PipelineTelemetry(status="Error", error="Capture failed"))
    assert hud._foot_status_lbl.toolTip() == "Capture failed"
    ctl.telemetry_updated.emit(PipelineTelemetry(status="Waiting for Desktop"))
    assert not hud._foot_status_lbl.toolTip()
    assert hud._foot_perf_lbl.text().startswith("0Hz")


def test_board_loss_cancels_preview_without_unpausing(hud):
    ctl = hud._controller
    black = replace(STATE, white_at_bottom=False)
    ctl.state_updated.emit(black, DETECTION)
    hud._on_pause_clicked()
    hud._preview_ov_btn.setChecked(True)
    assert not hud.overlay._analysis.white_at_bottom
    ctl.board_detected.emit(None)
    ctl.state_updated.emit(STATE, DETECTION)
    ctl.analysis_updated.emit(RESULT)
    assert ctl.is_paused and hud.overlay._paused_blank
    assert hud.overlay.board_interior_signature() == ("blank",)


def test_pause_settings_and_resume_keep_capture_snapshot_in_sync(hud):
    ctl = hud._controller
    ctl.state_updated.emit(STATE, DETECTION)
    ctl.analysis_updated.emit(RESULT)
    assert ctl._overlay_alpha_u8 is not None
    hud._on_pause_clicked()
    assert ctl._overlay_alpha_u8 is None
    hud._toggle_overlay_shortcut()
    hud._toggle_overlay_shortcut()
    hud._on_pause_clicked()
    assert ctl._overlay_alpha_u8 is not None


@pytest.mark.parametrize("commit", [True, False])
def test_region_selection_cannot_resume_early_or_lose_previous_pause_state(hud, monkeypatch, commit):
    begin = Mock()
    monkeypatch.setattr(hud.region_selector, "begin_selection", begin)
    ctl = hud._controller
    toggle = Mock()
    monkeypatch.setattr(ctl, "toggle_autoplay", toggle)
    for paused in (False, True):
        ctl.state_updated.emit(STATE, DETECTION)
        ctl.analysis_updated.emit(RESULT)
        if paused:
            hud._on_pause_clicked()
        hud._on_begin_region_select()
        hud._on_begin_region_select()
        hud._on_pause_clicked()  # Simulate a tray shortcut while the selector owns the pause.
        hud._toggle_autoplay()
        assert ctl.is_paused and hud.overlay._paused_blank
        if commit:
            hud.region_selector.region_selected.emit([40, 40, 320, 320])
            ctl.analysis_updated.emit(RESULT)
            assert hud._current_analysis is None
            assert hud.overlay.board_interior_signature() == ("blank",)
        else:
            hud.region_selector.cancelled.emit()
            assert hud._current_analysis == RESULT
        assert ctl.is_paused == hud.overlay._paused_blank == paused
    assert begin.call_count == 2
    toggle.assert_not_called()


def test_selector_failure_preserves_missing_monitor_and_recovers_scanning(hud, monkeypatch):
    hud._config.vision.monitor_index = 7
    hud._loading_ui = True
    hud._populate_monitors()
    hud._sync_ui_from_config()
    hud._loading_ui = False
    combo = hud._monitor_combo
    assert combo.currentData() == 7
    monkeypatch.setattr(hud.region_selector, "begin_selection", Mock(side_effect=RuntimeError("display lost")))
    combo.setCurrentIndex(combo.findData("manual"))
    assert not hud._controller.is_paused and not hud.overlay._paused_blank
    assert combo.currentData() == 7
    combo.setCurrentIndex(combo.findData(0))
    assert hud._config.vision.monitor_index == 0


def test_disabling_hotkeys_updates_status_immediately(hud):
    manager = Mock()
    manager.register_all.return_value = ["Alt+A"]
    hud._hotkeys = manager
    hud._register_shortcuts(manager)
    assert "Alt+A start" in hud._foot_perf_lbl.text()
    hud._cb_global_hotkeys.setChecked(False)
    assert "Keys off" in hud._foot_perf_lbl.text()
    manager.unregister_all.assert_called_once()


def test_visible_move_survives_hiding_during_debounce(hud):
    hud.move(68, 43)
    hud.hide()
    hud.move(-32000, -32000)
    hud._persist_config()
    assert (hud._config.ui.window_x, hud._config.ui.window_y) == (68, 43)


def test_browse_uses_new_engine_and_preset_cancels_pending_depth(hud, monkeypatch, tmp_path):
    path = tmp_path / "NewEngine.exe"
    path.touch()
    monkeypatch.setattr(main_window.QFileDialog, "getOpenFileName", lambda *args: (str(path), ""))
    hud._on_browse_stockfish()
    assert hud._engine_combo.currentData() == str(path)
    assert "NewEngine" in hud._engine_combo.currentText()
    hud._engine.engine_name = "New engine v2"
    hud._controller.state_updated.emit(STATE, DETECTION)
    hud._controller.analysis_updated.emit(RESULT)
    assert "New engine v2" in hud._engine_combo.currentText()
    hud._depth_slider.setValue(20)
    assert hud._engine_apply_timer.isActive()
    hud._apply_speed_preset("bullet")
    assert not hud._engine_apply_timer.isActive()


@pytest.mark.skipif(hotkeys.sys.platform != "win32", reason="Win32 hotkeys")
def test_missing_sink_never_registers_thread_hotkeys(qapp, monkeypatch):
    user32 = Mock()
    monkeypatch.setattr(hotkeys, "_USER32", user32)
    manager = hotkeys.GlobalHotkeyManager(Mock())
    monkeypatch.setattr(manager, "_ensure_sink_hwnd", lambda: None)
    assert manager.register_all(autoplay=True) == []
    user32.RegisterHotKey.assert_not_called()
    assert not manager._installed
    assert not manager._dispatch(None, hotkeys.HOTKEY_AUTOPLAY)


@pytest.mark.skipif(hotkeys.sys.platform != "win32", reason="Win32 hotkeys")
def test_hotkey_sink_cannot_be_removed_from_another_thread(qapp, monkeypatch):
    user32 = Mock()
    monkeypatch.setattr(hotkeys, "_USER32", user32)
    manager = hotkeys.GlobalHotkeyManager(Mock())
    try:
        manager.register_all()
        sink = manager.sink_hwnd
        assert sink
        with pytest.raises(RuntimeError, match="Qt thread"):
            _queue_from_worker(manager.unregister_all)
        assert manager.sink_hwnd == sink
        user32.UnregisterHotKey.assert_not_called()
    finally:
        manager.unregister_all()


@pytest.mark.skipif(hotkeys.sys.platform != "win32", reason="Win32 hotkeys")
def test_hotkey_rejects_mismatched_keys_and_modifiers(qapp, monkeypatch):
    monkeypatch.setattr(hotkeys, "_USER32", Mock())
    manager = hotkeys.GlobalHotkeyManager(Mock())
    action = Mock()
    manager.toggle_autoplay.connect(action)
    try:
        manager.register_all(autoplay=True)
        msg = hotkeys.wintypes.MSG()
        msg.hWnd = manager.sink_hwnd
        msg.message = hotkeys.WM_HOTKEY
        msg.wParam = hotkeys.HOTKEY_AUTOPLAY
        for key, mods in (("R", hotkeys.MOD_ALT), ("A", 0), ("A", hotkeys.MOD_ALT | 2)):
            msg.lParam = (ord(key) << 16) | mods
            assert not manager._filter.nativeEventFilter(b"windows_generic_MSG", ctypes.addressof(msg))[0]
        action.assert_not_called()
    finally:
        manager.unregister_all()


@pytest.mark.parametrize("tracking", [True, False])
def test_slider_commits_release_even_without_a_move_event(qapp, tracking):
    slider = CoralSlider()
    slider.resize(150, 20)
    slider.setRange(1, 60)
    slider.setTracking(tracking)
    event = Mock()
    event.button.return_value = Qt.MouseButton.LeftButton
    event.position.return_value = QPointF(75, 10)
    slider.mousePressEvent(event)
    assert slider.isSliderDown()
    assert slider.sliderPosition() == 30 and slider.value() == (30 if tracking else 1)
    event.position.return_value = QPointF(149, 10)
    slider.mouseReleaseEvent(event)
    assert not slider.isSliderDown()
    assert slider.value() == 60
