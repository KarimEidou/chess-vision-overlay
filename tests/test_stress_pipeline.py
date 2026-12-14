"""Deterministic controller interleavings with no desktop or input device."""

import threading
import time
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import chess
import numpy as np
import pytest
from mss.exception import ScreenShotError

from chess_overlay.autoplay import Autoplay
from chess_overlay.config import AppConfig
from chess_overlay.models import AnalysisResult, BoardDetection, BoardRect, EngineLine, MonitorInfo
from chess_overlay.pipeline import controller as pipeline

from .test_state_tracker import _board_to_classification


DET = BoardDetection(BoardRect(0, 0, 128, 128), 1.0, (200,) * 3, (65,) * 3)
RESULT = AnalysisResult(chess.STARTING_FEN, "w", True,
                        (EngineLine(1, ("e2e4",), ("e4",), 30, None, 12),), is_final=True)
BOARD = _board_to_classification(chess.Board())


@pytest.fixture
def ctl(qapp, monkeypatch):
    monkeypatch.setattr(pipeline, "_WINMM", None)
    monkeypatch.setattr(pipeline, "WindowsMouse", Mock())
    cap = SimpleNamespace(
        capture_region=lambda x, y, w, h: np.full((h, w, 3), 90, np.uint8),
        invalidate_cache=Mock(),
        close_thread=Mock(),
    )
    ctrl = pipeline.PipelineController(AppConfig(), cap, Mock(), Mock(), Mock())
    ctrl._detector.verify_locked_board.return_value = DET
    ctrl._classifier.classify_board.return_value = BOARD
    return ctrl


@pytest.mark.parametrize("destination_covered", [True, False])
def test_queued_knight_before_qt_paints_does_not_clear_arrows(ctl, destination_covered):
    from chess_overlay.vision.piece_classifier import PieceClassifier
    from .conftest import MODEL_PATH, render_board_bgr
    from .test_pipeline_and_ui import _MockCapturer
    from .test_zero_flicker_overlay import _tint_square_bgr

    light, dark = (238, 238, 210), (118, 150, 86)
    det = BoardDetection(BoardRect(24, 24, 512, 512), 1.0, light, dark)
    last_move = [(6, 4), (4, 4)]
    board = chess.Board()
    ctl._tracker.update(_board_to_classification(board), force_commit=True)
    board.push_uci("e2e4")
    clean = render_board_bgr(board.fen(), 512, light_rgb=light, dark_rgb=dark, highlights=last_move)
    ctl._detector.verify_locked_board.return_value = det
    ctl._classifier = PieceClassifier(MODEL_PATH, num_threads=1)
    ctl._last_clean_board_bgr = clean
    ctl._last_clean_thumb = pipeline._to_thumb_128(clean)
    ctl._last_clean_cls = ctl._classifier.classify_board(clean)
    current = ctl._tracker.update(ctl._last_clean_cls, last_move, force_commit=True)
    assert current is not None and current.turn == "b"

    board.turn = chess.WHITE
    board.push_uci("g1f3")
    queued = render_board_bgr(board.fen(), 512, light_rgb=light, dark_rgb=dark, highlights=last_move)
    for row, col in [(7, 6), (5, 5)]:
        _tint_square_bgr(queued, row, col, (50., 42., 244.), 0.55)
    ctl._capturer = _MockCapturer(np.pad(queued, ((24, 24), (24, 24), (0, 0))))
    ctl.enable_clear_ack(True)
    ctl._mode, ctl._locked_det = "WATCHING_LOCKED", det
    ctl._overlay_touch_mask[1, 4] = True
    ctl._overlay_touch_mask[5, 5] = destination_covered
    ctl._live_verify_active = True
    ctl._begin_clean_scan = Mock()
    ctl._step_live_verify(60.0, pre_settled=True)
    ctl._begin_clean_scan.assert_not_called()
    assert ctl._tracker.current_state.fen == current.fen
    assert ctl._mode == "WATCHING_LOCKED" and not ctl._live_verify_active


def test_stop_retains_timed_out_worker_and_avoids_self_join(ctl, monkeypatch):
    worker = ctl._worker = Mock()
    worker.is_alive.return_value = True
    ctl.stop()
    with monkeypatch.context() as patch:
        factory = Mock()
        patch.setattr(threading, "Thread", factory)
        ctl.start()
        factory.assert_not_called()
    assert ctl._worker is worker and ctl._stop_event.is_set()
    ctl._worker = threading.current_thread()
    ctl.stop()


@pytest.mark.parametrize("action", ["reset", "region", "rescan", "restart"])
def test_queued_changes_reject_late_engine_results(ctl, action, monkeypatch):
    emitted = []
    ctl.analysis_updated.connect(emitted.append)
    ctl._trigger_engine_for_state(RESULT)
    callback = ctl._engine.analyze_async.call_args.args[2]
    if action == "reset":
        ctl.request_reset_board_lock()
    elif action == "region":
        ctl.set_manual_region([0, 0, 400, 400])
    elif action == "rescan":
        ctl.request_force_rescan()
    else:
        ctl.stop()
        monkeypatch.setattr(ctl, "_loop", lambda: None)
        ctl.start()
        ctl._worker.join(timeout=1)
    callback(RESULT)
    assert emitted == [] and not ctl._analysis_cache


def test_queued_analysis_is_discarded_if_scan_begins_before_ui_delivery(ctl, qapp):
    ctl._mode = "WATCHING_LOCKED"
    emitted = []
    ctl.analysis_updated.connect(emitted.append)
    ctl._trigger_engine_for_state(RESULT)
    callback = ctl._engine.analyze_async.call_args.args[2]
    worker = threading.Thread(target=callback, args=(RESULT,))
    worker.start()
    worker.join(timeout=2)
    assert ctl._last_analysis is RESULT
    ctl._begin_clean_scan()
    qapp.processEvents()
    assert not emitted


def test_new_region_survives_queued_settings(ctl):
    cfg = AppConfig()
    cfg.vision.scan_interval_ms = 100
    ctl.apply_config(cfg)
    region = [-300, 50, 240, 240]
    ctl.set_manual_region(region)
    region[0] = 0
    ctl._apply_pending_config_on_worker(*ctl._pending_config)
    assert ctl._config.vision.manual_region == [-300, 50, 240, 240]
    assert ctl._config.vision.scan_interval_ms == 100


@pytest.mark.parametrize("stage", ["detect", "classify"])
def test_board_reset_during_slow_work_discards_inflight_scan(ctl, stage):
    boards, states = [], []
    ctl.board_detected.connect(boards.append)
    ctl.state_updated.connect(lambda state, det: states.append(state))
    if stage == "detect":
        ctl._capturer.capture_monitor = lambda i: (None, MonitorInfo(i, 0, 0, 128, 128))
        ctl._detector.detect.side_effect = lambda *a, **kw: ctl.request_reset_board_lock() or DET
    else:
        ctl._mode, ctl._locked_det, ctl._pending_force_commit = "SCANNING_CLEAN", DET, True
        ctl._classifier.classify_board.side_effect = lambda image: ctl.request_reset_board_lock() or BOARD
    ctl._step_once(60)
    assert not boards and not states
    assert ctl._tracker.current_state is None
    ctl._engine.analyze_async.assert_not_called()


def test_live_verification_releases_sustained_uniform_board(ctl):
    ctl._mode, ctl._locked_det = "WATCHING_LOCKED", DET
    ctl._tracker.update(BOARD)
    ctl._live_verify_active, ctl._last_clean_cls = True, BOARD
    for _ in range(18):
        ctl._step_once(60)
    assert ctl.locked_detection is None


def test_stability_count_excludes_cached_dxgi_slide(ctl, monkeypatch):
    ctl._mode, ctl._locked_det = "SCANNING_CLEAN", DET
    ctl._config.vision.stability_frames = ctl._tracker.stability_frames = 2
    ctl._capturer.active_backend, ctl._capturer.frame_seq = "dxgi", 7
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(pipeline.time, "perf_counter", clock)
    ctl._step_once(60)
    clock.return_value += 0.035
    ctl._step_once(60)
    assert ctl._tracker.current_state is None
    ctl._capturer.frame_seq += 1
    for _ in range(2):
        clock.return_value += 0.035
        ctl._step_once(60)
    assert ctl._tracker.current_state.fen == chess.STARTING_FEN


def test_late_highlight_confirms_same_turn_without_restarting_analysis(ctl, monkeypatch):
    board = chess.Board()
    for move in ("e2e4", "e7e5", "g1f3", "b8c6"):
        board.push_uci(move)
    original = ctl._tracker.update(_board_to_classification(board))
    assert not original.turn_confirmed
    ctl._mode, ctl._locked_det = "WATCHING_LOCKED", DET
    ctl._state_committed_at = time.perf_counter() - 1
    pixels = np.zeros((128, 128, 3), np.uint8)
    pixels[:64] = 180
    ctl._composite_ref = pixels
    ctl._capturer.capture_region = lambda *bounds: pixels
    emitted = []
    ctl.state_updated.connect(lambda state, det: emitted.append(state))
    pairs = [pipeline.uci_to_grid_coords(move, True) for move in ("a3b3", "b8c6")]
    monkeypatch.setattr(pipeline, "detect_highlight_layers", Mock(side_effect=[(p, ()) for p in pairs]))
    ctl._step_once(60)
    assert not emitted
    ctl._turn_hl_last_attempt_at -= 1
    ctl._step_once(60)
    assert len(emitted) == 1 and emitted[0].turn_confirmed and emitted[0].fen == original.fen
    ctl._engine.analyze_async.assert_not_called()


@pytest.mark.parametrize("mode, hint", [("auto", None), ("black", False), ("white", True)])
def test_calibration_uses_fresh_frame_and_explicit_orientation_only(ctl, mode, hint):
    ctl._locked_det = DET
    ctl._tracker.update(BOARD)
    ctl._config.vision.orientation_mode = mode
    ctl._capture_exclusion_requested = ctl._capture_exclusion_verified = True
    ctl._capturer.capture_region = Mock(return_value=np.zeros((128, 128, 3), np.uint8))
    ctl._handle_calibration()
    ctl._capturer.invalidate_cache.assert_called_once()
    assert ctl._classifier.calibrate_from_starting_board.call_args.kwargs["white_at_bottom"] is hint


def test_pending_manual_turn_prevents_autoplay(ctl):
    cfg = AppConfig()
    cfg.vision.turn_mode = "b"
    ctl.apply_config(cfg)
    ctl.toggle_autoplay()
    assert ctl._autoplay is None


def test_old_session_cannot_cancel_replacement(ctl):
    old = Autoplay(Mock())
    old.mouse.cancelled.return_value = True
    current = ctl._autoplay = Autoplay(Mock())
    assert ctl._board_interrupted(old)
    assert ctl._autoplay is current


def test_draw_card_requires_visible_heading(ctl):
    board = chess.Board("7k/4Q3/6K1/8/8/8/8/8 w - - 0 1")
    move = board.parse_uci("e7f7")
    state = ctl._tracker.update(_board_to_classification(board))
    session = ctl._autoplay = Autoplay(Mock(), DET.rect, state)
    session.pending = (move, [])
    board.push(move)
    assert board.is_stalemate()
    session.finish_candidate = board
    image = np.zeros((200, 200, 3), np.uint8)
    image[113:123, 67:133] = (210, 120, 90)
    ctl._capturer.capture_region = lambda *a: image
    ctl._classifier.classify_board.return_value = _board_to_classification(board)
    assert not ctl._finish_visible_game(session)
    image[58:78, 61:139] = 62
    image[64:67, 84:94] = 230
    assert ctl._finish_visible_game(session)


@pytest.mark.parametrize("failure", ["focus", "confidence", "cache", None])
def test_autoplay_rechecks_before_sending_input(ctl, failure):
    mouse = Mock()
    mouse.busy.return_value = mouse.cancelled.return_value = False
    mouse.focused.side_effect = lambda points: failure != "focus" or len(points) < 9
    ctl._autoplay = Autoplay(mouse)
    ctl._mode, ctl._locked_det = "WATCHING_LOCKED", DET
    ctl._tracker.update(BOARD)
    ctl._last_analysis = RESULT
    if failure == "confidence":
        ctl._classifier.classify_board.return_value = replace(BOARD, min_confidence=float("nan"))
    if failure == "cache":
        ctl._capturer.active_backend = "dxgi"
        ctl._capturer.last_frame_is_new = False
        with pytest.raises(RuntimeError, match="fresh"):
            ctl._check_autoplay()
    else:
        ctl._check_autoplay()
    if failure is None:
        mouse.play.assert_called_once()
        assert ctl._capturer.invalidate_cache.call_count == 2
    else:
        mouse.play.assert_not_called()


def test_same_position_rescan_preserves_alternative_search(ctl):
    ctl._trigger_engine_for_state(RESULT)
    ctl._engine.analyze_async.call_args.args[2](RESULT)
    ctl._autoplay = Autoplay(Mock())
    ctl._autoplay.play_for_win = True
    ctl._autoplay.widened_fen = RESULT.fen
    ctl._trigger_engine_for_state(RESULT, force=True, widen=True)
    ctl._scan_epoch += 1
    ctl._trigger_engine_for_state(RESULT)
    assert ctl._engine.analyze_async.call_count == 3
    assert ctl._engine.analyze_async.call_args.kwargs["min_lines"] == 3


@pytest.mark.parametrize("stage", ["invalidate", "capture"])
def test_capture_failure_disarms_and_returns_to_search(ctl, stage):
    ctl._mode, ctl._locked_det = "WATCHING_LOCKED", DET
    ctl._autoplay = Autoplay(Mock())
    ctl._autoplay.mouse.cancelled.return_value = False
    if stage == "invalidate":
        ctl._need_cache_invalidate = True
        ctl._capturer.invalidate_cache.side_effect = [RuntimeError("cache failed"), None]
    else:
        ctl._capturer.capture_region = Mock(side_effect=ScreenShotError("desktop unavailable"))
    statuses = []
    ctl.telemetry_updated.connect(lambda report: statuses.append(report.status))
    # Exit as soon as the controller releases the old board and searches again.
    ctl._step_searching = Mock(side_effect=lambda fps: ctl._stop_event.set())
    def skip_wait(*args, **kwargs):
        ctl._dwm_flush_until = 0
        if ctl._stop_event.wait.call_count > 5:
            ctl._stop_event.set()

    ctl._stop_event.wait = Mock(side_effect=skip_wait)
    ctl._loop()
    assert ctl._autoplay is None and ctl.locked_detection is None
    assert statuses == (["Error"] if stage == "invalidate" else ["Waiting for Desktop"])
    ctl._step_searching.assert_called_once()
