"""Comprehensive regression suite covering every defect uncovered by the independent audit."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import chess
import cv2
import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication, QObject

from chess_overlay.capture.screen_capture import DisplayMapping, ScreenCoordinateMapper
from chess_overlay.config import AppConfig, EngineConfig, OverlayConfig, VisionConfig
from chess_overlay.engine.stockfish_engine import StockfishEngine
from chess_overlay.models import (
    AnalysisResult,
    BoardDetection,
    BoardRect,
    EngineLine,
    MonitorInfo,
    PieceClassification,
    RecognizedState,
)
from chess_overlay.pipeline.controller import PipelineController
from chess_overlay.ui.main_window import MainWindow
from chess_overlay.ui.overlay_window import OverlayWindow, _apply_win32_click_through
from chess_overlay.vision.board_detector import BoardDetector
from chess_overlay.vision.piece_classifier import PieceClassifier, _compute_patch_descriptor
from chess_overlay.vision.state_tracker import StateTracker, grid_to_placement_fen

from .conftest import MODEL_PATH, PROJ_ROOT, STOCKFISH_PATH, embed_board_in_desktop, render_board_bgr
from .test_state_tracker import _board_to_classification


# ------------------------------------------------------------------ C1
def test_c1_detector_ignores_excluded_main_window_miniboard(qapp, tmp_path: Path):
    """BoardDetector must NEVER lock onto MainWindow's MiniBoardWidget when excluded_rects is passed."""
    cfg = AppConfig(engine=EngineConfig(stockfish_path=str(STOCKFISH_PATH), depth=8))

    class _StubEngine:
        engine_name = "Stockfish 19"
        def update_config(self, _c): pass
        def cancel_current(self): pass
        def close(self): pass

    class _StubCapturer:
        def list_monitors(self):
            return [MonitorInfo(0, 0, 0, 1920, 1080)]
        def close_thread(self): pass

    class _StubController(PipelineController):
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
        def request_reset_board_lock(self): pass
        def request_calibration(self): pass
        def request_clear_calibration(self): pass
        def mark_overlay_updated(self, settle_ms=110.0): pass
        def notify_overlay_settings_changed(self, settle_ms=380.0): pass
        def set_manual_region(self, r): pass
        def apply_config(self, c, reanalyze=False): pass

    win = MainWindow(
        cfg,
        _StubCapturer(),  # type: ignore[arg-type]
        _StubController(),  # type: ignore[arg-type]
        _StubEngine(),  # type: ignore[arg-type]
        config_path=tmp_path / "cfg.json",
        enable_system_integrations=False,
    )
    # Switch to Board tab so MiniBoardWidget is visibly rendered inside HUD when verifying C1 exclusion
    win._tabs.setCurrentIndex(1)
    win.show()
    QCoreApplication.processEvents()
    pix = win.grab()
    qimg = pix.toImage()
    w_img = qimg.convertToFormat(qimg.Format.Format_RGBA8888)
    win_rgba = np.frombuffer(w_img.constBits(), dtype=np.uint8).reshape((w_img.height(), w_img.width(), 4)).copy()
    win_bgr = cv2.cvtColor(win_rgba, cv2.COLOR_RGBA2BGR)
    win.close()

    # Composite MainWindow at (860, 160) onto a 1920x1080 desktop next to a smaller 300px real board at (120, 200)
    real_board = render_board_bgr(chess.STARTING_FEN, board_px=300, style="cburnett")
    desktop = embed_board_in_desktop(real_board, screen_w=1920, screen_h=1080, board_x=120, board_y=200)
    wx, wy = 860, 160
    wh, ww = win_bgr.shape[:2]
    desktop[wy : wy + wh, wx : wx + ww] = win_bgr

    det = BoardDetector(min_board_px=160).detect(
        desktop, excluded_rects=[(float(wx), float(wy), float(ww), float(wh))]
    )
    assert det is not None, "Failed to detect real 300px board when MainWindow is excluded"
    assert abs(det.rect.left - 120) <= 3.5, f"Wrong board detected at left={det.rect.left}"
    assert abs(det.rect.top - 200) <= 3.5
    assert abs(det.rect.width - 300) <= 4.5

    # And with NO real board on desktop (only MainWindow), must return None!
    empty_desk = np.full((1080, 1920, 3), 24, dtype=np.uint8)
    empty_desk[wy : wy + wh, wx : wx + ww] = win_bgr
    assert (
        BoardDetector(min_board_px=160).detect(
            empty_desk, excluded_rects=[(float(wx), float(wy), float(ww), float(wh))]
        )
        is None
    )


# ------------------------------------------------------------------ C2, H1, M1, M10
@pytest.mark.parametrize(
    "screen_w,screen_h,board_px",
    [
        (2560, 1440, 200),
        (2560, 1440, 280),
        (2560, 1440, 400),
        (2560, 1440, 480),
        (2560, 1440, 640),
        (2560, 1440, 800),
        (3840, 2160, 280),
        (3840, 2160, 360),
        (3840, 2160, 480),
        (3840, 2160, 640),
        (3840, 2160, 800),
        (1920, 1080, 160),
        (1920, 1080, 200),
    ],
)
def test_c2_h1_board_detector_1440p_4k_and_small_boards(qapp, screen_w, screen_h, board_px):
    board_img = render_board_bgr(chess.STARTING_FEN, board_px=board_px, style="cburnett")
    desktop = embed_board_in_desktop(board_img, screen_w=screen_w, screen_h=screen_h, board_x=300, board_y=120)
    det = BoardDetector(min_board_px=160).detect(desktop)
    assert det is not None, f"Missed {board_px}px board on {screen_w}x{screen_h}"
    assert abs(det.rect.left - 300) <= 3.5
    assert abs(det.rect.top - 120) <= 3.5
    assert abs(det.rect.width - board_px) <= 4.5


def test_m1_tightly_cropped_zero_margin_board(qapp):
    board_img = render_board_bgr(chess.STARTING_FEN, board_px=512, style="cburnett")
    det = BoardDetector(min_board_px=160).detect(board_img)
    assert det is not None, "Failed on 0px-margin tightly cropped board"
    assert abs(det.rect.left) <= 3.0 and abs(det.rect.top) <= 3.0
    assert abs(det.rect.width - 512) <= 4.0


def test_m10_low_contrast_dark_theme(qapp):
    board_img = render_board_bgr(
        chess.STARTING_FEN,
        board_px=560,
        style="cburnett",
        light_rgb=(72, 76, 84),
        dark_rgb=(54, 58, 66),
    )
    desktop = embed_board_in_desktop(board_img, screen_w=1920, screen_h=1080, board_x=360, board_y=160)
    det = BoardDetector(min_board_px=160).detect(desktop)
    assert det is not None, "Failed on low-contrast dark slate board"
    assert abs(det.rect.left - 360) <= 3.5 and abs(det.rect.width - 560) <= 4.5


# ------------------------------------------------------------------ C3
def test_c3_stale_stockfish_update_cannot_repaint_during_scanning_clean(qapp):
    """A late progressive update from Stockfish arriving after _begin_clean_scan must be dropped."""
    captured_cb = {}

    class _FakeEngine:
        def update_config(self, _c): pass
        def cancel_current(self): pass
        def analyze_async(self, fen, white_bottom, cb):
            captured_cb["fn"] = cb
            return 1

    class _Dummy:
        is_calibrated = False
        use_calibration = False

    cfg = AppConfig()
    ctrl = PipelineController(cfg, _Dummy(), BoardDetector(), _Dummy(), _FakeEngine())  # type: ignore[arg-type]
    ov = OverlayWindow(OverlayConfig(enabled=True))
    det = BoardDetection(BoardRect(100, 100, 400, 400), 0.99, (238, 238, 210), (118, 150, 86))
    ov.set_board_detection(det)

    ctrl.clear_overlay_requested.connect(ov.clear_drawings)
    ctrl.analysis_updated.connect(ov.set_analysis)

    # Simulate committed state in WATCHING_LOCKED starting an engine search
    ctrl._mode = "WATCHING_LOCKED"
    st = RecognizedState(
        fen=chess.STARTING_FEN,
        grid=tuple(tuple("." for _ in range(8)) for _ in range(8)),
        confidences=tuple(tuple(0.99 for _ in range(8)) for _ in range(8)),
        mean_confidence=0.99,
        min_confidence=0.99,
        white_at_bottom=True,
        turn="w",
    )
    ctrl._trigger_engine_for_state(st, force=True)
    assert "fn" in captured_cb

    # Board changes -> enter SCANNING_CLEAN and blank overlay
    ctrl._begin_clean_scan(65.0)
    QCoreApplication.processEvents()
    assert ov._cleared_for_scan is True

    # Stale Stockfish callback arrives for previous FEN during SCANNING_CLEAN!
    stale_res = AnalysisResult(
        fen=chess.STARTING_FEN,
        turn="w",
        white_at_bottom=True,
        lines=(EngineLine(1, ("e2e4",), ("e4",), 30, None, 12),),
        depth=12,
        is_final=False,
    )
    captured_cb["fn"](stale_res)
    QCoreApplication.processEvents()
    assert ov._cleared_for_scan is True, "Stale Stockfish update illegally repainted overlay during SCANNING_CLEAN!"
    ov.close()


# ------------------------------------------------------------------ C4
def test_c4_standalone_onnxruntime_import_without_pyside6():
    """Importing PieceClassifier & StateTracker standalone (without PySide6) must succeed on Windows."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "from chess_overlay.vision.piece_classifier import PieceClassifier; "
            "from chess_overlay.vision.state_tracker import StateTracker; "
            "print('STANDALONE_OK')",
        ],
        cwd=str(PROJ_ROOT),
        env={**dict(**__import__("os").environ), "PYTHONPATH": str(PROJ_ROOT / "src")},
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 0, f"Standalone import failed:\n{proc.stderr}"
    assert "STANDALONE_OK" in proc.stdout


# ------------------------------------------------------------------ C5
def test_c5_win32_64bit_handles_do_not_overflow():
    """64-bit HWND/HMONITOR handles > 2**31 must never raise ctypes OverflowError."""
    if sys.platform != "win32":
        pytest.skip("Windows-only Win32 test")
    from chess_overlay.capture import screen_capture as sc
    import ctypes

    big_handle = 0x00000001_00010001
    # Must NOT raise OverflowError/ArgumentError (returns 0 / False cleanly for invalid dummy handle)
    _apply_win32_click_through(big_handle)
    info = sc._MONITORINFOEXW()
    info.cbSize = ctypes.sizeof(sc._MONITORINFOEXW)
    res = sc._USER32.GetMonitorInfoW(big_handle, ctypes.byref(info))
    assert res in (0, 1)


# ------------------------------------------------------------------ H2 & H3
def test_h2_caliente_recognizes_cleanly_after_svg2_fix(qapp):
    clf = PieceClassifier(MODEL_PATH)
    img = render_board_bgr(chess.STARTING_FEN, board_px=512, style="caliente", split="train")
    res = clf.classify_board(img)
    assert grid_to_placement_fen(res.grid, True) == chess.Board().board_fen()


def test_h3_calibration_descriptors_persistence_and_validation(qapp, tmp_path: Path):
    # 1. Flat empty tile descriptor must have unit norm (never 0.0!)
    flat_empty = np.full((48, 48, 3), (238, 238, 210), dtype=np.uint8)
    desc_e = _compute_patch_descriptor(flat_empty)
    assert float(np.linalg.norm(desc_e)) == pytest.approx(1.0, abs=1e-4)

    clf = PieceClassifier(MODEL_PATH)
    # 2. Non-starting board must be rejected cleanly
    empty_board = render_board_bgr("4k3/8/8/8/8/8/8/4K3 w - - 0 1", board_px=512, style="cburnett")
    with pytest.raises(ValueError):
        clf.calibrate_from_starting_board(empty_board)

    # 3. Black-bottom starting board auto-detects white_at_bottom=False, saves & reloads
    start_black_bottom = render_board_bgr(chess.STARTING_FEN, board_px=512, style="fresca", split="test", white_at_bottom=False)
    resolved_white = clf.calibrate_from_starting_board(start_black_bottom, white_at_bottom=None)
    assert resolved_white is False
    calib_file = tmp_path / "calib.npz"
    clf.save_calibration(calib_file)
    assert calib_file.exists()

    clf.clear_calibration()
    assert not clf.is_calibrated
    assert clf.load_calibration(calib_file)
    assert clf.is_calibrated
    clf.clear_calibration(calib_file)
    assert not calib_file.exists()


# ------------------------------------------------------------------ H4 & M7
def test_h4_stockfish_active_stop_invalid_fen_and_no_duplicate_multipv():
    cfg = EngineConfig(stockfish_path=str(STOCKFISH_PATH), depth=28, multipv=3, threads=2, hash_mb=32)
    eng = StockfishEngine(cfg)
    try:
        # 1. Illegal FENs return is_final=True with error immediately (never crash or hang!)
        for bad_fen in [
            "not a fen",
            "8/8/8/8/8/8/8/4K3 w - - 0 1",  # missing black king
            "4k3/4R3/8/8/8/8/8/4K3 w - - 0 1",  # opponent already in check
        ]:
            res = eng.analyze_sync(bad_fen, timeout=5.0)
            assert res.is_final
            assert res.error != ""
            assert res.lines == ()

        # 2. MultiPV=3 progressive snapshots never contain duplicate moves across ranks
        eng.update_config(EngineConfig(stockfish_path=str(STOCKFISH_PATH), depth=14, multipv=3, threads=2, hash_mb=32))
        snapshots: list[AnalysisResult] = []
        done = __import__("threading").Event()

        def _cb(r: AnalysisResult):
            snapshots.append(r)
            if r.is_final:
                done.set()

        eng.analyze_async("r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 4 7", True, _cb)
        assert done.wait(timeout=15.0)
        assert snapshots
        for snap in snapshots:
            ucis = [ln.best_uci for ln in snap.lines]
            assert len(ucis) == len(set(ucis)), f"Duplicate MultiPV moves emitted: {ucis}"

        # 3. Active UCI stop makes close() fast even during a depth-28 search!
        eng.update_config(EngineConfig(stockfish_path=str(STOCKFISH_PATH), depth=28, multipv=3, threads=2, hash_mb=32))
        eng.analyze_async(chess.STARTING_FEN, True, lambda _r: None)
        time.sleep(0.15)
        t0 = time.perf_counter()
        eng.close()
        close_ms = (time.perf_counter() - t0) * 1000.0
        assert close_ms < 1000.0, f"close() stalled for {close_ms:.1f}ms (UCI stop not active!)"
    finally:
        eng.close()


# ------------------------------------------------------------------ H5
def test_h5_apply_config_honors_reanalyze_false_and_no_double_trigger():
    calls = []

    class _FakeEngine:
        def update_config(self, _c): pass
        def cancel_current(self): pass
        def analyze_async(self, fen, wb, cb):
            calls.append(fen)
            return len(calls)

    class _Dummy:
        is_calibrated = False
        use_calibration = False

    cfg = AppConfig()
    ctrl = PipelineController(cfg, _Dummy(), BoardDetector(), _Dummy(), _FakeEngine())  # type: ignore[arg-type]
    det = BoardDetection(BoardRect(0, 0, 400, 400), 0.99, (238, 238, 210), (118, 150, 86))
    ctrl._locked_det = det
    ctrl._tracker.stability_frames = 1
    ctrl._tracker.update(_board_to_classification(chess.Board()))
    ctrl._mode = "WATCHING_LOCKED"

    # Changing scan_interval_ms with reanalyze=False must trigger ZERO Stockfish calls!
    cfg2 = AppConfig(vision=VisionConfig(scan_interval_ms=250))
    ctrl._apply_pending_config_on_worker(cfg2, reanalyze=False)
    assert len(calls) == 0

    # Changing with reanalyze=True must trigger EXACTLY ONE Stockfish call (never 2!)
    ctrl._apply_pending_config_on_worker(cfg2, reanalyze=True)
    assert len(calls) == 1


# ------------------------------------------------------------------ H6
@pytest.mark.parametrize(
    "payload",
    [
        {"overlay": {"opacity": "bad"}},
        {"engine": {"depth": None, "threads": "abc"}},
        {"vision": {"manual_region": [float("nan"), 0, 200, 200]}},
        {"vision": {"manual_region": [True, False, 200, 200]}},
        {"ui": {"window_x": "bad", "always_on_top": "yes"}},
    ],
)
def test_h6_corrupted_config_json_never_crashes(tmp_path: Path, payload):
    p = tmp_path / "corrupt.json"
    p.write_text(json.dumps(payload, allow_nan=True), encoding="utf-8")
    cfg = AppConfig.load(p)
    assert 0.25 <= cfg.overlay.opacity <= 1.0
    assert cfg.vision.manual_region is None


# ------------------------------------------------------------------ H8, M2, M3, M4, M5
def test_h8_m2_m3_m4_m5_state_tracker_edge_cases():
    # H8: Analysis-board step-back across reversible move respects highlights!
    t = StateTracker(stability_frames=1)
    b = chess.Board()
    for m in ("e2e4", "e7e5", "g1f3"):
        b.push_uci(m)
        t.update(_board_to_classification(b))
    # Step back to 1. e4 e5 with highlights on e7 (1,4) & e5 (3,4) -> White to move!
    b.pop()
    st_back = t.update(_board_to_classification(b), highlighted_squares=[(1, 4), (3, 4)])
    assert st_back is not None and st_back.turn == "w"

    # M2: 2-ply double castling (O-O + O-O, 8 changed squares!)
    t2 = StateTracker(stability_frames=1)
    b2 = chess.Board("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4")
    t2.update(_board_to_classification(b2))
    b2.push_uci("e1g1")
    b2.push_uci("e8g8")
    st2 = t2.update(_board_to_classification(b2))
    assert st2 is not None and st2.last_move_uci == "e8g8" and st2.turn == "w"

    # M3: configure(turn_mode=...) must NOT resurrect lost castling rights!
    t3 = StateTracker(stability_frames=1)
    b3 = chess.Board()
    for m in ("e2e4", "e7e5", "e1e2", "e8e7", "e2e1", "e7e8"):
        b3.push_uci(m)
        t3.update(_board_to_classification(b3))
    assert t3.current_state is not None and t3.current_state.fen.split()[2] == "-"
    st3, changed = t3.configure(turn_mode="w")
    assert changed and st3 is not None
    assert st3.fen.split()[2] == "-", f"Castling rights resurrected: {st3.fen}"

    # M4: Low-piece endgame must NOT flip orientation 180 deg when White king steps up!
    t4 = StateTracker(orientation_mode="auto", stability_frames=1)
    b4 = chess.Board("8/8/8/8/1k2K3/8/8/8 w - - 0 1")
    st4a = t4.update(_board_to_classification(b4, white_at_bottom=True))
    assert st4a is not None and st4a.white_at_bottom is True
    b4.push_uci("e4e5")
    st4b = t4.update(_board_to_classification(b4, white_at_bottom=True))
    assert st4b is not None and st4b.white_at_bottom is True and st4b.last_move_uci == "e4e5"

    # M5: Lichess castling empty-square highlights [(7, 4), (7, 7)] -> Black to move!
    t5 = StateTracker(stability_frames=1)
    b5 = chess.Board("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQ1RK1 b kq - 5 4")
    st5 = t5.update(_board_to_classification(b5, white_at_bottom=True), highlighted_squares=[(7, 4), (7, 7)])
    assert st5 is not None and st5.turn == "b"


# ------------------------------------------------------------------ H10, M6, M7, M8
def test_m6_m7_m8_ui_hero_sync_engine_error_and_board_clear(qapp, tmp_path: Path):
    cfg = AppConfig(
        overlay=OverlayConfig(enabled=True, num_arrows=1),
        engine=EngineConfig(stockfish_path=str(STOCKFISH_PATH), depth=8),
    )

    class _StubEngine:
        engine_name = "Stockfish 19"
        def update_config(self, _c): pass
        def cancel_current(self): pass
        def close(self): pass

    class _StubCapturer:
        def list_monitors(self): return [MonitorInfo(0, 0, 0, 1920, 1080)]
        def close_thread(self): pass

    class _StubController(PipelineController):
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
        def request_reset_board_lock(self): pass
        def request_calibration(self): pass
        def request_clear_calibration(self): pass
        def mark_overlay_updated(self, settle_ms=110.0): pass
        def notify_overlay_settings_changed(self, settle_ms=380.0): pass
        def set_manual_region(self, r): pass
        def apply_config(self, c, reanalyze=False): pass

    win = MainWindow(
        cfg,
        _StubCapturer(),  # type: ignore[arg-type]
        _StubController(),  # type: ignore[arg-type]
        _StubEngine(),  # type: ignore[arg-type]
        config_path=tmp_path / "ui_test.json",
        enable_system_integrations=False,
    )
    det = BoardDetection(BoardRect(100, 100, 480, 480), 0.99, (238, 238, 210), (118, 150, 86))
    st = RecognizedState(
        fen=chess.STARTING_FEN,
        grid=tuple(tuple("." for _ in range(8)) for _ in range(8)),
        confidences=tuple(tuple(0.99 for _ in range(8)) for _ in range(8)),
        mean_confidence=0.99,
        min_confidence=0.99,
        white_at_bottom=True,
        turn="w",
    )
    analysis = AnalysisResult(
        fen=chess.STARTING_FEN,
        turn="w",
        white_at_bottom=True,
        depth=16,
        is_final=True,
        lines=(
            EngineLine(1, ("e2e4", "e7e5"), ("e4", "e5"), 35, None, 16, 100000, 1200000),
            EngineLine(2, ("d2d4", "d7d5"), ("d4", "d5"), -120, None, 16, 100000, 1200000),
        ),
    )

    win._on_state_updated(st, det)
    win._on_analysis_updated(analysis)
    assert win._hero_move_lbl.text() == "e4"

    # M6: Clicking Line #2 updates Hero Card AND ignores empty Line #3
    win._on_line_selected(2)
    assert win._hero_move_lbl.text() == "d4"
    assert win._hero_score_lbl.objectName() == "ScoreBadgeNeg"
    win._on_line_selected(3)  # empty card -> ignored
    assert win._selected_rank == 2

    # M7: Engine error displays "Engine Error" instead of "Game Over"
    win._on_analysis_updated(
        AnalysisResult(fen=chess.STARTING_FEN, turn="w", white_at_bottom=True, is_final=True, error="Binary missing")
    )
    assert win._hero_move_lbl.text() == "Engine Error"
    assert "Binary missing" in win._hero_sub_lbl.text()

    # M8: Board lost clears _current_fen, _nps_lbl, _hero_turn_lbl, and resets ScoreBadge!
    win._on_board_detected(None)
    assert win._current_fen == ""
    assert win._nps_lbl.text() == ""
    assert win._hero_turn_lbl.text() == "EVAL"
    assert win._hero_score_lbl.objectName() == "ScoreBadge"
    win.close()

    # H7: Repo root config.json must NOT be touched by tests
    assert (tmp_path / "ui_test.json").exists()
