"""Comprehensive regression tests verifying all 15 findings from the third unbiased audit (C1-L1)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import chess
import numpy as np
from PySide6.QtCore import QCoreApplication, QObject, Qt, Slot

from chess_overlay.config import AppConfig, EngineConfig, OverlayConfig
from chess_overlay.engine.stockfish_engine import StockfishEngine
from chess_overlay.models import (
    AnalysisResult,
    BoardDetection,
    BoardRect,
    EngineLine,
    MonitorInfo,
    PieceClassification,
)
from chess_overlay.pipeline.controller import PipelineController, compute_square_change_fractions
from chess_overlay.ui.eval_bar import EvalBarWidget
from chess_overlay.ui.main_window import MainWindow
from chess_overlay.ui.overlay_window import OverlayWindow
from chess_overlay.vision.board_detector import BoardDetector, detect_highlighted_squares
from chess_overlay.vision.piece_classifier import PieceClassifier
from chess_overlay.vision.state_tracker import (
    StateTracker,
    _infer_turn_from_highlights,
    grid_to_placement_fen,
    validate_raw_grid,
)

from .conftest import MODEL_PATH, STOCKFISH_PATH, embed_board_in_desktop, render_board_bgr
from .test_audit2_regressions import _DwmCompositingCapturer
from .test_pipeline_and_ui import _MockCapturer
from .test_state_tracker import _board_to_classification


def test_c1_promotion_budget_prevents_stockfish19_crash():
    """C1: Impossible promotion counts (e.g. 2Q+8P, 3R+8P, 10Q+0P) must be rejected before Stockfish 19."""
    poison_fens = [
        "4k3/8/8/8/8/8/PPPPPPPP/QQ2K3 w - - 0 1",     # 2Q + 8P
        "4k3/8/8/8/8/8/PPPPPPPP/RRR1K3 w - - 0 1",     # 3R + 8P
        "4k3/8/8/8/8/8/PPPPPPPP/BBB1K3 w - - 0 1",     # 3B + 8P
        "4k3/8/8/8/8/8/PPPPPPPP/NNN1K3 w - - 0 1",     # 3N + 8P
        "qq2k3/pppppppp/8/8/8/8/8/4K3 b - - 0 1",      # 2q + 8p
        "4k3/8/8/8/QQQQQQQQ/8/8/QQ2K3 w - - 0 1",      # 10Q + 0P
    ]
    cfg = EngineConfig(stockfish_path=str(STOCKFISH_PATH), depth=8, multipv=1, threads=1, hash_mb=16)
    eng = StockfishEngine(cfg)
    try:
        for fen in poison_fens:
            b = chess.Board(fen)
            cls = _board_to_classification(b)
            ok, reason = validate_raw_grid(cls.grid)
            assert ok is False, f"validate_raw_grid failed to reject poison FEN {fen}"
            assert "promoted" in reason.lower() or "too many" in reason.lower()

            res = eng.analyze_sync(fen, timeout=4.0)
            assert res.is_final is True
            assert res.error != ""
            assert res.lines == ()
            assert eng.is_running is True, f"Stockfish 19 crashed on {fen}!"

        # Legal promoted position (2Q + 7P) must still be accepted cleanly!
        ok_fen = "4k3/8/8/8/8/8/PPPPPPP1/QQ2K3 w - - 0 1"
        assert validate_raw_grid(_board_to_classification(chess.Board(ok_fen)).grid)[0] is True
        res_ok = eng.analyze_sync(ok_fen, timeout=5.0)
        assert res_ok.error == "" and len(res_ok.lines) == 1
    finally:
        eng.close()


def test_c2_light_dark_highlight_pairing_ignores_red_check_selection_and_premove():
    """C2: Alpha-blend tint pairing handles light<->dark moves with red check, clicked piece, or premove."""
    light, dark = (238, 238, 210), (118, 150, 86)

    def _tint_square(bgr: np.ndarray, r: int, c: int, bgr_col: tuple[float, float, float], alpha: float) -> None:
        sq = bgr.shape[0] // 8
        y0, x0 = r * sq, c * sq
        patch = bgr[y0 : y0 + sq, x0 : x0 + sq].astype(np.float32)
        tint = np.array(bgr_col, dtype=np.float32)
        bgr[y0 : y0 + sq, x0 : x0 + sq] = np.clip(patch * (1.0 - alpha) + tint * alpha, 0, 255).astype(np.uint8)

    # 1. Red check on Kd3 (5,3) + light<->dark Black move Qd4 (4,3 dark) -> Qe4+ (4,4 light)
    fen1 = "6k1/8/8/8/4q3/3K4/8/8 w - - 0 40"
    bgr1 = render_board_bgr(fen1, 512, light_rgb=light, dark_rgb=dark, highlights=[(4, 3), (4, 4)]).copy()
    _tint_square(bgr1, 5, 3, (35.0, 35.0, 235.0), 0.65)
    hls1 = detect_highlighted_squares(bgr1, light, dark)
    assert set(hls1[:2]) == {(4, 3), (4, 4)}, f"C2 repro 1 failed: {hls1}"
    assert _infer_turn_from_highlights(_board_to_classification(chess.Board(fen1)).grid, hls1, True) == "w"

    # 2. Clicked own Bd6 (2,3 dark, cyan) + light<->dark Black move e7 (1,4 dark) -> e6 (2,4 light)
    fen2 = "rnbqkbnr/pppp1ppp/3Bp3/8/4P3/8/PPPP1PPP/RN1QKBNR w KQkq - 0 4"
    bgr2 = render_board_bgr(fen2, 512, light_rgb=light, dark_rgb=dark, highlights=[(1, 4), (2, 4)]).copy()
    _tint_square(bgr2, 2, 3, (235.0, 195.0, 60.0), 0.65)
    hls2 = detect_highlighted_squares(bgr2, light, dark)
    assert set(hls2[:2]) == {(1, 4), (2, 4)}, f"C2 repro 2 failed: {hls2}"
    assert _infer_turn_from_highlights(_board_to_classification(chess.Board(fen2)).grid, hls2, True) == "w"

    # Even if raw ungrouped ambiguous highlights [(2,3), (1,4), (2,4)] are passed, must return None (never flip turn!)
    grid2 = _board_to_classification(chess.Board(fen2)).grid
    assert _infer_turn_from_highlights(grid2, [(2, 3), (1, 4), (2, 4)], True) is None
    # And self-heal must NOT overwrite already-correct 'w' to 'b'!
    t_heal = StateTracker(stability_frames=1)
    st_init = t_heal.update(_board_to_classification(chess.Board(fen2)))
    assert st_init is not None and st_init.turn == "w"
    st_click = t_heal.update(_board_to_classification(chess.Board(fen2)), highlighted_squares=[(2, 3), (1, 4), (2, 4)])
    assert st_click is not None and st_click.turn == "w"

    # 3. Red premove Bf1 (7,5 dark) -> b5 (3,1 dark) + yellow Black move Ng8 (0,6 light) -> f6 (2,5 dark)
    fen3 = "rnbqkb1r/pppppppp/5n2/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 1 2"
    bgr3 = render_board_bgr(fen3, 512, light_rgb=light, dark_rgb=dark, highlights=[(0, 6), (2, 5)]).copy()
    _tint_square(bgr3, 7, 5, (40.0, 40.0, 235.0), 0.60)
    _tint_square(bgr3, 3, 1, (40.0, 40.0, 235.0), 0.60)
    hls3 = detect_highlighted_squares(bgr3, light, dark)
    assert set(hls3[:2]) == {(0, 6), (2, 5)}, f"C2 repro 3 failed: {hls3}"
    assert _infer_turn_from_highlights(_board_to_classification(chess.Board(fen3)).grid, hls3, True) == "w"


def test_c3_delayed_dwm_paint_zero_strobe_and_settle_window_move_detected(qapp):
    """C3: 100ms DWM paint lag causes ZERO strobe clears; playing recommended move during settle is detected."""
    desktop = embed_board_in_desktop(render_board_bgr(chess.STARTING_FEN, 512), 1280, 800, 260, 120)
    cfg = AppConfig()
    cfg.apply_speed_preset("bullet")
    cfg.overlay.enabled = True
    cfg.overlay.opacity = 0.92
    cfg.engine.stockfish_path = str(STOCKFISH_PATH)
    cfg.engine.threads = 2
    cfg.engine.hash_mb = 32

    capturer = _DwmCompositingCapturer(desktop)
    overlay = OverlayWindow(cfg.overlay)
    controller = PipelineController(
        cfg,
        capturer,  # type: ignore[arg-type]
        BoardDetector(160),
        PieceClassifier(MODEL_PATH, num_threads=2),
        StockfishEngine(cfg.engine),
    )
    controller.enable_clear_ack(True)

    clear_times: list[float] = []
    analyses: list[AnalysisResult] = []
    pending_sync_at: list[float] = []

    class _DelayedBridge(QObject):
        @Slot()
        def on_clear(self):
            clear_times.append(time.perf_counter())
            pending_sync_at.clear()
            overlay.clear_drawings()
            capturer.sync_overlay(overlay)
            controller.notify_overlay_cleared()

        @Slot(object)
        def on_det(self, d):
            overlay.set_board_detection(d)

        @Slot(object)
        def on_anal(self, r):
            analyses.append(r)
            overlay.set_analysis(r)
            overlay.repaint()
            controller.mark_overlay_updated(settle_ms=55.0)
            # Simulate 100ms DWM compositor lag before overlay pixels appear in capture!
            pending_sync_at.append(time.perf_counter() + 0.10)

    bridge = _DelayedBridge()
    controller.clear_overlay_requested.connect(bridge.on_clear, Qt.ConnectionType.QueuedConnection)
    controller.board_detected.connect(bridge.on_det, Qt.ConnectionType.QueuedConnection)
    controller.analysis_updated.connect(bridge.on_anal, Qt.ConnectionType.QueuedConnection)

    try:
        controller.start()
        dl = time.perf_counter() + 5.0
        while time.perf_counter() < dl and not analyses:
            QCoreApplication.processEvents()
            time.sleep(0.01)
        assert analyses

        # Let delayed DWM paint fire at +100ms, then watch for 1.0s — MUST have ZERO strobe clears!
        clears_after_init = len(clear_times)
        t_watch = time.perf_counter() + 1.1
        while time.perf_counter() < t_watch:
            QCoreApplication.processEvents()
            if pending_sync_at and time.perf_counter() >= pending_sync_at[0]:
                pending_sync_at.clear()
                capturer.sync_overlay(overlay)
            time.sleep(0.01)

        assert len(clear_times) == clears_after_init, (
            f"C3 REGRESSION: 100ms DWM lag caused {len(clear_times) - clears_after_init} strobe clears!"
        )
    finally:
        controller.enable_clear_ack(False)
        controller.stop()
        controller._engine.close()
        overlay.close()

    # C3 part 2: Playing the exact recommended move a2a3 right during the 55ms settle window
    # (after overlay painted on frame 1) MUST be detected and NOT swallowed!
    fen_b = "7k/8/8/8/p2b4/6p1/P3r3/7K w - - 0 1"
    b_move = chess.Board(fen_b)
    b_move.push_uci("a2a3")
    f0 = embed_board_in_desktop(render_board_bgr(fen_b, 512, light_rgb=(122, 134, 150), dark_rgb=(68, 78, 94)), 1280, 800, 260, 120)
    f1 = embed_board_in_desktop(render_board_bgr(b_move.fen(), 512, light_rgb=(122, 134, 150), dark_rgb=(68, 78, 94)), 1280, 800, 260, 120)

    cap2 = _DwmCompositingCapturer(f0)
    ov2 = OverlayWindow(cfg.overlay)
    ctrl2 = PipelineController(
        cfg,
        cap2,  # type: ignore[arg-type]
        BoardDetector(160),
        PieceClassifier(MODEL_PATH, num_threads=2),
        StockfishEngine(cfg.engine),
    )
    ctrl2.enable_clear_ack(True)
    seen2: list[str] = []
    anal2: list[AnalysisResult] = []

    class _FastBridge(QObject):
        @Slot()
        def on_clear(self):
            ov2.clear_drawings()
            cap2.sync_overlay(ov2)
            ctrl2.notify_overlay_cleared()

        @Slot(object)
        def on_det(self, d):
            ov2.set_board_detection(d)
            cap2.sync_overlay(ov2)

        @Slot(object, object)
        def on_state(self, st, _d):
            seen2.append(st.fen.split()[0])

        @Slot(object)
        def on_anal(self, r):
            anal2.append(r)
            ov2.set_analysis(r, repaint_now=True)
            cap2.sync_overlay(ov2)
            ctrl2.mark_overlay_updated(settle_ms=220.0)

    fb = _FastBridge()
    ctrl2.clear_overlay_requested.connect(fb.on_clear, Qt.ConnectionType.QueuedConnection)
    ctrl2.board_detected.connect(fb.on_det, Qt.ConnectionType.QueuedConnection)
    ctrl2.state_updated.connect(fb.on_state, Qt.ConnectionType.QueuedConnection)
    ctrl2.analysis_updated.connect(fb.on_anal, Qt.ConnectionType.QueuedConnection)
    try:
        ctrl2.start()
        dl = time.perf_counter() + 4.0
        while time.perf_counter() < dl and not anal2:
            QCoreApplication.processEvents()
            time.sleep(0.01)
        assert anal2
        # Wait for 2-frame convergence lock — MUST lock EARLY, still well inside the 220ms settle window!
        dl_lock = time.perf_counter() + 0.5
        while time.perf_counter() < dl_lock and ctrl2._composite_ref is None:
            QCoreApplication.processEvents()
            time.sleep(0.005)
        assert ctrl2._composite_ref is not None
        assert time.perf_counter() < ctrl2._composite_ready_at, (
            "C3 REGRESSION: composite_ref did not lock early on 2 stable painted frames!"
        )
        # Play the recommended move a2a3 while STILL inside the 220ms settle window!
        cap2.set_frame(f1)
        expected = b_move.board_fen()
        dl2 = time.perf_counter() + 3.0
        while time.perf_counter() < dl2 and expected not in seen2:
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert expected in seen2, f"C3 REGRESSION: Recommended move a2a3 played during settle window was swallowed! seen={seen2}"
    finally:
        ctrl2.enable_clear_ack(False)
        ctrl2.stop()
        ctrl2._engine.close()
        ov2.close()


def test_h1_preset_reconciliation_and_calibration_high_conf_guard(tmp_path):
    """H1: Stale preset config reconciles to 'custom'; high-conf CNN predictions are not overridden by calibration."""
    bad_preset = {
        "ui": {"speed_preset": "bullet"},
        "vision": {"scan_interval_ms": 35, "stability_frames": 1},
        "engine": {"depth": 12, "movetime_ms": 140, "use_movetime": True, "multipv": 1},
    }
    p = tmp_path / "stale.json"
    p.write_text(json.dumps(bad_preset), encoding="utf-8")
    loaded = AppConfig.load(p)
    assert loaded.ui.speed_preset == "custom", "Stale 35ms bullet config must reconcile to 'custom'!"

    # High-confidence CNN on a DIFFERENT piece set must NOT be degraded by a cburnett calibration!
    clf = PieceClassifier(MODEL_PATH, num_threads=2)
    clf.calibrate_from_starting_board(render_board_bgr(chess.STARTING_FEN, 512, style="cburnett"), white_at_bottom=True)
    fresca_bgr = render_board_bgr(
        chess.STARTING_FEN, 512, light_rgb=(122, 134, 150), dark_rgb=(68, 78, 94), style="fresca", split="test"
    )
    res = clf.classify_board(fresca_bgr)
    assert grid_to_placement_fen(res.grid, True) == chess.Board().board_fen()


def test_h2_h3_decisive_subsecond_custom_and_deep_no_flipflop_no_double_emit():
    """H2 & H3: Sub-second custom movetimes emit once; Deep mode does not flip-flop or double-emit target depth."""
    # Custom 550ms -> single decisive final emission
    cfg_550 = EngineConfig(
        stockfish_path=str(STOCKFISH_PATH), depth=16, movetime_ms=550, use_movetime=True, multipv=2, threads=2, hash_mb=32
    )
    eng = StockfishEngine(cfg_550)
    try:
        emits: list[AnalysisResult] = []
        done = []
        eng.analyze_async(
            "rnbqkb1r/1p2pppp/p2p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 0 6",
            True,
            lambda r: (emits.append(r), done.append(True) if r.is_final else None),
        )
        dl = time.perf_counter() + 5.0
        while time.perf_counter() < dl and not done:
            time.sleep(0.01)
        assert done and len(emits) == 1 and emits[0].is_final is True
    finally:
        eng.close()

    # Deep mode (d=16, mpv=2): must NEVER emit depth < 12, must NEVER double-emit target depth 16!
    cfg_deep = EngineConfig(
        stockfish_path=str(STOCKFISH_PATH), depth=16, use_movetime=False, multipv=2, threads=2, hash_mb=32
    )
    eng_d = StockfishEngine(cfg_deep)
    try:
        emits_d: list[AnalysisResult] = []
        done_d = []
        eng_d.analyze_async(
            "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 4 7",
            True,
            lambda r: (emits_d.append(r), done_d.append(True) if r.is_final else None),
        )
        dl = time.perf_counter() + 12.0
        while time.perf_counter() < dl and not done_d:
            time.sleep(0.02)
        assert done_d
        non_finals = [r for r in emits_d if not r.is_final]
        for nf in non_finals:
            assert nf.depth >= 12
            assert nf.depth < 16, f"Double-emitted target depth {nf.depth} before final!"
    finally:
        eng_d.close()


def test_h4_m1_deep_hover_rescan_reaches_final_and_paused_apply_config_silent(qapp):
    """H4: False rescan during Deep search still reaches is_final=True. M1: apply_config while paused emits nothing."""
    desktop = embed_board_in_desktop(render_board_bgr(chess.STARTING_FEN, 512), 1280, 800, 260, 120)
    cfg = AppConfig()
    cfg.apply_speed_preset("deep")
    cfg.engine.depth = 15
    cfg.engine.stockfish_path = str(STOCKFISH_PATH)
    cfg.engine.threads = 2
    cfg.engine.hash_mb = 32

    capturer = _MockCapturer(desktop)
    controller = PipelineController(
        cfg,
        capturer,  # type: ignore[arg-type]
        BoardDetector(160),
        PieceClassifier(MODEL_PATH, num_threads=2),
        StockfishEngine(cfg.engine),
    )

    emits: list[AnalysisResult] = []
    controller.analysis_updated.connect(lambda r: emits.append(r))

    try:
        controller.start()
        # Wait until initial board is locked & engine starts
        dl = time.perf_counter() + 5.0
        while time.perf_counter() < dl:
            QCoreApplication.processEvents()
            if emits:
                break
            time.sleep(0.015)

        # Trigger a false rescan (like brief hover) on the exact same board before/after first emit
        controller._begin_clean_scan(dwm_flush_ms=20.0, force_commit=False)

        dl2 = time.perf_counter() + 10.0
        while time.perf_counter() < dl2:
            QCoreApplication.processEvents()
            if any(r.is_final for r in emits):
                break
            time.sleep(0.02)
        assert any(r.is_final for r in emits), f"H4 REGRESSION: Never reached is_final=True! emits={[(r.depth, r.is_final) for r in emits]}"

        # M1: Pause, then call apply_config(..., reanalyze=True) -> ZERO analysis_updated while paused!
        controller.set_paused(True)
        time.sleep(0.1)
        QCoreApplication.processEvents()
        before_pause_count = len(emits)
        cfg2 = AppConfig()
        cfg2.apply_speed_preset("bullet")
        cfg2.engine.stockfish_path = str(STOCKFISH_PATH)
        cfg2.engine.threads = 2
        cfg2.engine.hash_mb = 32
        controller.apply_config(cfg2, reanalyze=True)
        t_wait = time.perf_counter() + 0.55
        while time.perf_counter() < t_wait:
            QCoreApplication.processEvents()
            time.sleep(0.02)
        assert len(emits) == before_pause_count, "M1 REGRESSION: Stockfish emitted analysis while PAUSED!"
    finally:
        controller.stop()
        controller._engine.close()


def test_h5_h6_undo_reversible_moves_and_100ms_hover_rejection():
    """H5: Undoing reversible piece moves without highlights restores exact turn. H6: 100ms hover never commits."""
    t = StateTracker(stability_frames=1)
    b = chess.Board()
    t.update(_board_to_classification(b))
    for uci in ("e2e4", "e7e5", "g1f3", "b8c6"):
        b.push_uci(uci)
        st = t.update(_board_to_classification(b))
        assert st is not None

    # Undo Nc6 without highlights -> must restore Black to move ('b'), NOT invert to 'w'!
    b.pop()
    st_u1 = t.update(_board_to_classification(b))
    assert st_u1 is not None and st_u1.turn == "b", f"H5 REGRESSION on Nc6 undo: got {st_u1}"

    # Undo Nf3 without highlights -> must restore White to move ('w'), NOT invert to 'b'!
    b.pop()
    st_u2 = t.update(_board_to_classification(b))
    assert st_u2 is not None and st_u2.turn == "w", f"H5 REGRESSION on Nf3 undo: got {st_u2}"

    # H6: 10 frames (~160ms at 60Hz) of 1-square hover over Ra1 must NEVER commit (requires >=1.2s dwell)!
    b.push_uci("g1f3")
    st_ok = t.update(_board_to_classification(b))
    assert st_ok is not None and st_ok.turn == "b"
    bad_grid = [list(r) for r in st_ok.grid]
    bad_grid[7][0] = "."  # Mouse cursor hides a1 Rook
    bad_cls = PieceClassification(
        grid=tuple(tuple(r) for r in bad_grid),
        confidences=st_ok.confidences,
        mean_confidence=0.98,
        min_confidence=0.95,
        inference_ms=4.0,
    )
    for _ in range(12):
        assert t.update(bad_cls) is None, "H6 REGRESSION: Brief 1-square hover committed missing-piece board!"
    assert t.current_state is not None and t.current_state.turn == "b"


def test_m3_m4_m5_timers_preview_reset_and_linear_dark_theme(qapp, tmp_path):
    """M3: Disabled/hidden eval bar starts zero 60Hz timers. M4: Preview exits on board loss. M5: INTER_LINEAR catches thin dark moves."""
    # M3a: OverlayWindow with show_eval_bar=False must NOT run _anim_timer
    ov = OverlayWindow(OverlayConfig(enabled=True, show_eval_bar=False))
    det = BoardDetection(BoardRect(200, 100, 512, 512), 0.99, (238, 238, 210), (118, 150, 86))
    ov.set_board_detection(det)
    ov.set_analysis(
        AnalysisResult(
            fen=chess.STARTING_FEN,
            turn="w",
            white_at_bottom=True,
            depth=14,
            is_final=True,
            lines=(EngineLine(1, ("e2e4", "e7e5"), ("e4", "e5"), 250, None, 14),),
        )
    )
    assert ov._anim_timer.isActive() is False, "M3 REGRESSION: OverlayWindow _anim_timer active with show_eval_bar=False!"
    ov.close()

    # M3b: Hidden EvalBarWidget must NOT run _anim_timer
    eb = EvalBarWidget()
    eb.set_evaluation(EngineLine(1, ("e2e4",), ("e4",), 320, None, 14))
    assert eb._anim_timer.isActive() is False, "M3 REGRESSION: Hidden EvalBarWidget started 60Hz timer!"
    eb.close()

    # M4: Live Sample Preview auto-exits & unpauses controller when board lock drops (_on_board_detected(None))
    cfg = AppConfig()
    cfg.engine.stockfish_path = str(STOCKFISH_PATH)

    class _StubEng:
        def close(self): pass

    class _StubCap:
        def list_monitors(self): return [MonitorInfo(0, 0, 0, 1600, 900)]
        def close_thread(self): pass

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
        def request_reset_board_lock(self): pass
        def request_calibration(self): pass
        def request_clear_calibration(self): pass
        def mark_overlay_updated(self, settle_ms=55.0): pass
        def notify_overlay_settings_changed(self, settle_ms=380.0): pass
        def set_manual_region(self, r): pass
        def apply_config(self, c, reanalyze=False): pass

    ctrl = _StubCtrl()
    win = MainWindow(
        cfg,
        _StubCap(),  # type: ignore[arg-type]
        ctrl,  # type: ignore[arg-type]
        _StubEng(),  # type: ignore[arg-type]
        config_path=tmp_path / "m4.json",
        enable_system_integrations=False,
    )
    win._on_board_detected(det)
    win._preview_ov_btn.setChecked(True)
    assert win._preview_active is True and ctrl.is_paused is True
    win._on_board_detected(None)
    assert win._preview_active is False, "M4 REGRESSION: Preview stayed active after board lock dropped!"
    assert ctrl.is_paused is False, "M4 REGRESSION: Controller stayed permanently paused after board loss in preview!"
    assert "300ms" in win._speed_blitz_btn.toolTip()
    win.close()

    # M5: INTER_LINEAR catches thin dark-theme 1-square pawn push cleanly
    dark_l, dark_d = (122, 134, 150), (68, 78, 94)
    b0 = render_board_bgr(chess.STARTING_FEN, 816, light_rgb=dark_l, dark_rgb=dark_d, style="cburnett")
    b1 = render_board_bgr(
        "rnbqkbnr/pppppppp/8/8/8/4P3/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        816,
        light_rgb=dark_l,
        dark_rgb=dark_d,
        style="cburnett",
    )
    frac = compute_square_change_fractions(b1, b0, pixel_thr=14)
    assert int((frac > 0.12).sum()) >= 2


def test_multiframe_dwm_fade_calibration_hygiene_and_anti_strobe(qapp, tmp_path):
    """Multi-frame DWM fade causes ZERO strobe clears; corrupted calibration is auto-sanitized & non-start rejected."""
    # Part 1: Strict starting-board calibration rejects 1. e4 c5 (missing starting pawns!)
    clf = PieceClassifier(MODEL_PATH, num_threads=2)
    b_played = chess.Board()
    b_played.push_uci("e2e4")
    b_played.push_uci("c7c5")
    played_bgr = render_board_bgr(b_played.fen(), 512, style="cburnett")
    rejected = False
    try:
        clf.calibrate_from_starting_board(played_bgr, white_at_bottom=True)
    except ValueError:
        rejected = True
    assert rejected is True, "calibrate_from_starting_board accepted a non-starting board (1. e4 c5)!"

    # Sanitization on load_calibration prunes corrupted empty-square & outlier prototypes automatically
    clf.calibrate_from_starting_board(render_board_bgr(chess.STARTING_FEN, 512, style="cburnett"), white_at_bottom=True)
    empty_proto = clf._calib_templates[0][0].copy()
    p_idx = clf._class_to_idx["p"]
    orig_count = len(clf._calib_templates[p_idx])
    clf._calib_templates[p_idx].append(empty_proto)
    cal_path = tmp_path / "dirty_calib.npz"
    clf.save_calibration(cal_path)

    clf2 = PieceClassifier(MODEL_PATH, num_threads=2)
    assert clf2.load_calibration(cal_path) is True
    assert len(clf2._calib_templates[p_idx]) == orig_count, "Corrupted empty prototype was NOT pruned on load!"

    # Part 2: 2-frame progressive DWM fade (35% -> 100% alpha) must cause ZERO strobe clears
    desktop = embed_board_in_desktop(render_board_bgr(chess.STARTING_FEN, 512), 1280, 800, 260, 120)
    cfg = AppConfig()
    cfg.apply_speed_preset("blitz")
    cfg.overlay.enabled = True
    cfg.overlay.opacity = 1.0
    cfg.overlay.arrow_style = "classic"
    cfg.overlay.show_threat_arrow = True
    cfg.engine.stockfish_path = str(STOCKFISH_PATH)
    cfg.engine.threads = 2
    cfg.engine.hash_mb = 32

    capturer = _DwmCompositingCapturer(desktop)
    overlay = OverlayWindow(cfg.overlay)
    controller = PipelineController(
        cfg,
        capturer,  # type: ignore[arg-type]
        BoardDetector(160),
        PieceClassifier(MODEL_PATH, num_threads=2),
        StockfishEngine(cfg.engine),
    )
    controller.enable_clear_ack(True)

    clear_times: list[float] = []
    analyses: list[AnalysisResult] = []
    fade_stages: list[tuple[float, float]] = []

    class _FadeBridge(QObject):
        @Slot()
        def on_clear(self):
            clear_times.append(time.perf_counter())
            fade_stages.clear()
            overlay.clear_drawings()
            capturer.sync_overlay(overlay)
            controller.notify_overlay_cleared()

        @Slot(object)
        def on_det(self, d):
            overlay.set_board_detection(d)

        @Slot(object)
        def on_anal(self, r):
            analyses.append(r)
            now_a = time.perf_counter()
            # Stage 1: partial 35% alpha composite at +15ms, Stage 2: full 100% alpha composite at +45ms
            fade_stages[:] = [(now_a + 0.015, 0.35), (now_a + 0.045, 1.0)]
            overlay.set_analysis(r, repaint_now=True)
            controller.mark_overlay_updated(settle_ms=65.0)

    bridge = _FadeBridge()
    controller.clear_overlay_requested.connect(bridge.on_clear, Qt.ConnectionType.QueuedConnection)
    controller.board_detected.connect(bridge.on_det, Qt.ConnectionType.QueuedConnection)
    controller.analysis_updated.connect(bridge.on_anal, Qt.ConnectionType.QueuedConnection)

    try:
        controller.start()
        dl = time.perf_counter() + 5.0
        while time.perf_counter() < dl and not analyses:
            QCoreApplication.processEvents()
            time.sleep(0.01)
        assert analyses

        clears_after_init = len(clear_times)
        t_watch = time.perf_counter() + 1.0
        while time.perf_counter() < t_watch:
            QCoreApplication.processEvents()
            now_w = time.perf_counter()
            while fade_stages and now_w >= fade_stages[0][0]:
                _, alpha = fade_stages.pop(0)
                overlay._config.opacity = alpha
                overlay.repaint()
                capturer.sync_overlay(overlay)
            time.sleep(0.008)

        assert len(clear_times) == clears_after_init, (
            f"FLICKER REGRESSION: 2-frame DWM fade caused {len(clear_times) - clears_after_init} strobe clears!"
        )
    finally:
        controller.enable_clear_ack(False)
        controller.stop()
        controller._engine.close()
        overlay.close()


def test_black_frame_flash_glitch_global_mpo_shift_and_dxgi_cache_immunity(qapp):
    """Black GDI drop frames, 1-frame flash glitches, and global MPO brightness shifts cause ZERO flickers;
    DXGI WAIT_TIMEOUT slices cached padded region cleanly while real moves still trigger."""
    from chess_overlay.capture.screen_capture import _DxgiRegionGrabber
    from chess_overlay.pipeline.controller import _is_global_brightness_shift

    # 1. _is_global_brightness_shift accepts uniform brightness/gamma shifts, rejects real moves/board changes
    b0 = render_board_bgr(chess.STARTING_FEN, 512)
    b_dark = np.clip(b0.astype(np.float32) * 0.85 - 18.0, 0, 255).astype(np.uint8)
    assert _is_global_brightness_shift(b_dark, b0) is True
    b_moved = render_board_bgr("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1", 512)
    assert _is_global_brightness_shift(b_moved, b0) is False
    b_flipped = render_board_bgr("4k3/8/8/8/8/8/8/4K3 w - - 0 1", 512)
    assert _is_global_brightness_shift(b_flipped, b0) is False

    # 2. _DxgiRegionGrabber always grabs fixed full-output rect (never triggers StageSurface resize/free),
    #    slices any sub-region on WAIT_TIMEOUT, AND patches dxcam's comtypes double-release crash!
    from chess_overlay.capture.screen_capture import _patch_dxcam_com_double_release

    _patch_dxcam_com_double_release()
    try:
        from dxcam.core.dxgi_duplicator import DXGIDuplicator
        from dxcam.core.stagesurf import StageSurface

        class _NoManualRelease:
            def Release(self):
                raise AssertionError("Manual .Release() called! That causes comtypes double-free 0xC0000005!")

        ss = StageSurface.__new__(StageSurface)
        ss.width, ss.height = 100, 100
        ss.texture = _NoManualRelease()
        ss.interface = _NoManualRelease()
        ss.release()
        assert ss.texture is None and ss.interface is None and ss.width == 0 and ss.height == 0

        dup = DXGIDuplicator.__new__(DXGIDuplicator)
        dup._frame_held = False
        dup.texture = _NoManualRelease()
        dup.duplicator = _NoManualRelease()
        dup.release()
        assert dup.duplicator is None and dup.texture is None
    except ImportError:
        pass

    grabber = _DxgiRegionGrabber.__new__(_DxgiRegionGrabber)
    grabber._disabled = False
    grabber._dxcam = object()
    grabber._outputs = [(0, 0, 0, 0, 1600, 900)]
    grabber._failed_keys = set()
    grabber._last_frames = {}
    grabber._logged_active = True

    fake_full = np.arange(900 * 1600 * 3, dtype=np.uint8).reshape((900, 1600, 3))
    returns = [fake_full, None, None]
    seen_regions: list[tuple[int, int, int, int] | None] = []

    class _FakeCam:
        def grab(self, region=None, copy=True, new_frame_only=True):
            seen_regions.append(region)
            return returns.pop(0) if returns else None
        def release(self):
            pass

    grabber._cameras = {(0, 0): _FakeCam()}
    r_pad = grabber.grab_region(100 - 12, 100 - 12, 200 + 12, 200 + 12)
    assert r_pad is not None and r_pad.shape == (124, 124, 3)
    assert np.array_equal(r_pad, fake_full[88:212, 88:212])
    # Next calls hit WAIT_TIMEOUT (None) for both smaller (100x100) AND larger (full screen) rects!
    r_inner = grabber.grab_region(100, 100, 200, 200)
    assert r_inner is not None and r_inner.shape == (100, 100, 3)
    assert np.array_equal(r_inner, fake_full[100:200, 100:200])
    r_full = grabber.grab_region(0, 0, 1600, 900)
    assert r_full is not None and r_full.shape == (900, 1600, 3)
    # Every cam.grab() call MUST pass the exact same fixed full-output rect (zero texture reallocation!)
    assert seen_regions == [(0, 0, 1600, 900)] * 3

    # 3. End-to-end: black drop frames + global brightness shift must cause ZERO overlay clears
    desktop = embed_board_in_desktop(b0, 1280, 800, 260, 120)
    desktop_mpo = embed_board_in_desktop(b_dark, 1280, 800, 260, 120)
    desktop_black = np.zeros_like(desktop)

    class _GlitchyCapturer(_DwmCompositingCapturer):
        def __init__(self, frame):
            super().__init__(frame)
            self.inject_black_next = False
            self.inject_flash_once = False

        def capture_region_thumb(self, left, top, width, height, thumb_size=128):
            import cv2
            if self.inject_black_next:
                return np.zeros((thumb_size, thumb_size, 3), dtype=np.uint8)
            if self.inject_flash_once:
                self.inject_flash_once = False
                rng = np.random.default_rng(42)
                return rng.integers(0, 255, size=(thumb_size, thumb_size, 3), dtype=np.uint8)
            return cv2.resize(
                super().capture_region(left, top, width, height),
                (thumb_size, thumb_size),
                interpolation=cv2.INTER_LINEAR,
            )

    cfg = AppConfig()
    cfg.apply_speed_preset("bullet")
    cfg.overlay.enabled = True
    cfg.overlay.opacity = 1.0
    cfg.engine.stockfish_path = str(STOCKFISH_PATH)
    cfg.engine.threads = 2
    cfg.engine.hash_mb = 32

    capturer = _GlitchyCapturer(desktop)
    overlay = OverlayWindow(cfg.overlay)
    controller = PipelineController(
        cfg,
        capturer,  # type: ignore[arg-type]
        BoardDetector(160),
        PieceClassifier(MODEL_PATH, num_threads=2),
        StockfishEngine(cfg.engine),
    )
    controller.enable_clear_ack(True)
    clears: list[float] = []
    analyses: list[AnalysisResult] = []
    seen_fens: list[str] = []

    class _Bridge(QObject):
        @Slot()
        def on_clear(self):
            clears.append(time.perf_counter())
            overlay.clear_drawings()
            capturer.sync_overlay(overlay)
            controller.notify_overlay_cleared()

        @Slot(object)
        def on_det(self, d):
            overlay.set_board_detection(d)
            capturer.sync_overlay(overlay)

        @Slot(object, object)
        def on_state(self, st, _d):
            seen_fens.append(st.fen.split()[0])

        @Slot(object)
        def on_anal(self, r):
            analyses.append(r)
            overlay.set_analysis(r, repaint_now=True)
            capturer.sync_overlay(overlay)
            controller.mark_overlay_updated(settle_ms=75.0)

    br = _Bridge()
    controller.clear_overlay_requested.connect(br.on_clear, Qt.ConnectionType.QueuedConnection)
    controller.board_detected.connect(br.on_det, Qt.ConnectionType.QueuedConnection)
    controller.state_updated.connect(br.on_state, Qt.ConnectionType.QueuedConnection)
    controller.analysis_updated.connect(br.on_anal, Qt.ConnectionType.QueuedConnection)

    try:
        controller.start()
        dl = time.perf_counter() + 4.0
        while time.perf_counter() < dl and not analyses:
            QCoreApplication.processEvents()
            time.sleep(0.01)
        assert analyses
        # Wait for composite_ref lock
        dl_l = time.perf_counter() + 0.5
        while time.perf_counter() < dl_l and controller._composite_ref is None:
            QCoreApplication.processEvents()
            time.sleep(0.01)
        assert controller._composite_ref is not None
        clears_before = len(clears)

        # Inject sustained black frames, a 1-frame random flash, AND a global MPO brightness shift!
        capturer.inject_black_next = True
        t_end = time.perf_counter() + 0.12
        while time.perf_counter() < t_end:
            QCoreApplication.processEvents()
            time.sleep(0.01)
        capturer.inject_black_next = False

        capturer.inject_flash_once = True
        t_end = time.perf_counter() + 0.10
        while time.perf_counter() < t_end:
            QCoreApplication.processEvents()
            time.sleep(0.01)

        capturer.set_frame(desktop_mpo)
        t_end = time.perf_counter() + 0.20
        while time.perf_counter() < t_end:
            QCoreApplication.processEvents()
            time.sleep(0.01)

        assert len(clears) == clears_before, (
            f"Glitch/MPO immunity broken: caused {len(clears) - clears_before} unwanted overlay clears!"
        )

        # Now play a REAL move (e2e4) -> MUST still be detected promptly!
        capturer.set_frame(embed_board_in_desktop(b_moved, 1280, 800, 260, 120))
        expected = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR"
        dl_m = time.perf_counter() + 3.0
        while time.perf_counter() < dl_m and expected not in seen_fens:
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert expected in seen_fens, f"Real move e2e4 was not detected after glitch immunity! seen={seen_fens}"
    finally:
        controller.enable_clear_ack(False)
        controller.stop()
        controller._engine.close()
        overlay.close()
