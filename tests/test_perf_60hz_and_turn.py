"""Regression tests for 60Hz pacing, low-CPU resource efficiency, decisive Stockfish output, and rock-solid turn inference."""

from __future__ import annotations

import time

import chess
import cv2
import numpy as np
from PySide6.QtCore import QCoreApplication, QObject

from chess_overlay.config import AppConfig, EngineConfig
from chess_overlay.engine.stockfish_engine import StockfishEngine
from chess_overlay.models import AnalysisResult, MonitorInfo, PieceClassification, PipelineTelemetry
from chess_overlay.pipeline.controller import PipelineController, compute_square_change_fractions
from chess_overlay.ui.main_window import MainWindow
from chess_overlay.vision.board_detector import BoardDetector, detect_highlighted_squares
from chess_overlay.vision.piece_classifier import PieceClassifier
from chess_overlay.vision.state_tracker import (
    StateTracker,
    _infer_turn_from_highlights,
    grid_to_placement_fen,
)

from .conftest import MODEL_PATH, STOCKFISH_PATH, embed_board_in_desktop, render_board_bgr
from .test_pipeline_and_ui import _MockCapturer
from .test_state_tracker import _board_to_classification


def test_60hz_watching_loop_and_throttled_telemetry(qapp, tmp_path):
    """Verify WATCHING_LOCKED sustains ~60Hz pacing with sub-millisecond SIMD diffing & throttled UI telemetry."""
    desktop = embed_board_in_desktop(render_board_bgr(chess.STARTING_FEN, 512), 1280, 800, 260, 120)
    cfg = AppConfig()
    cfg.apply_speed_preset("bullet")
    assert cfg.vision.scan_interval_ms == 16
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

    tels: list[PipelineTelemetry] = []
    ready_tels: list[PipelineTelemetry] = []
    controller.telemetry_updated.connect(lambda t: tels.append(t))

    try:
        controller.start()
        # Wait until board is locked & ready
        dl = time.perf_counter() + 4.0
        while time.perf_counter() < dl:
            QCoreApplication.processEvents()
            if any("Locked • Ready" in t.status for t in tels):
                break
            time.sleep(0.015)

        tels.clear()
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 0.85:
            QCoreApplication.processEvents()
            time.sleep(0.015)
        ready_tels = [t for t in tels if "Locked • Ready" in t.status]

        assert ready_tels, "Expected steady-state telemetry updates"
        peak_fps = max(t.fps for t in ready_tels)
        # Must run near 60Hz (well above the old 20Hz cap!)
        assert peak_fps >= 48.0, f"Expected ~60Hz watching loop, got peak {peak_fps:.1f}Hz"
        # Telemetry emissions must be throttled (~5Hz -> <= 8 events in 0.85s, NOT 50+ spam events!)
        assert len(ready_tels) <= 10, f"Telemetry flooded Qt UI with {len(ready_tels)} events in 0.85s!"
    finally:
        controller.stop()
        controller._engine.close()

    # Verify 128x128 SIMD diffing takes < 1.0ms per tick
    a = np.full((128, 128, 3), 120, dtype=np.uint8)
    b = a.copy()
    t_s = time.perf_counter()
    for _ in range(60):
        compute_square_change_fractions(a, b, pixel_thr=14)
    per_tick_ms = ((time.perf_counter() - t_s) * 1000.0) / 60.0
    assert per_tick_ms < 1.0, f"60Hz diffing too slow: {per_tick_ms:.3f}ms/tick"


def test_stockfish_decisive_bullet_single_emit_and_deep_no_shallow_noise():
    """Bullet/Blitz emit ONE decisive move (zero flip-flopping); Deep skips shallow depth<10 noise."""
    for preset in ("bullet", "blitz"):
        cfg = AppConfig()
        cfg.apply_speed_preset(preset)
        cfg.engine.stockfish_path = str(STOCKFISH_PATH)
        cfg.engine.threads = 2
        cfg.engine.hash_mb = 32
        eng = StockfishEngine(cfg.engine)
        try:
            updates: list[AnalysisResult] = []
            done = []

            def _cb(res: AnalysisResult) -> None:
                updates.append(res)
                if res.is_final:
                    done.append(True)

            fen = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"
            eng.analyze_async(fen, True, _cb)
            dl = time.perf_counter() + 4.0
            while time.perf_counter() < dl and not done:
                time.sleep(0.01)

            assert done, f"{preset} search timed out"
            assert len(updates) == 1, f"{preset} emitted {len(updates)} indecisive updates instead of 1!"
            assert updates[0].is_final is True
            assert len(updates[0].lines) >= 1
        finally:
            eng.close()

    # Deep mode: must NEVER emit shallow noisy depth < 10 guesses
    cfg_deep = EngineConfig(
        stockfish_path=str(STOCKFISH_PATH),
        depth=14,
        use_movetime=False,
        multipv=2,
        threads=2,
        hash_mb=32,
    )
    eng_deep = StockfishEngine(cfg_deep)
    try:
        deep_updates: list[AnalysisResult] = []
        done_d = []
        eng_deep.analyze_async(
            "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
            True,
            lambda r: (deep_updates.append(r), done_d.append(True) if r.is_final else None),
        )
        dl = time.perf_counter() + 10.0
        while time.perf_counter() < dl and not done_d:
            time.sleep(0.02)
        assert done_d
        for u in deep_updates:
            if not u.is_final:
                assert u.depth >= 10, f"Deep mode emitted noisy shallow depth={u.depth}!"
    finally:
        eng_deep.close()


def test_highlight_color_pairing_and_geometry_ignore_check_and_selection_squares():
    """Red check square on King or clicked piece must NOT invert turn from yellow last-move pair."""
    # Exact RoChess! check scenario: Black just played Rd1-f1+, putting White King on f2 in check!
    fen = "2r3k1/1b2p1pp/p7/4P1P1/1P3p2/P2p2n1/2P2K2/5r2 w - - 0 26"
    board = chess.Board(fen)
    cls = _board_to_classification(board, white_at_bottom=True)

    # Render board with yellow highlights on d1 (7,3) & f1 (7,5), PLUS loud RED check highlight on f2 (6,5)
    bgr = render_board_bgr(fen, board_px=512, highlights=[(7, 3), (7, 5)]).copy()
    sq = 512 // 8
    # Paint bright red check tint on f2 (row 6, col 5) — much bigger RGB distance than yellow!
    y0, x0 = 6 * sq, 5 * sq
    patch = bgr[y0 : y0 + sq, x0 : x0 + sq].astype(np.float32)
    red_tint = np.array([35.0, 35.0, 235.0], dtype=np.float32)  # BGR bright red
    bgr[y0 : y0 + sq, x0 : x0 + sq] = np.clip(patch * 0.35 + red_tint * 0.65, 0, 255).astype(np.uint8)

    hls = detect_highlighted_squares(bgr, (238, 238, 210), (118, 150, 86))
    assert len(hls) >= 2
    # Same-hue yellow pair (7,3) & (7,5) must be cleanly isolated ahead of red check (6,5)!
    assert set(hls[:2]) == {(7, 3), (7, 5)}, f"Expected yellow pair first, got {hls}"

    # Even if red check King (6,5) is artificially placed FIRST, geometry validation MUST reject K jumping d1->f2!
    turn_inferred = _infer_turn_from_highlights(cls.grid, [(6, 5), (7, 3), (7, 5)], white_at_bottom=True)
    assert turn_inferred == "w", f"Red check square inverted turn to {turn_inferred}!"

    # Clicked/selected own White Queen on d1 (7,3) while Black just played e7 (1,4) -> e5 (3,4)
    b2 = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2")
    cls2 = _board_to_classification(b2, white_at_bottom=True)
    turn_sel = _infer_turn_from_highlights(cls2.grid, [(7, 3), (1, 4), (3, 4)], white_at_bottom=True)
    assert turn_sel == "w", f"Selected own piece inverted turn to {turn_sel}!"


def test_turn_stability_cursor_occlusion_2ply_premove_and_self_heal():
    """Verify cursor occlusion never flips turn, 2-ply premove uses highlights, and unconfirmed turn self-heals."""
    # 1. Transient 1-square mouse cursor occlusion on Black's turn MUST NOT flip turn to White!
    t = StateTracker(stability_frames=1)
    b = chess.Board()
    assert t.update(_board_to_classification(b)) is not None
    b.push_uci("e2e4")
    st_b = t.update(_board_to_classification(b))
    assert st_b is not None and st_b.turn == "b"

    # Mouse cursor hides White pawn on a2 (row 6, col 0) for 2 consecutive frames (chess-impossible 1-sq diff!)
    occl_grid = [list(r) for r in st_b.grid]
    occl_grid[6][0] = "."
    occl_cls = PieceClassification(
        grid=tuple(tuple(r) for r in occl_grid),
        confidences=st_b.confidences,
        mean_confidence=0.98,
        min_confidence=0.95,
        inference_ms=5.0,
    )
    assert t.update(occl_cls) is None, "Impossible 1-square cursor glitch must be rejected on frame 1!"
    assert t.update(occl_cls) is None, "Impossible 1-square cursor glitch must be rejected on frame 2!"
    assert t.current_state is not None and t.current_state.turn == "b"

    # Cursor moves away -> board returns cleanly with Black STILL to move!
    st_restored = t.update(_board_to_classification(b))
    assert st_restored is not None and st_restored.turn == "b"

    # 2. Simultaneous 2-ply premove (a2a3 + a7a6) when initial turn was wrong -> highlights pick true side-to-move!
    t2 = StateTracker(stability_frames=1)
    b_mid = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 1")  # Wrongly thinks White to move
    st0 = t2.update(_board_to_classification(b_mid))
    assert st0 is not None and st0.turn == "w"
    # Actually Black played a7a6 AND White premoved a2a3 -> last move highlighted is a2 (6,0) -> a3 (5,0) => Black to move!
    b_after = chess.Board("rnbqkbnr/1ppppppp/p7/8/4P3/P7/1PPP1PPP/RNBQKBNR b KQkq - 0 2")
    st_after = t2.update(_board_to_classification(b_after), highlighted_squares=[(6, 0), (5, 0)])
    assert st_after is not None and st_after.turn == "b", (
        f"2-ply premove ignored highlights and got wrong turn: {st_after.turn if st_after else None}"
    )

    # 3. Self-healing unconfirmed initial guess when valid last-move highlights appear on the next frame
    t3 = StateTracker(stability_frames=1)
    b_e4 = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
    st_guess = t3.update(_board_to_classification(b_e4))  # No highlights -> defaults to White
    assert st_guess is not None and st_guess.turn == "w"
    st_healed = t3.update(_board_to_classification(b_e4), highlighted_squares=[(6, 4), (4, 4)])
    assert st_healed is not None and st_healed.turn == "b", "Unconfirmed initial turn failed to self-heal from highlights!"


def test_onnx_no_spin_classifier_exact_and_hud_avoids_stylesheet_storm(qapp, tmp_path):
    """Verify ONNX low-CPU classifier remains 64/64 exact and HUD skips redundant setStyleSheet calls."""
    clf = PieceClassifier(MODEL_PATH, num_threads=2)
    res = clf.classify_board(render_board_bgr(chess.STARTING_FEN, 512, style="cburnett"))
    assert grid_to_placement_fen(res.grid, True) == chess.Board().board_fen()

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

    win = MainWindow(
        cfg,
        _StubCap(),  # type: ignore[arg-type]
        _StubCtrl(),  # type: ignore[arg-type]
        _StubEng(),  # type: ignore[arg-type]
        config_path=tmp_path / "perf_hud.json",
        enable_system_integrations=False,
    )
    style_calls = 0
    orig_set_ss = win._status_dot.setStyleSheet

    def _counting_ss(s: str) -> None:
        nonlocal style_calls
        style_calls += 1
        orig_set_ss(s)

    win._status_dot.setStyleSheet = _counting_ss  # type: ignore[method-assign]
    for _ in range(50):
        win._on_telemetry_updated(PipelineTelemetry(status="Locked • Ready", fps=60.0))
    assert style_calls == 1, f"HUD reparsed stylesheet {style_calls} times for identical status!"
    win.close()
