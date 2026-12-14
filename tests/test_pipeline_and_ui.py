"""End-to-end PipelineController tests (anti-feedback cycle) and Qt6 UI + Overlay rendering smoke tests."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import chess
import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication

from chess_overlay.config import AppConfig, EngineConfig, OverlayConfig, VisionConfig
from chess_overlay.engine.stockfish_engine import StockfishEngine
from chess_overlay.models import (
    AnalysisResult,
    BoardDetection,
    BoardRect,
    EngineLine,
    MonitorInfo,
    RecognizedState,
)
from chess_overlay.pipeline.controller import PipelineController, compute_square_change_fractions
from chess_overlay.ui.eval_bar import EvalBarWidget
from chess_overlay.ui.main_window import MainWindow
from chess_overlay.ui.mini_board import MiniBoardWidget
from chess_overlay.ui.overlay_window import OverlayWindow
from chess_overlay.ui.region_selector import RegionSelectorOverlay
from chess_overlay.vision.board_detector import BoardDetector
from chess_overlay.vision.piece_classifier import PieceClassifier

from .conftest import MODEL_PATH, STOCKFISH_PATH, embed_board_in_desktop, render_board_bgr


class _MockCapturer:
    """Thread-safe mock screen capturer serving synthetic 1280x800 desktop frames."""

    def __init__(self, initial_frame: np.ndarray) -> None:
        self._lock = threading.Lock()
        self._frame = initial_frame.copy()

    def set_frame(self, frame: np.ndarray) -> None:
        with self._lock:
            self._frame = frame.copy()

    def list_monitors(self) -> list[MonitorInfo]:
        h, w = self._frame.shape[:2]
        return [MonitorInfo(0, 0, 0, w, h), MonitorInfo(1, 0, 0, w, h)]

    def capture_monitor(self, monitor_index: int = 0) -> tuple[np.ndarray, MonitorInfo]:
        with self._lock:
            f = self._frame.copy()
        h, w = f.shape[:2]
        return f, MonitorInfo(monitor_index, 0, 0, w, h)

    def capture_region_with_origin(self, left: int, top: int, width: int, height: int) -> tuple[np.ndarray, int, int]:
        with self._lock:
            f = self._frame
            h, w = f.shape[:2]
            x0 = max(0, left)
            y0 = max(0, top)
            x1 = min(w, left + width)
            y1 = min(h, top + height)
            if x1 <= x0 or y1 <= y0:
                raise ValueError("Capture region outside screen")
            return np.ascontiguousarray(f[y0:y1, x0:x1]), x0, y0

    def capture_region(self, left: int, top: int, width: int, height: int) -> np.ndarray:
        bgr, _, _ = self.capture_region_with_origin(left, top, width, height)
        return bgr

    def close_thread(self) -> None:
        pass


def test_change_fraction_detects_move_ignores_static():
    b1 = render_board_bgr(chess.STARTING_FEN, board_px=512)
    b2 = render_board_bgr("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1", board_px=512)

    frac_same = compute_square_change_fractions(b1, b1)
    assert float(frac_same.max()) == 0.0

    frac_move = compute_square_change_fractions(b2, b1)
    assert int((frac_move > 0.13).sum()) >= 2
    # e2 (row 6, col 4) and e4 (row 4, col 4) must light up strongly
    assert frac_move[6, 4] > 0.15
    assert frac_move[4, 4] > 0.15


def test_end_to_end_pipeline_detects_move_and_updates_stockfish(qapp):
    assert MODEL_PATH.exists() and STOCKFISH_PATH.exists()

    fen1 = chess.STARTING_FEN
    fen2 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"

    screen1 = embed_board_in_desktop(
        render_board_bgr(fen1, board_px=512, style="cburnett"),
        screen_w=1280,
        screen_h=800,
        board_x=260,
        board_y=120,
    )
    screen2 = embed_board_in_desktop(
        render_board_bgr(fen2, board_px=512, style="cburnett", highlights=[(6, 4), (4, 4)]),
        screen_w=1280,
        screen_h=800,
        board_x=260,
        board_y=120,
    )

    cfg = AppConfig(
        engine=EngineConfig(stockfish_path=str(STOCKFISH_PATH), depth=10, multipv=2, threads=2, hash_mb=32),
        vision=VisionConfig(scan_interval_ms=60, stability_frames=1),
    )
    capturer = _MockCapturer(screen1)
    detector = BoardDetector(min_board_px=160)
    classifier = PieceClassifier(MODEL_PATH)
    engine = StockfishEngine(cfg.engine)
    controller = PipelineController(cfg, capturer, detector, classifier, engine)  # type: ignore[arg-type]

    states: list[RecognizedState] = []
    analyses: list[AnalysisResult] = []
    clears: list[float] = []

    controller.state_updated.connect(lambda st, _det: states.append(st))
    controller.analysis_updated.connect(lambda res: analyses.append(res))
    controller.clear_overlay_requested.connect(lambda: clears.append(time.perf_counter()))

    try:
        controller.start()

        # Wait for initial board detection + Stockfish analysis of starting FEN
        deadline = time.perf_counter() + 12.0
        while time.perf_counter() < deadline:
            QCoreApplication.processEvents()
            if any(a.fen.startswith("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w") and a.lines for a in analyses):
                break
            time.sleep(0.03)

        assert any(s.fen.startswith("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w") for s in states), "Initial FEN not detected"
        assert any(a.lines for a in analyses), "Initial Stockfish analysis did not arrive"

        # Wait briefly so composite_ref snapshots in WATCHING_LOCKED
        for _ in range(10):
            QCoreApplication.processEvents()
            time.sleep(0.03)

        clears_before = len(clears)
        # Play 1. e4 on the simulated screen!
        capturer.set_frame(screen2)

        deadline = time.perf_counter() + 12.0
        while time.perf_counter() < deadline:
            QCoreApplication.processEvents()
            if any(a.fen.startswith("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b") and a.lines for a in analyses):
                break
            time.sleep(0.03)

        # Zero-blank live verification tracks clean moves WITHOUT blanking/flickering the overlay!
        assert len(clears) == clears_before, (
            f"Unnecessary overlay blanking ({len(clears) - clears_before}) on clean move e2e4!"
        )
        assert any(
            s.fen.startswith("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b") and s.last_move_uci == "e2e4"
            for s in states
        ), f"Move e2e4 not tracked cleanly; states={[s.fen for s in states]}"
        assert any(
            a.fen.startswith("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b") and len(a.lines) >= 1
            for a in analyses
        ), "Stockfish did not analyze post-e4 position"

        # Explicit user Force Rescan must still emit clear_overlay_requested for a fresh clean scan
        controller.request_force_rescan()
        dl_rescan = time.perf_counter() + 4.0
        while time.perf_counter() < dl_rescan and len(clears) == clears_before:
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert len(clears) > clears_before, "Explicit force_rescan did not emit clear_overlay_requested"
    finally:
        controller.stop()
        engine.close()


def test_ui_widgets_and_overlay_render_cleanly(qapp, tmp_path: Path):
    """Instantiate MainWindow, OverlayWindow, RegionSelector, and verify crisp offscreen rendering."""
    cfg = AppConfig(
        overlay=OverlayConfig(enabled=True, arrow_style="glow", num_arrows=3, show_threat_arrow=True),
        engine=EngineConfig(stockfish_path=str(STOCKFISH_PATH), depth=8, multipv=3, threads=1, hash_mb=16),
    )

    # Lightweight stub controller & engine for fast pure-UI smoke test
    class _StubEngine:
        engine_name = "Stockfish 19"
        def update_config(self, _c): pass
        def cancel_current(self): pass
        def close(self): pass

    class _StubCapturer:
        def list_monitors(self):
            return [MonitorInfo(0, 0, 0, 1920, 1080), MonitorInfo(1, 0, 0, 1920, 1080)]
        def close_thread(self): pass

    class _StubController(PipelineController):
        def __init__(self):
            from PySide6.QtCore import QObject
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
        config_path=tmp_path / "test_config.json",
        enable_system_integrations=False,
    )
    win.show()

    # Push a realistic recognized position & MultiPV 3 analysis (including Knight L-arrow g1f3!)
    fen = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 2 3"
    b = chess.Board(fen)
    grid = tuple(
        tuple(
            b.piece_at(chess.square(c, 7 - r)).symbol() if b.piece_at(chess.square(c, 7 - r)) else "."
            for c in range(8)
        )
        for r in range(8)
    )
    confs = tuple(tuple(0.99 for _ in range(8)) for _ in range(8))
    det = BoardDetection(
        rect=BoardRect(300.0, 150.0, 560.0, 560.0),
        confidence=0.98,
        light_rgb=(238, 238, 210),
        dark_rgb=(118, 150, 86),
    )
    state = RecognizedState(
        fen=fen,
        grid=grid,
        confidences=confs,
        mean_confidence=0.992,
        min_confidence=0.96,
        white_at_bottom=True,
        turn="w",
        highlighted_squares=((0, 1), (2, 2)),
        last_move_uci="b8c6",
        status_note="Move tracked (b8c6)",
    )
    analysis = AnalysisResult(
        fen=fen,
        turn="w",
        white_at_bottom=True,
        depth=18,
        elapsed_ms=210.0,
        is_final=True,
        lines=(
            EngineLine(1, ("g1f3", "g8f6", "f1b5"), ("Nf3", "Nf6", "Bb5"), 42, None, 18, 350000, 1650000),
            EngineLine(2, ("f1b5", "a7a6", "b5a4"), ("Bb5", "a6", "Ba4"), 35, None, 18, 350000, 1650000),
            EngineLine(3, ("f1c4", "f8c5", "c2c3"), ("Bc4", "Bc5", "c3"), 28, None, 18, 350000, 1650000),
        ),
    )

    win._on_state_updated(state, det)
    win._on_analysis_updated(analysis)
    QCoreApplication.processEvents()

    # Render compact MainWindow HUD and OverlayWindow to PNGs to verify zero paint errors
    main_pix = win.grab()
    assert main_pix.width() <= 320 and main_pix.height() >= 350
    assert main_pix.save(str(tmp_path / "main_window.png"))

    ov_pix = win.overlay.grab()
    assert ov_pix.width() > 200 and ov_pix.height() > 200
    assert ov_pix.save(str(tmp_path / "overlay_window.png"))

    # Also smoke-test clear_drawings + RegionSelector paint
    win.overlay.clear_drawings()
    win.region_selector.resize(800, 600)
    reg_pix = win.region_selector.grab()
    assert reg_pix.width() == 800

    # Test selecting line #2
    win._on_line_selected(2)
    assert win._selected_rank == 2

    win.close()


def test_multi_monitor_fallback_and_explicit_selection(qapp):
    calls = []
    image = render_board_bgr(chess.STARTING_FEN)
    frame = embed_board_in_desktop(image, screen_w=960, screen_h=720, board_x=240, board_y=90)

    class Displays(_MockCapturer):
        def list_monitors(self):
            return [MonitorInfo(0, -960, 0, 1920, 720), MonitorInfo(1, 0, 0, 960, 720),
                    MonitorInfo(2, -960, 0, 960, 720)]

        def capture_monitor(self, monitor_index=0):
            calls.append(monitor_index)
            info = self.list_monitors()[monitor_index]
            pixels = frame if monitor_index == 2 else np.zeros((720, info.width, 3), np.uint8)
            return pixels, info

    cfg = AppConfig()
    engine = StockfishEngine(cfg.engine)
    try:
        ctl = PipelineController(cfg, Displays(frame), BoardDetector(), PieceClassifier(MODEL_PATH), engine)
        for _ in range(4):
            ctl._step_searching(1)
        assert calls == [0, 1, 0, 2]
        assert abs(ctl.locked_detection.rect.left + 720) < 3
        calls.clear()
        cfg.vision.monitor_index = 1
        ctl = PipelineController(cfg, Displays(frame), BoardDetector(), PieceClassifier(MODEL_PATH), engine)
        for _ in range(4):
            ctl._step_searching(1)
        assert calls == [1] * 4
        assert ctl.locked_detection is None
    finally:
        engine.close()
