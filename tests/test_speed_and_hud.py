"""Tests for bullet/blitz speed optimizations, incremental CNN, live overlay settings, and compact HUD."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import chess
import numpy as np
from PySide6.QtCore import QCoreApplication, QObject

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
from chess_overlay.pipeline.controller import PipelineController
from chess_overlay.ui.hotkeys import GlobalHotkeyManager
from chess_overlay.ui.main_window import HUD_WIDTH, MainWindow
from chess_overlay.vision.board_detector import BoardDetector
from chess_overlay.vision.piece_classifier import PieceClassifier
from chess_overlay.vision.state_tracker import grid_to_placement_fen

from .conftest import MODEL_PATH, STOCKFISH_PATH, embed_board_in_desktop, render_board_bgr
from .test_pipeline_and_ui import _MockCapturer


def test_incremental_dirty_square_cnn_is_fast_and_exact(qapp):
    clf = PieceClassifier(MODEL_PATH, num_threads=2)
    b0 = render_board_bgr(chess.STARTING_FEN, board_px=512, style="cburnett")
    b1 = render_board_bgr(
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        board_px=512,
        style="cburnett",
        highlights=[(6, 4), (4, 4)],
    )

    # Warmup & initial full 64-square classification
    full0 = clf.classify_board(b0)
    full1 = clf.classify_board(b1)

    # Incremental update on ONLY e2 (row 6, col 4 -> 52) and e4 (row 4, col 4 -> 36)
    inc1 = clf.classify_dirty_squares(b1, full0, [52, 36])
    assert inc1.grid == full1.grid
    assert grid_to_placement_fen(inc1.grid, True) == chess.Board(
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
    ).board_fen()
    # Incremental 2-square pass must be dramatically faster than full 64-square pass!
    assert inc1.inference_ms < 80.0
    assert inc1.inference_ms < full1.inference_ms * 0.55


def test_high_speed_bullet_sequence_tracks_rapid_moves_reliably(qapp):
    """Simulate a rapid 4-move bullet sequence and verify fast tracking + Stockfish updates."""
    board = chess.Board()
    moves = ["e2e4", "e7e5", "g1f3", "b8c6"]
    frames = []
    # Initial frame
    frames.append(
        (
            board.board_fen(),
            embed_board_in_desktop(
                render_board_bgr(board.fen(), board_px=512, style="cburnett"),
                screen_w=1280,
                screen_h=800,
                board_x=260,
                board_y=120,
            ),
        )
    )
    for uci in moves:
        mv = chess.Move.from_uci(uci)
        fr = 7 - chess.square_rank(mv.from_square)
        fc = chess.square_file(mv.from_square)
        tr = 7 - chess.square_rank(mv.to_square)
        tc = chess.square_file(mv.to_square)
        board.push(mv)
        frames.append(
            (
                board.board_fen(),
                embed_board_in_desktop(
                    render_board_bgr(board.fen(), board_px=512, style="cburnett", highlights=[(fr, fc), (tr, tc)]),
                    screen_w=1280,
                    screen_h=800,
                    board_x=260,
                    board_y=120,
                ),
            )
        )

    cfg = AppConfig()
    cfg.apply_speed_preset("bullet")
    cfg.engine.stockfish_path = str(STOCKFISH_PATH)
    cfg.engine.threads = 2
    cfg.engine.hash_mb = 32

    capturer = _MockCapturer(frames[0][1])
    detector = BoardDetector(min_board_px=160)
    classifier = PieceClassifier(MODEL_PATH, num_threads=2)
    engine = StockfishEngine(cfg.engine)
    controller = PipelineController(cfg, capturer, detector, classifier, engine)  # type: ignore[arg-type]

    seen_fens: list[str] = []
    analyzed_fens: list[str] = []
    controller.state_updated.connect(lambda st, _det: seen_fens.append(st.fen.split()[0]))
    controller.analysis_updated.connect(lambda res: analyzed_fens.append(res.fen.split()[0]) if res.lines else None)

    try:
        controller.start()
        t_start = time.perf_counter()

        for placement, frame in frames:
            capturer.set_frame(frame)
            deadline = time.perf_counter() + 4.0
            while time.perf_counter() < deadline:
                QCoreApplication.processEvents()
                if placement in analyzed_fens:
                    break
                time.sleep(0.015)
            assert placement in seen_fens, f"Bullet move placement missed: {placement}"
            assert placement in analyzed_fens, f"Bullet Stockfish update missed: {placement}"
            # Brief dwell so WATCHING_LOCKED snapshots composite_ref cleanly
            for _ in range(5):
                QCoreApplication.processEvents()
                time.sleep(0.025)

        total_sec = time.perf_counter() - t_start
        assert total_sec < 10.0, f"5 bullet positions took too long: {total_sec:.2f}s"
    finally:
        controller.stop()
        engine.close()


def test_compact_hud_modes_hide_keeps_overlay_and_live_overlay_settings(qapp, tmp_path: Path):
    """Verify compact HUD width, Mini Pill collapse, Hide-HUD keeping overlay active,
    Speed Presets, and ALL live overlay settings working immediately."""
    cfg = AppConfig(
        overlay=OverlayConfig(enabled=True, opacity=0.90, num_arrows=1),
        engine=EngineConfig(stockfish_path=str(STOCKFISH_PATH), depth=14, multipv=1),
    )

    class _StubEngine:
        engine_name = "Stockfish 19"
        def update_config(self, _c): pass
        def cancel_current(self): pass
        def close(self): pass

    class _StubCapturer:
        def list_monitors(self): return [MonitorInfo(0, 0, 0, 1600, 900)]
        def close_thread(self): pass

    settings_suppressions: list[float] = []
    applied_configs: list[tuple[AppConfig, bool]] = []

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
        def notify_overlay_settings_changed(self, settle_ms=380.0):
            settings_suppressions.append(settle_ms)
        def set_manual_region(self, r): pass
        def apply_config(self, c, reanalyze=False):
            applied_configs.append((c, reanalyze))

    win = MainWindow(
        cfg,
        _StubCapturer(),  # type: ignore[arg-type]
        _StubController(),  # type: ignore[arg-type]
        _StubEngine(),  # type: ignore[arg-type]
        config_path=tmp_path / "hud.json",
        enable_system_integrations=False,
    )
    win.show()
    QCoreApplication.processEvents()

    # 1. Compact width fits comfortably in side margin of 1600x900 screen!
    assert win.width() == HUD_WIDTH <= 300

    # Push board detection + analysis
    det = BoardDetection(BoardRect(432, 71, 816, 816), 0.99, (238, 238, 210), (118, 150, 86))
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
        depth=14,
        is_final=True,
        lines=(EngineLine(1, ("e2e4", "e7e5"), ("e4", "e5"), 35, None, 14),),
    )
    win._on_state_updated(st, det)
    win._on_analysis_updated(analysis)
    QCoreApplication.processEvents()
    assert win.overlay.isVisible()

    # 2. Mini Pill collapse & expand
    expanded_h = win.height()
    win.toggle_compact_mode()
    QCoreApplication.processEvents()
    assert win._config.ui.compact_mode is True
    assert win.height() <= 54
    assert win._pill_move_lbl.text() == "e4"
    win.toggle_compact_mode()
    QCoreApplication.processEvents()
    assert win._config.ui.compact_mode is False
    assert win.height() >= expanded_h - 10

    # 3. Hiding HUD keeps OverlayWindow visible & active!
    win.toggle_hud_visibility()
    QCoreApplication.processEvents()
    assert not win.isVisible()
    assert win.overlay.isVisible()
    win.toggle_hud_visibility()
    QCoreApplication.processEvents()
    assert win.isVisible()

    # 4. ALL Overlay settings apply live, keep overlay unblanked, and auto-bump MultiPV!
    win.overlay.clear_drawings()  # Even if previously cleared during scan...
    win._opacity_slider.setValue(65)
    assert win._config.overlay.opacity == 0.65
    assert win.overlay._config.opacity == 0.65
    assert win.overlay._cleared_for_scan is False
    assert len(settings_suppressions) >= 1

    # Selecting Top 3 Arrows while MultiPV==1 must automatically bump engine MultiPV to 3!
    idx3 = win._arrows_combo.findData(3)
    win._arrows_combo.setCurrentIndex(idx3)
    assert win._config.overlay.num_arrows == 3
    assert win._config.engine.multipv == 3
    assert applied_configs[-1][1] is True  # triggered reanalyze for 3 lines!

    # Toggle style & checkboxes
    win._style_combo.setCurrentIndex(win._style_combo.findData("flat"))
    win._cb_highlights.setChecked(False)
    win._cb_eval_bar.setChecked(False)
    win._cb_move_pill.setChecked(False)
    win._cb_threat.setChecked(False)
    win._cb_brackets.setChecked(False)
    win._cb_knight_l.setChecked(False)
    assert win.overlay._config.arrow_style == "flat"
    assert win.overlay._config.show_square_highlights is False
    assert win.overlay._config.show_eval_bar is False
    assert win.overlay._config.show_move_pill is False
    assert win.overlay._config.show_threat_arrow is False
    assert win.overlay._config.show_corner_brackets is False
    assert win.overlay._config.knight_l_arrows is False

    # 5. Live Sample Preview toggle shows sample arrows and cleanly restores on toggle off
    win._preview_ov_btn.setChecked(True)
    assert win._preview_active is True
    assert win.overlay._analysis is not None and len(win.overlay._analysis.lines) == 3
    win._preview_ov_btn.setChecked(False)
    assert win._preview_active is False
    assert win.overlay._analysis == analysis

    # 6. Speed presets configure 60Hz scan interval, movetime, depth, multipv
    win._apply_speed_preset("bullet")
    assert win._config.vision.scan_interval_ms == 16
    assert win._config.engine.movetime_ms == 140
    assert win._config.engine.use_movetime is True
    win._apply_speed_preset("deep")
    assert win._config.engine.depth == 18
    assert win._config.engine.use_movetime is False
    assert win._config.engine.multipv == 3

    win.close()


def test_global_hotkey_manager_lifecycle(qapp):
    hk = GlobalHotkeyManager(qapp)
    hk.register_all()
    hk.unregister_all()
