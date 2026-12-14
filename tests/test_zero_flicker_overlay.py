"""Comprehensive zero-flicker and high-reliability regression tests for the external overlay pipeline."""

from __future__ import annotations

import time

import chess
import cv2
import numpy as np
from PySide6.QtCore import QCoreApplication, QObject, Qt, Slot

from chess_overlay.capture.screen_capture import _DxgiRegionGrabber
from chess_overlay.config import AppConfig, OverlayConfig
from chess_overlay.engine.stockfish_engine import StockfishEngine
from chess_overlay.models import AnalysisResult, BoardDetection, BoardRect, EngineLine
from chess_overlay.pipeline.controller import PipelineController
from chess_overlay.ui.overlay_window import OverlayWindow
from chess_overlay.vision.board_detector import BoardDetector
from chess_overlay.vision.piece_classifier import PieceClassifier

from .conftest import MODEL_PATH, STOCKFISH_PATH, embed_board_in_desktop, render_board_bgr
from .test_audit2_regressions import _DwmCompositingCapturer


def _tint_square_bgr(
    board_bgr: np.ndarray,
    r: int,
    c: int,
    bgr_color: tuple[float, float, float],
    alpha: float,
) -> None:
    sq = board_bgr.shape[0] // 8
    y0, x0 = r * sq, c * sq
    patch = board_bgr[y0 : y0 + sq, x0 : x0 + sq].astype(np.float32)
    tint = np.array(bgr_color, dtype=np.float32)
    board_bgr[y0 : y0 + sq, x0 : x0 + sq] = np.clip(patch * (1.0 - alpha) + tint * alpha, 0, 255).astype(np.uint8)


def _draw_legal_dot_bgr(board_bgr: np.ndarray, r: int, c: int, color: tuple[int, int, int] = (60, 75, 60)) -> None:
    sq = board_bgr.shape[0] // 8
    cx = int((c + 0.5) * sq)
    cy = int((r + 0.5) * sq)
    cv2.circle(board_bgr, (cx, cy), max(4, int(sq * 0.18)), color, -1, cv2.LINE_AA)


class _FullOverlayBridge(QObject):
    """Mirrors MainWindow's exact OverlayWindow <-> PipelineController wiring for realistic DWM tests."""

    def __init__(
        self,
        overlay: OverlayWindow,
        capturer: _DwmCompositingCapturer,
        controller: PipelineController,
    ) -> None:
        super().__init__()
        self.overlay = overlay
        self.capturer = capturer
        self.controller = controller
        self.clears: list[float] = []
        self.analyses: list[AnalysisResult] = []
        self.seen_fens: list[str] = []

    @Slot()
    def on_clear(self) -> None:
        self.clears.append(time.perf_counter())
        self.overlay.clear_drawings()
        self.capturer.sync_overlay(self.overlay)
        self.controller.notify_overlay_cleared()

    @Slot(object)
    def on_det(self, det) -> None:
        self.overlay.set_board_detection(det)
        self.capturer.sync_overlay(self.overlay)

    @Slot(object, object)
    def on_state(self, state, _det) -> None:
        self.seen_fens.append(state.fen.split()[0])

    @Slot(object)
    def on_anal(self, res: AnalysisResult) -> None:
        self.analyses.append(res)
        interior_changed = self.overlay.set_analysis(res, repaint_now=True)
        self.capturer.sync_overlay(self.overlay)
        if interior_changed:
            snap = self.overlay.render_board_interior_overlay(size=0)
            if snap is None:
                self.controller.set_overlay_interior_snapshot(None, None, None)
            else:
                self.controller.set_overlay_interior_snapshot(snap[0], snap[1], snap[2])
            self.controller.mark_overlay_updated(settle_ms=75.0)


def _wire_bridge(
    controller: PipelineController,
    bridge: _FullOverlayBridge,
) -> None:
    controller.clear_overlay_requested.connect(bridge.on_clear, Qt.ConnectionType.QueuedConnection)
    controller.board_detected.connect(bridge.on_det, Qt.ConnectionType.QueuedConnection)
    controller.state_updated.connect(bridge.on_state, Qt.ConnectionType.QueuedConnection)
    controller.analysis_updated.connect(bridge.on_anal, Qt.ConnectionType.QueuedConnection)


def _wait_for_settle(controller: PipelineController, timeout: float = 2.0) -> None:
    dl = time.perf_counter() + timeout
    while time.perf_counter() < dl:
        QCoreApplication.processEvents()
        with controller._lock:
            if (
                controller._mode == "WATCHING_LOCKED"
                and controller._composite_ref is not None
                and controller._comp_full_ref is not None
                and not controller._live_verify_active
            ):
                return
        time.sleep(0.01)


def test_full_multimove_dwm_game_has_zero_overlay_flickers(qapp):
    """Play a 6-ply game under a real DWM-composited opacity=1.0 overlay (including arrowed moves,
    Knight L-arrows, and diagonal arrows) and verify 100% accurate tracking with ZERO blank clears!"""
    board = chess.Board()
    # Include Stockfish-favored moves AND non-recommended moves + Knight L + diagonal Bishop
    moves = ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"]

    cfg = AppConfig()
    cfg.apply_speed_preset("bullet")
    cfg.overlay.enabled = True
    cfg.overlay.opacity = 1.0
    cfg.overlay.arrow_style = "glow"
    cfg.overlay.show_square_highlights = True
    cfg.overlay.show_threat_arrow = True
    cfg.overlay.show_corner_brackets = True
    cfg.engine.stockfish_path = str(STOCKFISH_PATH)
    cfg.engine.threads = 2
    cfg.engine.hash_mb = 32

    start_desk = embed_board_in_desktop(render_board_bgr(board.fen(), 512, style="cburnett"), 1280, 800, 260, 120)
    capturer = _DwmCompositingCapturer(start_desk)
    overlay = OverlayWindow(cfg.overlay)
    controller = PipelineController(
        cfg,
        capturer,  # type: ignore[arg-type]
        BoardDetector(160),
        PieceClassifier(MODEL_PATH, num_threads=2),
        StockfishEngine(cfg.engine),
    )
    controller.enable_clear_ack(True)
    bridge = _FullOverlayBridge(overlay, capturer, controller)
    _wire_bridge(controller, bridge)

    try:
        controller.start()
        dl = time.perf_counter() + 6.0
        while time.perf_counter() < dl and not bridge.analyses:
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert bridge.analyses, "Initial analysis did not arrive"
        _wait_for_settle(controller)
        clears_after_init = len(bridge.clears)

        for uci in moves:
            mv = chess.Move.from_uci(uci)
            fr, fc = 7 - chess.square_rank(mv.from_square), chess.square_file(mv.from_square)
            tr, tc = 7 - chess.square_rank(mv.to_square), chess.square_file(mv.to_square)
            board.push(mv)
            target_placement = board.board_fen()
            next_board = render_board_bgr(board.fen(), 512, style="cburnett", highlights=[(fr, fc), (tr, tc)])
            capturer.set_frame(embed_board_in_desktop(next_board, 1280, 800, 260, 120))

            dl_m = time.perf_counter() + 4.5
            while time.perf_counter() < dl_m:
                QCoreApplication.processEvents()
                if any(a.fen.split()[0] == target_placement and a.lines for a in bridge.analyses):
                    break
                time.sleep(0.015)

            assert target_placement in bridge.seen_fens, f"Move {uci} missed! seen={bridge.seen_fens}"
            assert any(
                a.fen.split()[0] == target_placement and a.lines for a in bridge.analyses
            ), f"Stockfish analysis for {uci} missed!"
            _wait_for_settle(controller)

        assert len(bridge.clears) == clears_after_init, (
            f"FLICKER REGRESSION: Multi-move game caused {len(bridge.clears) - clears_after_init} overlay blanks!"
        )
    finally:
        controller.enable_clear_ack(False)
        controller.stop()
        controller._engine.close()
        overlay.close()


def test_hover_clicks_legal_dots_drag_cancel_and_settle_dots_cause_zero_flickers(qapp):
    """Simulate every real-world flicker trigger seen in chess_overlay.log (hover highlights,
    single-square selection, 3..10 legal-move dots, clicking the arrowed piece itself, drag-and-cancel,
    and deselection) under a real DWM-composited opacity=1.0 overlay -> ZERO overlay blanking!"""
    # Active middlegame position with a Queen on d1 having many legal-move squares
    fen = "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQK2R w KQkq - 0 5"
    b = chess.Board(fen)
    base_board = render_board_bgr(fen, 512, style="cburnett")
    base_desk = embed_board_in_desktop(base_board, 1280, 800, 260, 120)

    cfg = AppConfig()
    cfg.apply_speed_preset("bullet")
    cfg.overlay.enabled = True
    cfg.overlay.opacity = 1.0
    cfg.overlay.arrow_style = "classic"
    cfg.overlay.show_square_highlights = True
    cfg.overlay.show_threat_arrow = True
    cfg.engine.stockfish_path = str(STOCKFISH_PATH)
    cfg.engine.threads = 2
    cfg.engine.hash_mb = 32

    capturer = _DwmCompositingCapturer(base_desk)
    overlay = OverlayWindow(cfg.overlay)
    controller = PipelineController(
        cfg,
        capturer,  # type: ignore[arg-type]
        BoardDetector(160),
        PieceClassifier(MODEL_PATH, num_threads=2),
        StockfishEngine(cfg.engine),
    )
    controller.enable_clear_ack(True)
    bridge = _FullOverlayBridge(overlay, capturer, controller)
    _wire_bridge(controller, bridge)

    try:
        controller.start()
        dl = time.perf_counter() + 6.0
        while time.perf_counter() < dl and not bridge.analyses:
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert bridge.analyses and bridge.analyses[-1].best_line is not None
        best_uci = bridge.analyses[-1].best_line.best_uci
        _wait_for_settle(controller)
        clears_before = len(bridge.clears)

        def _dwell(sec: float) -> None:
            t_end = time.perf_counter() + sec
            while time.perf_counter() < t_end:
                QCoreApplication.processEvents()
                time.sleep(0.012)

        # 1. Single-square strong hover highlight sustained for 260ms (old single_streak trigger!)
        b_hover = base_board.copy()
        _tint_square_bgr(b_hover, 6, 0, (40.0, 210.0, 245.0), 0.55)
        capturer.set_frame(embed_board_in_desktop(b_hover, 1280, 800, 260, 120))
        _dwell(0.28)

        # 2. Click White Queen on d1 (7,3) -> strong highlight + 8 legal-move dots (changed_multi=9!)
        b_qclick = base_board.copy()
        _tint_square_bgr(b_qclick, 7, 3, (40.0, 220.0, 245.0), 0.50)
        for rr, cc in ((6, 3), (6, 4), (5, 4), (4, 5), (3, 6), (2, 7), (5, 1), (4, 0)):
            _draw_legal_dot_bgr(b_qclick, rr, cc)
        capturer.set_frame(embed_board_in_desktop(b_qclick, 1280, 800, 260, 120))
        _dwell(0.26)

        # 3. Click the EXACT recommended arrowed piece + dot on its destination (touched_multi=2!)
        mv_best = chess.Move.from_uci(best_uci)
        b_from_r, b_from_c = 7 - chess.square_rank(mv_best.from_square), chess.square_file(mv_best.from_square)
        b_to_r, b_to_c = 7 - chess.square_rank(mv_best.to_square), chess.square_file(mv_best.to_square)
        b_arrow_click = base_board.copy()
        _tint_square_bgr(b_arrow_click, b_from_r, b_from_c, (40.0, 220.0, 245.0), 0.50)
        if b.piece_at(mv_best.to_square) is None:
            _draw_legal_dot_bgr(b_arrow_click, b_to_r, b_to_c)
        else:
            _tint_square_bgr(b_arrow_click, b_to_r, b_to_c, (40.0, 220.0, 245.0), 0.35)
        capturer.set_frame(embed_board_in_desktop(b_arrow_click, 1280, 800, 260, 120))
        _dwell(0.26)

        # 4. Deselect back to clean board
        capturer.set_frame(base_desk)
        _dwell(0.20)

        # 5. Lift a piece (remove pawn on a2 for 200ms like mid-drag) and drop it back on a2!
        b_drag = base_board.copy()
        sq = 512 // 8
        b_drag[6 * sq : 7 * sq, 0:sq] = (210, 238, 238)  # empty light square
        capturer.set_frame(embed_board_in_desktop(b_drag, 1280, 800, 260, 120))
        _dwell(0.22)
        capturer.set_frame(base_desk)
        _dwell(0.20)

        assert len(bridge.clears) == clears_before, (
            f"FLICKER REGRESSION: Hover/click/dots/drag caused {len(bridge.clears) - clears_before} overlay clears!"
        )

        # 6. Now play a REAL move (a2a3) and confirm it is STILL detected fast & reliably with ZERO clears!
        b.push_uci("a2a3")
        after_board = render_board_bgr(b.fen(), 512, style="cburnett", highlights=[(6, 0), (5, 0)])
        capturer.set_frame(embed_board_in_desktop(after_board, 1280, 800, 260, 120))
        target_after = b.board_fen()
        dl2 = time.perf_counter() + 4.0
        while time.perf_counter() < dl2 and target_after not in bridge.seen_fens:
            QCoreApplication.processEvents()
            time.sleep(0.015)

        assert target_after in bridge.seen_fens, f"Real move a2a3 missed after hover torture! seen={bridge.seen_fens}"
        assert len(bridge.clears) == clears_before, (
            f"FLICKER REGRESSION: Real move after hover caused {len(bridge.clears) - clears_before} clears!"
        )
    finally:
        controller.enable_clear_ack(False)
        controller.stop()
        controller._engine.close()
        overlay.close()


def test_overlay_alpha_headroom_interior_change_flag_and_dxgi_cache_invalidation(qapp):
    """Verify:
    1. Corner brackets stay strictly outside the 8x8 board & glow opacity=1.0 preserves alpha headroom.
    2. OverlayWindow.set_analysis returns interior_changed=False when only depth/eval change (no settle reset).
    3. _DxgiRegionGrabber.invalidate_cache drops stale cached full-output frames cleanly.
    """
    cfg = OverlayConfig(enabled=True, opacity=1.0, arrow_style="glow", num_arrows=2, show_square_highlights=True)
    ov = OverlayWindow(cfg)
    det = BoardDetection(BoardRect(200, 100, 512, 512), 0.99, (238, 238, 210), (118, 150, 86))
    ov.set_board_detection(det)

    a_d12 = AnalysisResult(
        fen=chess.STARTING_FEN,
        turn="w",
        white_at_bottom=True,
        depth=12,
        is_final=False,
        lines=(
            EngineLine(1, ("e2e4", "e7e5"), ("e4", "e5"), 32, None, 12),
            EngineLine(2, ("d2d4", "d7d5"), ("d4", "d5"), 28, None, 12),
        ),
    )
    a_d16_same_arrows = AnalysisResult(
        fen=chess.STARTING_FEN,
        turn="w",
        white_at_bottom=True,
        depth=16,
        is_final=True,
        lines=(
            EngineLine(1, ("e2e4", "e7e5"), ("e4", "e5"), 38, None, 16),
            EngineLine(2, ("d2d4", "d7d5"), ("d4", "d5"), 30, None, 16),
        ),
    )
    a_new_arrow = AnalysisResult(
        fen=chess.STARTING_FEN,
        turn="w",
        white_at_bottom=True,
        depth=16,
        is_final=True,
        lines=(
            EngineLine(1, ("g1f3", "g8f6"), ("Nf3", "Nf6"), 40, None, 16),
            EngineLine(2, ("e2e4", "e7e5"), ("e4", "e5"), 35, None, 16),
        ),
    )

    assert ov.set_analysis(a_d12) is True
    # Identical arrows (only depth/cp changed outside the board!) must NOT claim board interior changed
    assert ov.set_analysis(a_d16_same_arrows) is False
    # New arrow MUST report interior changed
    assert ov.set_analysis(a_new_arrow) is True

    snap = ov.render_board_interior_overlay(size=256)
    assert snap is not None
    alpha_u8, bgr_u8, touch_mask = snap
    assert alpha_u8.shape == (256, 256)
    assert bgr_u8.shape == (256, 256, 3)
    assert touch_mask.shape == (8, 8)
    # Single-layer board-interior compositing caps max alpha <= 204/255 (~80%) even at glow + opacity=1.0
    assert int(alpha_u8.max()) <= 206, f"Glow alpha saturated too high: {int(alpha_u8.max())}"
    # Corner squares unrelated to g1->f3 / e2->e4 / g8->f6 must be clean (no corner-bracket bleed!)
    assert bool(touch_mask[0, 0]) is False
    assert bool(touch_mask[7, 0]) is False
    ov.close()

    # Verify _DxgiRegionGrabber.invalidate_cache clears cached frames so post-clear grabs never reuse stale data
    grabber = _DxgiRegionGrabber.__new__(_DxgiRegionGrabber)
    grabber._disabled = False
    grabber._dxcam = object()
    grabber._outputs = [(0, 0, 0, 0, 1600, 900)]
    grabber._failed_keys = set()
    grabber._last_frames = {(0, 0): np.zeros((900, 1600, 3), dtype=np.uint8)}
    grabber._logged_active = True
    grabber.invalidate_cache()
    assert grabber._last_frames == {}


def test_settle_window_dots_zero_flicker_and_dpr_shift_bounded_fallback(qapp):
    """Verify:
    1. Clicking a piece (legal-move dots on untouched squares) DURING the overlay paint settle
       window causes ZERO overlay clears (fixes the 49 settle_untouched flickers from logs!).
    2. Even under a worst-case 100%-opaque external artifact covering an arrowed destination square
       where unblending cannot see through, bounded fallback detects the move in <=1 clean scan
       and NEVER enters a flicker loop on a stationary lifted piece!
    """
    fen0 = "7k/8/8/8/p2b4/6p1/P3r3/7K w - - 0 1"
    b0 = chess.Board(fen0)
    b1 = b0.copy()
    b1.push_uci("a2a3")
    board0 = render_board_bgr(fen0, 512, light_rgb=(122, 134, 150), dark_rgb=(68, 78, 94), style="cburnett")
    board1 = render_board_bgr(b1.fen(), 512, light_rgb=(122, 134, 150), dark_rgb=(68, 78, 94), style="cburnett")
    desk0 = embed_board_in_desktop(board0, 1280, 800, 260, 120)
    desk1 = embed_board_in_desktop(board1, 1280, 800, 260, 120)

    cfg = AppConfig()
    cfg.apply_speed_preset("bullet")
    cfg.overlay.enabled = True
    cfg.overlay.opacity = 1.0
    cfg.overlay.arrow_style = "glow"
    cfg.engine.stockfish_path = str(STOCKFISH_PATH)
    cfg.engine.threads = 2
    cfg.engine.hash_mb = 32

    capturer = _DwmCompositingCapturer(desk0)
    overlay = OverlayWindow(cfg.overlay)
    controller = PipelineController(
        cfg,
        capturer,  # type: ignore[arg-type]
        BoardDetector(160),
        PieceClassifier(MODEL_PATH, num_threads=2),
        StockfishEngine(cfg.engine),
    )
    controller.enable_clear_ack(True)
    bridge = _FullOverlayBridge(overlay, capturer, controller)
    _wire_bridge(controller, bridge)

    try:
        controller.start()
        dl = time.perf_counter() + 5.0
        while time.perf_counter() < dl and not bridge.analyses:
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert bridge.analyses
        _wait_for_settle(controller)
        clears_before = len(bridge.clears)

        # Force an active settle window (comp_ref=None) and immediately paint 5 legal-move dots
        # on untouched squares (mimics clicking a piece right while a new arrow is settling!)
        controller.mark_overlay_updated(settle_ms=180.0)
        board_dots = board0.copy()
        for rr, cc in ((2, 2), (2, 4), (3, 3), (4, 5), (5, 4)):
            _draw_legal_dot_bgr(board_dots, rr, cc, color=(200, 210, 180))
        capturer.set_frame(embed_board_in_desktop(board_dots, 1280, 800, 260, 120))

        t_end = time.perf_counter() + 0.35
        while time.perf_counter() < t_end:
            QCoreApplication.processEvents()
            time.sleep(0.012)

        assert len(bridge.clears) == clears_before, (
            f"FLICKER REGRESSION: Dots during settle caused {len(bridge.clears) - clears_before} clears!"
        )

        # Restore clean board0 and wait for settle
        capturer.set_frame(desk0)
        _wait_for_settle(controller)
        assert len(bridge.clears) == clears_before

        # Now simulate an extreme unblend-failure scenario: remove alpha map completely AND lift the
        # pawn on a2 (stationary lifted piece on a touched square for 0.65s!) -> must NEVER flicker-loop!
        with controller._lock:
            controller._overlay_alpha_u8 = None
            controller._overlay_bgr_u8 = None
        board_lifted = board0.copy()
        sq = 512 // 8
        board_lifted[6 * sq : 7 * sq, 0:sq] = (150, 134, 122)  # empty a2 while arrow covers a2->a3
        capturer.set_frame(embed_board_in_desktop(board_lifted, 1280, 800, 260, 120))

        t_hold = time.perf_counter() + 0.70
        while time.perf_counter() < t_hold:
            QCoreApplication.processEvents()
            time.sleep(0.015)

        # Bounded fallback may check AT MOST once (0 or 1), NEVER a multi-clear flicker loop!
        assert (len(bridge.clears) - clears_before) <= 1, (
            f"FLICKER LOOP: Stationary lifted piece over arrow triggered {len(bridge.clears) - clears_before} clears!"
        )

        # Now drop the pawn onto a3 (completing legal move a2a3) -> MUST still be detected reliably!
        capturer.set_frame(desk1)
        expected = b1.board_fen()
        dl2 = time.perf_counter() + 4.0
        while time.perf_counter() < dl2 and expected not in bridge.seen_fens:
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert expected in bridge.seen_fens, f"Move a2a3 missed after bounded fallback! seen={bridge.seen_fens}"
    finally:
        controller.enable_clear_ack(False)
        controller.stop()
        controller._engine.close()
        overlay.close()


def _paint_wizard_hat_on_square(board_bgr: np.ndarray, r: int, c: int) -> None:
    """Paint a vivid RoChess-style purple wizard hat with yellow band onto piece at (r, c),
    protruding into (r - 1, c) so the real ONNX CNN genuinely misclassifies the hatted King."""
    sq = board_bgr.shape[0] // 8
    cx = int((c + 0.5) * sq)
    top_y = r * sq
    # Hat brim covering the upper crown/cross of the King (matches RoChess wizard-hat proportions)
    cv2.ellipse(
        board_bgr,
        (cx, top_y + int(sq * 0.44)),
        (int(sq * 0.39), int(sq * 0.13)),
        0,
        0,
        360,
        (205, 85, 130),  # purple-violet BGR
        -1,
        cv2.LINE_AA,
    )
    cv2.ellipse(
        board_bgr,
        (cx, top_y + int(sq * 0.44)),
        (int(sq * 0.39), int(sq * 0.13)),
        0,
        0,
        360,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
    # Yellow band
    cv2.rectangle(
        board_bgr,
        (cx - int(sq * 0.25), top_y + int(sq * 0.30)),
        (cx + int(sq * 0.25), top_y + int(sq * 0.41)),
        (40, 215, 245),
        -1,
    )
    # Tall pointy cone protruding into (r - 1, c)
    pts = np.array(
        [
            [cx - int(sq * 0.27), top_y + int(sq * 0.34)],
            [cx + int(sq * 0.27), top_y + int(sq * 0.34)],
            [cx + int(sq * 0.16), max(0, top_y - int(sq * 0.22))],
            [cx - int(sq * 0.08), max(0, top_y + int(sq * 0.02))],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(board_bgr, [pts], (210, 75, 120), cv2.LINE_AA)
    cv2.polylines(board_bgr, [pts], True, (20, 20, 20), 2, cv2.LINE_AA)


def test_hatted_cosmetic_king_tracks_cold_start_and_moves_with_zero_flicker(qapp):
    """End-to-end visual regression for RoChess! cosmetic King hats:
    1. Cold-starts on the exact endgame with a purple wizard hat painted onto Black King e7.
    2. Tracks 37. Rc7+ (hatted King stays on e7) with ZERO overlay flickers.
    3. Tracks 37... Ke6 (hatted King moves onto dark square e6 with hat tip in e7) with ZERO flickers!
    """
    b0 = chess.Board("8/p3k1pp/2R2p2/2Pr4/1p4P1/1P6/P4PP1/5K2 w - - 0 1")
    b1 = b0.copy()
    b1.push_uci("c6c7")
    b2 = b1.copy()
    b2.push_uci("e7e6")

    def _render_hatted(board_obj: chess.Board, hl_squares: tuple[tuple[int, int], ...] = ()) -> np.ndarray:
        img = render_board_bgr(board_obj.fen(), 512, style="cburnett")
        for hr, hc in hl_squares:
            _tint_square_bgr(img, hr, hc, (220, 175, 195), alpha=0.45)
        ksq = board_obj.king(chess.BLACK)
        assert ksq is not None
        kr, kc = 7 - chess.square_rank(ksq), chess.square_file(ksq)
        _paint_wizard_hat_on_square(img, kr, kc)
        return img

    board0_img = _render_hatted(b0, hl_squares=((3, 3), (5, 3)))
    board1_img = _render_hatted(b1, hl_squares=((2, 2), (1, 2)))
    board2_img = _render_hatted(b2, hl_squares=((1, 4), (2, 4)))

    # Confirm the painted wizard hat genuinely fools the raw ONNX CNN (realistic test!)
    clf = PieceClassifier(MODEL_PATH, num_threads=2)
    raw_check = clf.classify_board(board0_img)
    assert raw_check.grid[1][4] != "k", "Test setup: painted hat should perturb raw CNN King prediction"

    cfg = AppConfig()
    cfg.apply_speed_preset("bullet")
    cfg.overlay.enabled = True
    cfg.overlay.opacity = 1.0
    cfg.overlay.arrow_style = "glow"
    cfg.overlay.show_square_highlights = True
    cfg.overlay.show_threat_arrow = True
    cfg.engine.stockfish_path = str(STOCKFISH_PATH)
    cfg.engine.threads = 2
    cfg.engine.hash_mb = 32

    desk0 = embed_board_in_desktop(board0_img, 1280, 800, 260, 120)
    desk1 = embed_board_in_desktop(board1_img, 1280, 800, 260, 120)
    desk2 = embed_board_in_desktop(board2_img, 1280, 800, 260, 120)

    capturer = _DwmCompositingCapturer(desk0)
    overlay = OverlayWindow(cfg.overlay)
    controller = PipelineController(
        cfg,
        capturer,  # type: ignore[arg-type]
        BoardDetector(160),
        clf,
        StockfishEngine(cfg.engine),
    )
    controller.enable_clear_ack(True)
    bridge = _FullOverlayBridge(overlay, capturer, controller)
    _wire_bridge(controller, bridge)

    try:
        controller.start()
        dl = time.perf_counter() + 6.0
        while time.perf_counter() < dl and (b0.board_fen() not in bridge.seen_fens or not bridge.analyses):
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert b0.board_fen() in bridge.seen_fens, f"Cold-start hatted King failed! seen={bridge.seen_fens}"
        assert bridge.analyses, "Initial Stockfish analysis did not arrive"
        _wait_for_settle(controller)
        clears_after_init = len(bridge.clears)

        for label, desk_next, board_next in (("37. Rc7+", desk1, b1), ("37... Ke6", desk2, b2)):
            capturer.set_frame(desk_next)
            exp_p = board_next.board_fen()
            dl_m = time.perf_counter() + 4.5
            while time.perf_counter() < dl_m and exp_p not in bridge.seen_fens:
                QCoreApplication.processEvents()
                time.sleep(0.015)
            assert exp_p in bridge.seen_fens, f"Failed to track {label}! seen={bridge.seen_fens}"
            _wait_for_settle(controller)

        assert len(bridge.clears) == clears_after_init, (
            f"FLICKER REGRESSION on hatted-King moves: {len(bridge.clears) - clears_after_init} clears!"
        )
    finally:
        controller.enable_clear_ack(False)
        controller.stop()
        controller._engine.close()
        overlay.close()
