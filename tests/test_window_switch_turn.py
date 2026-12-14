"""Regression tests for window-switch turn continuity, same-tint click highlights, and live self-heal."""

from __future__ import annotations

import time

import chess
import numpy as np
from PySide6.QtCore import QCoreApplication

from chess_overlay.config import AppConfig
from chess_overlay.engine.stockfish_engine import StockfishEngine
from chess_overlay.models import PieceClassification
from chess_overlay.pipeline.controller import PipelineController
from chess_overlay.ui.overlay_window import OverlayWindow
from chess_overlay.vision.board_detector import BoardDetector, detect_highlight_layers, detect_highlighted_squares
from chess_overlay.vision.piece_classifier import PieceClassifier
from chess_overlay.vision.state_tracker import StateTracker, _infer_turn_from_highlights

from .conftest import MODEL_PATH, STOCKFISH_PATH, embed_board_in_desktop, render_board_bgr
from .test_audit2_regressions import _DwmCompositingCapturer
from .test_state_tracker import _board_to_classification
from .test_zero_flicker_overlay import _FullOverlayBridge, _tint_square_bgr, _wait_for_settle, _wire_bridge


def test_suspend_board_lock_preserves_turn_across_0_1_2_3_ply_window_switches():
    """Switching windows (suspend_board_lock) must preserve exact turn & castling across 0/1/2/3 plies
    even with ZERO highlights, while still resetting cleanly on a new game or explicit reset()."""
    # 1. White perspective: 1. e4 (Black to move), switch away, 0 moves -> MUST stay Black to move!
    t = StateTracker(stability_frames=1)
    b = chess.Board()
    assert t.update(_board_to_classification(b, white_at_bottom=True)) is not None
    b.push_uci("e2e4")
    st_e4 = t.update(_board_to_classification(b, white_at_bottom=True))
    assert st_e4 is not None and st_e4.turn == "b"

    t.suspend_board_lock()
    assert t.current_state is None

    # Return with 0 moves and NO highlights -> must restore Black to move (NOT default to White!)
    st_back0 = t.update(_board_to_classification(b, white_at_bottom=True), highlighted_squares=())
    assert st_back0 is not None
    assert st_back0.turn == "b", f"0-ply window switch lost Black's turn: {st_back0.fen}"
    assert st_back0.fen.split()[:4] == b.fen().split()[:4]

    # 2. Switch away again while Black plays reversible 1... Nf6 with NO highlights -> White to move!
    t.suspend_board_lock()
    b.push_uci("g8f6")
    st_back1 = t.update(_board_to_classification(b, white_at_bottom=True), highlighted_squares=())
    assert st_back1 is not None
    assert st_back1.turn == "w", f"1-ply opponent move during window switch got wrong turn: {st_back1.fen}"
    assert st_back1.last_move_uci == "g8f6"
    assert st_back1.fen.split()[:3] == b.fen().split()[:3]

    # 3. Switch away while White plays 2. e5 and Black replies 2... Nd5 (2-ply, no highlights) -> White!
    t.suspend_board_lock()
    b.push_uci("e4e5")
    b.push_uci("f6d5")
    st_back2 = t.update(_board_to_classification(b, white_at_bottom=True), highlighted_squares=())
    assert st_back2 is not None
    assert st_back2.turn == "w"
    assert st_back2.fen.split()[:3] == b.fen().split()[:3]

    # 4. Switch away while 3 plies occur (3. d4 d6 4. Nf3, no highlights) -> Black to move!
    t.suspend_board_lock()
    b.push_uci("d2d4")
    b.push_uci("d7d6")
    b.push_uci("g1f3")
    st_back3 = t.update(_board_to_classification(b, white_at_bottom=True), highlighted_squares=())
    assert st_back3 is not None
    assert st_back3.turn == "b", f"3-ply sequence during window switch lost turn: {st_back3.fen}"

    # 5. Playing as BLACK (white_at_bottom=False): after 1. d4 d5 (White's turn), switch away & back
    tb = StateTracker(stability_frames=1)
    bb = chess.Board()
    assert tb.update(_board_to_classification(bb, white_at_bottom=False)) is not None
    bb.push_uci("d2d4")
    assert tb.update(_board_to_classification(bb, white_at_bottom=False)) is not None
    bb.push_uci("d7d5")
    st_b_d5 = tb.update(_board_to_classification(bb, white_at_bottom=False))
    assert st_b_d5 is not None and st_b_d5.turn == "w" and st_b_d5.white_at_bottom is False

    tb.suspend_board_lock()
    # Return before White moves (0-ply, no highlights) -> MUST stay White to move (NOT guess Black!)
    st_b_0 = tb.update(_board_to_classification(bb, white_at_bottom=False), highlighted_squares=())
    assert st_b_0 is not None and st_b_0.turn == "w" and st_b_0.white_at_bottom is False

    # Switch away while White plays 2. c4 (1-ply, no highlights) -> MUST flip to Black to move!
    tb.suspend_board_lock()
    bb.push_uci("c2c4")
    st_b_1 = tb.update(_board_to_classification(bb, white_at_bottom=False), highlighted_squares=())
    assert st_b_1 is not None and st_b_1.turn == "b" and st_b_1.last_move_uci == "c2c4"

    # 6. Switching to a brand-new starting game as the OPPOSITE color resets cleanly!
    tb.suspend_board_lock()
    b_new = chess.Board()
    st_new = tb.update(_board_to_classification(b_new, white_at_bottom=True))
    assert st_new is not None
    assert st_new.white_at_bottom is True
    assert st_new.turn == "w"
    assert "KQkq" in st_new.fen

    # 7. Explicit reset() must clear suspended memory completely (does NOT resume old turn!)
    t_hard = StateTracker(stability_frames=1)
    bh = chess.Board()
    t_hard.update(_board_to_classification(bh, white_at_bottom=True))
    bh.push_uci("e2e4")
    t_hard.update(_board_to_classification(bh, white_at_bottom=True))
    t_hard.suspend_board_lock()
    t_hard.reset()
    # Without suspended memory and without highlights, cold start falls back to white_at_bottom='w'
    st_after_hard = t_hard.update(_board_to_classification(bh, white_at_bottom=True), highlighted_squares=())
    assert st_after_hard is not None and st_after_hard.turn == "w"


def test_same_tint_3_square_chesscom_refocus_click_and_subtle_brown_highlights():
    """Verify:
    1. Subtle yellow highlight on Chess.com/Lichess Brown light squares + wide Merida piece bases is detected.
    2. Clicking own dark-square piece in the EXACT SAME yellow tint while opponent's last move landed on a
       light square (3 yellow squares total!) NEVER drops the true destination square or inverts turn!
    """
    light, dark = (240, 217, 181), (181, 136, 99)

    # Part 1: Subtle yellow highlight on Merida brown theme (g1 light (7,6) -> f3 dark (5,5) & light-light)
    fen_subtle = "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2"
    bgr_s = render_board_bgr(fen_subtle, 512, light_rgb=light, dark_rgb=dark, style="merida").copy()
    # Subtle yellow RGB (245, 246, 130) -> BGR (130, 246, 245) at alpha=0.35 (light-sq delta ~20.6)
    _tint_square_bgr(bgr_s, 7, 6, (130.0, 246.0, 245.0), 0.35)  # g1 (light)
    _tint_square_bgr(bgr_s, 5, 5, (130.0, 246.0, 245.0), 0.35)  # f3 (dark)
    hls_s, pm_s = detect_highlight_layers(bgr_s, light, dark)
    assert set(hls_s[:2]) == {(7, 6), (5, 5)}, f"Subtle brown highlight missed on Merida: {hls_s}"
    assert pm_s == ()
    assert _infer_turn_from_highlights(_board_to_classification(chess.Board(fen_subtle)).grid, hls_s, True) == "b"

    # Part 2: 3 same-tint yellow squares (opponent moved dark->light e7(1,4 dark) -> e6(2,4 light),
    # AND user clicked own White Bishop on d6(2,3 dark) in the EXACT SAME yellow to refocus window!).
    # Previously, dark+dark (1,4)+(2,3) had 2x larger di+dj than dark+light (1,4)+(2,4) and dropped (2,4),
    # making Bd6 look like it moved from e7 and INVERTING turn from 'w' to 'b'!
    fen_3y = "rnbqkbnr/pppp1ppp/3Bp3/8/4P3/8/PPPP1PPP/RN1QKBNR w KQkq - 0 4"
    bgr_3y = render_board_bgr(fen_3y, 512, light_rgb=light, dark_rgb=dark, style="cburnett").copy()
    yellow_bgr = (51.0, 255.0, 255.0)
    _tint_square_bgr(bgr_3y, 1, 4, yellow_bgr, 0.50)  # e7 (dark, empty)
    _tint_square_bgr(bgr_3y, 2, 4, yellow_bgr, 0.50)  # e6 (light, Black pawn)
    _tint_square_bgr(bgr_3y, 2, 3, yellow_bgr, 0.50)  # d6 (dark, clicked own White Bishop)

    hls_3y = detect_highlighted_squares(bgr_3y, light, dark)
    assert {(1, 4), (2, 4), (2, 3)}.issubset(set(hls_3y)), f"Same-tint 3rd square dropped: {hls_3y}"
    grid_3y = _board_to_classification(chess.Board(fen_3y)).grid
    # Both (e7->e6, Black pawn) and (e7->d6, White bishop) are geometrically plausible -> MUST return None, NOT 'b'!
    inferred_ambig = _infer_turn_from_highlights(grid_3y, hls_3y, white_at_bottom=True)
    assert inferred_ambig != "b", f"Same-tint clicked own piece inverted turn to Black! hls={hls_3y}"

    # Part 3: 3 same-tint yellow squares where clicked own piece (Queen on d1 (7,3 dark)) CANNOT reach e7 (1,4 dark):
    # All 3 yellow squares are kept -> geometry uniquely identifies Black's e7->e6 -> returns exact 'w'!
    fen_3y_uniq = "rnbqkbnr/pppp1ppp/4p3/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"
    bgr_3y_u = render_board_bgr(fen_3y_uniq, 512, light_rgb=light, dark_rgb=dark, style="cburnett").copy()
    _tint_square_bgr(bgr_3y_u, 1, 4, yellow_bgr, 0.50)  # e7 (dark, empty)
    _tint_square_bgr(bgr_3y_u, 2, 4, yellow_bgr, 0.50)  # e6 (light, Black pawn)
    _tint_square_bgr(bgr_3y_u, 7, 3, yellow_bgr, 0.50)  # d1 (dark, clicked own White Queen)
    hls_3y_u = detect_highlighted_squares(bgr_3y_u, light, dark)
    assert {(1, 4), (2, 4), (7, 3)}.issubset(set(hls_3y_u))
    assert _infer_turn_from_highlights(_board_to_classification(chess.Board(fen_3y_uniq)).grid, hls_3y_u, True) == "w"


def test_partial_occlusion_popup_castling_highlight_and_suspended_premove():
    """Verify:
    1. Transient 4-square small popup occlusion (no Kings covered) does NOT corrupt board or turn.
    2. Castling move auto-corrects turn with Lichess (e8, h8) highlight convention.
    3. Suspending & returning while holding a Chess.com red queued premove preserves pre-premove state & turn.
    """
    # 1. Small popup covering a8, b8, a7, b7 (4 pieces -> '.') for 3 consecutive frames
    t = StateTracker(stability_frames=1)
    b = chess.Board()
    t.update(_board_to_classification(b))
    b.push_uci("e2e4")
    st_ok = t.update(_board_to_classification(b))
    assert st_ok is not None and st_ok.turn == "b"

    occl = [list(row) for row in st_ok.grid]
    for r, c in ((0, 0), (0, 1), (1, 0), (1, 1)):
        occl[r][c] = "."
    occl_cls = PieceClassification(
        grid=tuple(tuple(r) for r in occl),
        confidences=st_ok.confidences,
        mean_confidence=0.96,
        min_confidence=0.90,
        inference_ms=5.0,
    )
    for _ in range(3):
        assert t.update(occl_cls) is None, "Transient 4-square popup disappearance committed too early!"
    assert t.current_state is not None and t.current_state.turn == "b"

    # 2. Castling auto-correction in 2b with Lichess (e8, h8) highlight convention
    t_cast = StateTracker(stability_frames=1)
    b_cast = chess.Board("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4")
    # Force wrong chess-confirmed turn ('w') via cold start + fake move check or starting board sequence
    b_wrong = b_cast.copy()
    b_wrong.turn = chess.WHITE
    st_w = t_cast.update(_board_to_classification(b_wrong))
    assert st_w is not None and st_w.turn == "w"
    t_cast._turn_confirmed_by_chess = True  # Even if previously chess-confirmed!
    b_cast.push_uci("e8g8")
    # Lichess highlights original King e8 (0,4) + original Rook h8 (0,7)
    st_c = t_cast.update(_board_to_classification(b_cast), highlighted_squares=[(0, 4), (0, 7)])
    assert st_c is not None and st_c.turn == "w" and st_c.last_move_uci == "e8g8"

    # 3. Alt-Tab away & back while holding a Chess.com red queued premove
    t_pm = StateTracker(stability_frames=1)
    bp = chess.Board()
    t_pm.update(_board_to_classification(bp))
    bp.push_uci("e2e4")
    st_p_e4 = t_pm.update(_board_to_classification(bp), highlighted_squares=[(6, 4), (4, 4)])
    assert st_p_e4 is not None and st_p_e4.turn == "b"
    t_pm.suspend_board_lock()
    bp_q = bp.copy()
    bp_q.turn = chess.WHITE
    bp_q.push_uci("g1f3")
    st_resumed_pm = t_pm.update(
        _board_to_classification(bp_q),
        highlighted_squares=[(6, 4), (4, 4)],
        premove_squares=[(7, 6), (5, 5)],
    )
    assert st_resumed_pm is not None
    assert st_resumed_pm.fen == st_p_e4.fen and st_resumed_pm.turn == "b"


def test_end_to_end_dwm_window_switch_while_opponent_moves_and_live_self_heal(qapp):
    """End-to-end PipelineController + DWM overlay + real ONNX CNN + Stockfish:
    1. Play 1. e4 -> Black to move.
    2. Switch to another app window (desktop blank -> forces _drop_board_lock -> SEARCHING).
    3. Return to chess window with 0 moves and NO highlights -> MUST keep Black to move!
    4. Switch away again while opponent plays reversible 1... Nf6 with NO highlights, return ->
       MUST track 1... Nf6 and output WHITE to move!
    5. Verify live Branch 5A self-heal: cold-start mid-game with NO highlights (guesses 'w'),
       then last-move highlights appear on the unchanged board -> heals to 'b' with ZERO overlay clears!
    """
    light, dark = (240, 217, 181), (181, 136, 99)
    b_start = chess.Board()
    b_e4 = b_start.copy()
    b_e4.push_uci("e2e4")
    b_nf6 = b_e4.copy()
    b_nf6.push_uci("g8f6")

    other_window = np.full((800, 1280, 3), 36, dtype=np.uint8)
    desk_start = embed_board_in_desktop(render_board_bgr(b_start.fen(), 512, light_rgb=light, dark_rgb=dark), 1280, 800, 260, 120)
    desk_e4_nohl = embed_board_in_desktop(render_board_bgr(b_e4.fen(), 512, light_rgb=light, dark_rgb=dark), 1280, 800, 260, 120)
    desk_e4_hl = embed_board_in_desktop(
        render_board_bgr(b_e4.fen(), 512, light_rgb=light, dark_rgb=dark, highlights=[(6, 4), (4, 4)]),
        1280,
        800,
        260,
        120,
    )
    desk_nf6_nohl = embed_board_in_desktop(render_board_bgr(b_nf6.fen(), 512, light_rgb=light, dark_rgb=dark), 1280, 800, 260, 120)

    cfg = AppConfig()
    cfg.apply_speed_preset("bullet")
    cfg.overlay.enabled = True
    cfg.overlay.opacity = 1.0
    cfg.engine.stockfish_path = str(STOCKFISH_PATH)
    cfg.engine.threads = 2
    cfg.engine.hash_mb = 32

    capturer = _DwmCompositingCapturer(desk_start)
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
    seen_full_fens: list[str] = []
    controller.state_updated.connect(lambda st, _d: seen_full_fens.append(st.fen))
    _wire_bridge(controller, bridge)

    try:
        controller.start()
        dl = time.perf_counter() + 6.0
        while time.perf_counter() < dl and not bridge.analyses:
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert bridge.analyses
        _wait_for_settle(controller)

        # 1. Play 1. e4 -> Black to move
        capturer.set_frame(desk_e4_nohl)
        dl1 = time.perf_counter() + 4.5
        while time.perf_counter() < dl1 and not any(f.startswith(b_e4.board_fen() + " b") for f in seen_full_fens):
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert any(f.startswith(b_e4.board_fen() + " b") for f in seen_full_fens)
        _wait_for_settle(controller)

        # 2. Switch to another app window -> wait until board lock drops to SEARCHING!
        capturer.set_frame(other_window)
        dl_drop = time.perf_counter() + 3.0
        while time.perf_counter() < dl_drop:
            QCoreApplication.processEvents()
            with controller._lock:
                if controller._mode == "SEARCHING" and controller._locked_det is None:
                    break
            time.sleep(0.015)
        with controller._lock:
            assert controller._mode == "SEARCHING" and controller._locked_det is None

        # 3. Return to chess window with 0 moves elapsed and ZERO highlights -> MUST stay Black to move!
        seen_full_fens.clear()
        capturer.set_frame(desk_e4_nohl)
        dl_ret0 = time.perf_counter() + 5.0
        while time.perf_counter() < dl_ret0 and not seen_full_fens:
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert seen_full_fens, "Board did not re-lock after returning from other window!"
        assert seen_full_fens[-1].split()[1] == "b", (
            f"Window switch with 0 moves lost Black's turn! got FEN={seen_full_fens[-1]}"
        )
        _wait_for_settle(controller)

        # 4. Switch to another app window again while Black plays reversible 1... Nf6 (NO highlights!)
        capturer.set_frame(other_window)
        dl_drop2 = time.perf_counter() + 3.0
        while time.perf_counter() < dl_drop2:
            QCoreApplication.processEvents()
            with controller._lock:
                if controller._mode == "SEARCHING" and controller._locked_det is None:
                    break
            time.sleep(0.015)
        with controller._lock:
            assert controller._mode == "SEARCHING"

        seen_full_fens.clear()
        capturer.set_frame(desk_nf6_nohl)
        dl_ret1 = time.perf_counter() + 5.0
        while time.perf_counter() < dl_ret1 and not seen_full_fens:
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert seen_full_fens, "Board did not re-lock on 1... Nf6!"
        assert seen_full_fens[-1].startswith(b_nf6.board_fen() + " w"), (
            f"Opponent move during window switch got wrong FEN/turn: {seen_full_fens[-1]}"
        )
        _wait_for_settle(controller)

        # 5. Live Branch 5A self-heal: hard-reset on mid-game 1. e4 with NO highlights (cold guesses 'w'),
        #    then highlights appear on the unchanged board -> MUST heal to 'b' with ZERO overlay clears!
        capturer.set_frame(desk_e4_nohl)
        seen_full_fens.clear()
        controller.request_reset_board_lock()
        dl_cold = time.perf_counter() + 5.0
        while time.perf_counter() < dl_cold and not any(f.startswith(b_e4.board_fen() + " w") for f in seen_full_fens):
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert any(f.startswith(b_e4.board_fen() + " w") for f in seen_full_fens)
        _wait_for_settle(controller)
        clears_before_heal = len(bridge.clears)

        capturer.set_frame(desk_e4_hl)
        dl_heal = time.perf_counter() + 4.0
        while time.perf_counter() < dl_heal and not any(f.startswith(b_e4.board_fen() + " b") for f in seen_full_fens):
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert any(f.startswith(b_e4.board_fen() + " b") for f in seen_full_fens), (
            f"Live Branch 5A failed to self-heal unconfirmed turn! fens={seen_full_fens}"
        )
        assert len(bridge.clears) == clears_before_heal, (
            f"Live self-heal blanked overlay {len(bridge.clears) - clears_before_heal} times!"
        )
    finally:
        controller.enable_clear_ack(False)
        controller.stop()
        controller._engine.close()
        overlay.close()


def test_relock_after_window_switch_settles_midslide_opponent_piece(qapp):
    """Returning from another window right as the opponent's piece is mid-slide (e7->e6 during e7->e5)
    must wait 1 settle frame and commit ONLY 1. e4 e5 (White to move), never phantom 1... e6!"""
    light, dark = (240, 217, 181), (181, 136, 99)
    b_e4 = chess.Board()
    b_e4.push_uci("e2e4")
    b_mid = b_e4.copy()
    b_mid.push_uci("e7e6")
    b_landed = b_e4.copy()
    b_landed.push_uci("e7e5")

    other_win = np.full((800, 1280, 3), 30, dtype=np.uint8)
    other_win[:, :320] = (48, 42, 38)
    other_win[:64, :] = (72, 66, 60)
    other_win[140:580, 380:1180] = (235, 232, 228)
    desk_start = embed_board_in_desktop(render_board_bgr(chess.STARTING_FEN, 512, light_rgb=light, dark_rgb=dark), 1280, 800, 260, 120)
    desk_e4 = embed_board_in_desktop(render_board_bgr(b_e4.fen(), 512, light_rgb=light, dark_rgb=dark), 1280, 800, 260, 120)
    desk_mid = embed_board_in_desktop(render_board_bgr(b_mid.fen(), 512, light_rgb=light, dark_rgb=dark), 1280, 800, 260, 120)
    desk_landed = embed_board_in_desktop(
        render_board_bgr(b_landed.fen(), 512, light_rgb=light, dark_rgb=dark, highlights=[(1, 4), (3, 4)]),
        1280,
        800,
        260,
        120,
    )

    class _ReturnSlideCapturer(_DwmCompositingCapturer):
        def __init__(self, init_frame: np.ndarray) -> None:
            super().__init__(init_frame)
            self._relock_slide = False
            self._relock_clean_reads = 0

        def start_relock_slide(self) -> None:
            with self._lock:
                self._relock_slide = True
                self._relock_clean_reads = 0
                self._frame = desk_mid.copy()

        def capture_region_with_origin(self, left: int, top: int, width: int, height: int):
            with self._lock:
                if self._relock_slide and width > 520:
                    self._relock_clean_reads += 1
                    if self._relock_clean_reads >= 2:
                        self._frame = desk_landed.copy()
                        self._relock_slide = False
            return super().capture_region_with_origin(left, top, width, height)

    cfg = AppConfig()
    cfg.apply_speed_preset("bullet")
    cfg.engine.stockfish_path = str(STOCKFISH_PATH)
    cfg.engine.threads = 2
    cfg.engine.hash_mb = 32

    capturer = _ReturnSlideCapturer(desk_start)
    controller = PipelineController(
        cfg,
        capturer,  # type: ignore[arg-type]
        BoardDetector(160),
        PieceClassifier(MODEL_PATH, num_threads=2),
        StockfishEngine(cfg.engine),
    )
    seen_fens: list[str] = []
    controller.state_updated.connect(lambda st, _d: seen_fens.append(st.fen))

    try:
        controller.start()
        dl = time.perf_counter() + 5.0
        while time.perf_counter() < dl and not seen_fens:
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert seen_fens

        # Play 1. e4 -> Black to move
        capturer.set_frame(desk_e4)
        dl1 = time.perf_counter() + 4.0
        while time.perf_counter() < dl1 and not any(f.startswith(b_e4.board_fen() + " b") for f in seen_fens):
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert any(f.startswith(b_e4.board_fen() + " b") for f in seen_fens)

        # Switch to another window -> drops lock to SEARCHING
        capturer.set_frame(other_win)
        dl_drop = time.perf_counter() + 3.0
        while time.perf_counter() < dl_drop:
            QCoreApplication.processEvents()
            with controller._lock:
                if controller._mode == "SEARCHING" and controller._locked_det is None:
                    break
            time.sleep(0.015)
        with controller._lock:
            assert controller._mode == "SEARCHING"

        # Return right as Black's e7->e5 pawn is mid-slide at e6 -> MUST commit ONLY e7e5 ('w'), never e7e6!
        seen_fens.clear()
        capturer.start_relock_slide()
        dl2 = time.perf_counter() + 5.0
        while time.perf_counter() < dl2 and not any(f.startswith(b_landed.board_fen()) for f in seen_fens):
            QCoreApplication.processEvents()
            time.sleep(0.015)

        assert any(f.startswith(b_landed.board_fen() + " w") for f in seen_fens), f"Expected e7e5 ('w'), got {seen_fens}"
        assert not any(f.startswith(b_mid.board_fen()) for f in seen_fens), (
            f"Mid-slide e7e6 committed on Alt-Tab re-lock! seen={seen_fens}"
        )
    finally:
        controller.stop()
        controller._engine.close()
