"""Regression tests for turn tracking reliability across premoves (Chess.com, Lichess, 2-ply, 3-ply, chained)."""

from __future__ import annotations

import time

import chess
import numpy as np
from PySide6.QtCore import QCoreApplication

from chess_overlay.config import AppConfig
from chess_overlay.engine.stockfish_engine import StockfishEngine
from chess_overlay.pipeline.controller import PipelineController
from chess_overlay.ui.overlay_window import OverlayWindow
from chess_overlay.vision.board_detector import BoardDetector, detect_highlight_layers, detect_highlighted_squares
from chess_overlay.vision.piece_classifier import PieceClassifier
from chess_overlay.vision.state_tracker import StateTracker, _infer_turn_from_highlights

from .conftest import MODEL_PATH, STOCKFISH_PATH, embed_board_in_desktop, render_board_bgr
from .test_audit2_regressions import _DwmCompositingCapturer
from .test_state_tracker import _board_to_classification
from .test_zero_flicker_overlay import _FullOverlayBridge, _tint_square_bgr, _wait_for_settle, _wire_bridge


def test_chesscom_queued_visual_premove_holds_state_and_preserves_exact_turn():
    """Reproduces the classic Chess.com premove turn-inversion bug:
    1. After 1. e4 (Black to move), White queues premove Ng1->f3.
       Chess.com IMMEDIATELY moves White's Knight visually to f3 with red highlights on g1 & f3
       while yellow last-move highlights remain on e2 & e4.
    2. Tracker MUST hold the pre-premove state (1. e4, Black to move) — NOT commit Nf3 early!
    3. When Black plays 1... e5 and White's premove 2. Nf3 executes (g1 & f3 turn yellow),
       tracker MUST commit 1. e4 e5 2. Nf3 with BLACK to move (NOT inverted to White!).
    """
    light, dark = (238, 238, 210), (118, 150, 86)
    tracker = StateTracker(stability_frames=1)

    b = chess.Board()
    assert tracker.update(_board_to_classification(b)) is not None

    # 1. e4 -> Black to move
    b.push_uci("e2e4")
    st_e4 = tracker.update(_board_to_classification(b), highlighted_squares=[(6, 4), (4, 4)])
    assert st_e4 is not None and st_e4.turn == "b"

    # White queues Chess.com premove Ng1->f3 BEFORE Black moves: piece visually moves g1->f3 with red tint!
    b_queued = b.copy()
    b_queued.turn = chess.WHITE
    b_queued.push_uci("g1f3")
    bgr_queued = render_board_bgr(b_queued.fen(), 512, light_rgb=light, dark_rgb=dark, highlights=[(6, 4), (4, 4)]).copy()
    _tint_square_bgr(bgr_queued, 7, 6, (50.0, 42.0, 244.0), 0.55)  # g1 red
    _tint_square_bgr(bgr_queued, 5, 5, (50.0, 42.0, 244.0), 0.55)  # f3 red

    hls_q, pm_q = detect_highlight_layers(bgr_queued, light, dark)
    assert set(hls_q[:2]) == {(6, 4), (4, 4)}
    assert set(pm_q) == {(7, 6), (5, 5)}

    st_hold = tracker.update(_board_to_classification(b_queued), highlighted_squares=hls_q, premove_squares=pm_q)
    assert st_hold is not None
    assert st_hold.fen == st_e4.fen, "Queued Chess.com premove must NOT be prematurely committed!"
    assert st_hold.turn == "b"

    # Black plays 1... e5 AND White's premove 2. Nf3 fires -> g1 & f3 turn yellow, no red premove left!
    b.push_uci("e7e5")
    b.push_uci("g1f3")
    bgr_fired = render_board_bgr(b.fen(), 512, light_rgb=light, dark_rgb=dark, highlights=[(7, 6), (5, 5)])
    hls_f, pm_f = detect_highlight_layers(bgr_fired, light, dark)
    assert set(hls_f[:2]) == {(7, 6), (5, 5)}
    assert pm_f == ()

    st_after = tracker.update(_board_to_classification(b), highlighted_squares=hls_f, premove_squares=pm_f)
    assert st_after is not None
    assert st_after.turn == "b", f"Chess.com premove inverted turn to {st_after.turn}!"
    assert st_after.last_move_uci == "g1f3"
    assert st_after.fen.split()[:3] == b.fen().split()[:3]


def test_chesscom_queued_capture_premove_and_chained_multi_premove():
    """Verify both:
    1. Queued diagonal pawn-capture premove onto an empty square (e4->d5 anticipating d7-d5) holds
       cleanly and tracks the 2-ply d7d5 + exd5 capture with exact turn & castling rights.
    2. Chained multi-premove (Ng1->f3 + Bf1->c4 queued simultaneously): when Black plays e5 and
       premove #1 fires while premove #2 stays red, commits ONLY 1. e4 e5 2. Nf3 (Black to move)
       and then commits 2... Nc6 3. Bc4 (Black to move) when Black responds!
    """
    # Part 1: Diagonal pawn-capture premove onto empty square d5
    t1 = StateTracker(stability_frames=1)
    b1 = chess.Board()
    t1.update(_board_to_classification(b1))
    b1.push_uci("e2e4")
    st_e4 = t1.update(_board_to_classification(b1), highlighted_squares=[(6, 4), (4, 4)])
    assert st_e4 is not None and st_e4.turn == "b"

    # Chess.com visually places White's e4 pawn onto empty d5 with red highlights on e4 (4,4) and d5 (3,3)
    b_pm_cap = b1.copy()
    b_pm_cap.remove_piece_at(chess.E4)
    b_pm_cap.set_piece_at(chess.D5, chess.Piece(chess.PAWN, chess.WHITE))
    st_q = t1.update(
        _board_to_classification(b_pm_cap),
        highlighted_squares=[(6, 4), (4, 4)],
        premove_squares=[(4, 4), (3, 3)],
    )
    assert st_q is not None and st_q.fen == st_e4.fen and st_q.turn == "b"

    # Black plays d7d5 and White's premove e4xd5 fires!
    b1.push_uci("d7d5")
    b1.push_uci("e4d5")
    st_cap = t1.update(_board_to_classification(b1), highlighted_squares=[(4, 4), (3, 3)])
    assert st_cap is not None
    assert st_cap.turn == "b"
    assert st_cap.last_move_uci == "e4d5"
    assert st_cap.fen.split()[:3] == b1.fen().split()[:3]

    # Part 2: Chained 2-move premove (Ng1->f3 + Bf1->c4)
    t2 = StateTracker(stability_frames=1)
    b2 = chess.Board()
    t2.update(_board_to_classification(b2))
    b2.push_uci("e2e4")
    st2_e4 = t2.update(_board_to_classification(b2), highlighted_squares=[(6, 4), (4, 4)])
    assert st2_e4 is not None and st2_e4.turn == "b"

    # Both premoves visually placed in red: g1(7,6)->f3(5,5) AND f1(7,5)->c4(4,2)
    b_chain_q = b2.copy()
    b_chain_q.turn = chess.WHITE
    b_chain_q.push_uci("g1f3")
    b_chain_q.turn = chess.WHITE
    b_chain_q.push_uci("f1c4")
    st_hold2 = t2.update(
        _board_to_classification(b_chain_q),
        highlighted_squares=[(6, 4), (4, 4)],
        premove_squares=[(7, 6), (5, 5), (7, 5), (4, 2)],
    )
    assert st_hold2 is not None and st_hold2.fen == st2_e4.fen and st_hold2.turn == "b"

    # Black plays e7e5 -> Premove #1 (Nf3) fires (yellow g1/f3), Premove #2 (Bc4) stays red (f1/c4)!
    b_after_p1_with_p2_red = b2.copy()
    b_after_p1_with_p2_red.push_uci("e7e5")
    b_after_p1_with_p2_red.push_uci("g1f3")
    b_after_p1_with_p2_red.turn = chess.WHITE
    b_after_p1_with_p2_red.push_uci("f1c4")
    st_p1 = t2.update(
        _board_to_classification(b_after_p1_with_p2_red),
        highlighted_squares=[(7, 6), (5, 5)],
        premove_squares=[(7, 5), (4, 2)],
    )
    b2.push_uci("e7e5")
    b2.push_uci("g1f3")
    assert st_p1 is not None
    assert st_p1.turn == "b", f"Chained premove #1 got wrong turn: {st_p1.turn}"
    assert st_p1.fen.split()[0] == b2.board_fen()

    # Black plays Nc6 -> Premove #2 (Bc4) fires (yellow f1/c4, no red)!
    b2.push_uci("b8c6")
    b2.push_uci("f1c4")
    st_p2 = t2.update(_board_to_classification(b2), highlighted_squares=[(7, 5), (4, 2)])
    assert st_p2 is not None
    assert st_p2.turn == "b", f"Chained premove #2 got wrong turn: {st_p2.turn}"
    assert st_p2.last_move_uci == "f1c4"
    assert st_p2.fen.split()[0] == b2.board_fen()


def test_confirmed_commuting_2ply_premove_immune_to_stale_highlight_and_3ply_chain():
    """Verify:
    1. On a chess-confirmed game, a commuting 2-ply premove (e.g. Black Nc6 + White premove Nf3)
       MUST stay Black to move even if the site's highlight lagged 1 frame on Black's Nc6!
    2. A rapid 3-ply premove chain (move + opp premove + our premove) landing within a single
       animation settle window flips turn cleanly (and preserves castling rights!) even with NO highlights.
    """
    # 1. Commuting 2-ply premove with stale/lagged opponent highlight
    t1 = StateTracker(stability_frames=1)
    b1 = chess.Board()
    t1.update(_board_to_classification(b1))
    for mv in ("e2e4", "e7e5", "d2d3"):
        b1.push_uci(mv)
        st = t1.update(_board_to_classification(b1))
        assert st is not None
    assert t1.current_state is not None and t1.current_state.turn == "b"

    # Black plays b8c6 AND White premoves g1f3, while highlight briefly still shows (b8, c6) -> hl_turn='w'!
    b1.push_uci("b8c6")
    b1.push_uci("g1f3")
    st_2ply = t1.update(_board_to_classification(b1), highlighted_squares=[(0, 1), (2, 2)])
    assert st_2ply is not None
    assert st_2ply.turn == "b", f"Stale highlight inverted turn on confirmed 2-ply premove: got {st_2ply.turn}!"

    # 2. Rapid 3-ply premove chain (White exd5 + Black Qxd5 + White Qxd5 -> MUST be Black to move!)
    t2 = StateTracker(stability_frames=1)
    b2 = chess.Board("rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2")
    st_init = t2.update(_board_to_classification(b2), highlighted_squares=[(1, 3), (3, 3)])
    assert st_init is not None and st_init.turn == "w"

    b2.push_uci("e4d5")
    b2.push_uci("d8d5")
    b2.push_uci("b1c3")  # White move + Black premove + White premove (3 plies!)
    # Pass ZERO highlights to prove pure 3-ply chess tracking flips turn accurately!
    st_3ply = t2.update(_board_to_classification(b2), highlighted_squares=())
    assert st_3ply is not None
    assert st_3ply.turn == "b", f"3-ply premove chain lost turn: got {st_3ply.turn}!"
    assert st_3ply.fen.split()[:3] == b2.fen().split()[:3]


def test_lichess_blue_premove_does_not_override_yellow_last_move_highlight():
    """On Lichess, queued premoves tint two squares deep blue (larger RGB delta than yellow!).
    detect_highlighted_squares must still pick the yellow last-move pair instead of the blue premove pair.
    """
    light, dark = (240, 217, 181), (181, 136, 99)
    # After 1. e4 e5 (White to move; Black just moved e7->e5 highlighted yellow/olive)
    # Actually suppose after 1. e4 (Black to move, yellow on e2 & e4), White queues Lichess blue premove Ng1->f3
    fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
    bgr = render_board_bgr(fen, 512, light_rgb=light, dark_rgb=dark, highlights=[(6, 4), (4, 4)]).copy()
    # Paint Lichess blue premove rgb(20, 30, 85) -> BGR (85, 30, 20) at alpha=0.50 on g1(7,6) and f3(5,5)
    _tint_square_bgr(bgr, 7, 6, (85.0, 30.0, 20.0), 0.50)
    _tint_square_bgr(bgr, 5, 5, (85.0, 30.0, 20.0), 0.50)

    hls = detect_highlighted_squares(bgr, light, dark)
    assert set(hls[:2]) == {(6, 4), (4, 4)}, f"Lichess blue premove hijacked yellow last-move highlight: {hls}"
    grid = _board_to_classification(chess.Board(fen)).grid
    assert _infer_turn_from_highlights(grid, hls, white_at_bottom=True) == "b"


def test_custom_nonred_premove_highlight_sync_and_end_to_end_dwm_chesscom_premove(qapp):
    """Verify:
    1. Even if a custom non-red premove was somehow pre-committed, a disjoint brand-new last-move highlight
       when opponent moves + premove fires immediately syncs turn back to exact true side-to-move.
    2. End-to-end DWM-composited pipeline with real ONNX CNN + Stockfish tracks a Chess.com red queued
       premove -> opponent move + premove firing with exact turn ('b') and ZERO overlay blanking!
    """
    # Part 1a: Even WITHOUT red highlights, a queued visual premove g1f3 while yellow highlights
    # remain on the previous move (e2, e4) must NOT be falsely committed by 2b!
    t_nr = StateTracker(stability_frames=1)
    b_nr = chess.Board()
    t_nr.update(_board_to_classification(b_nr))
    b_nr.push_uci("e2e4")
    st_nr_e4 = t_nr.update(_board_to_classification(b_nr), highlighted_squares=[(6, 4), (4, 4)])
    assert st_nr_e4 is not None and st_nr_e4.turn == "b"
    b_nr_pre = b_nr.copy()
    b_nr_pre.turn = chess.WHITE
    b_nr_pre.push_uci("g1f3")
    # Frame 1 with stale (e2, e4) highlight: 2b must refuse to commit g1f3!
    st_nr_1 = t_nr.update(_board_to_classification(b_nr_pre), highlighted_squares=[(6, 4), (4, 4)])
    assert st_nr_1 is None or st_nr_1.fen == st_nr_e4.fen or st_nr_1.status_note != "Turn auto-corrected (g1f3)"

    # Part 1b: Safety net — even if a custom non-red premove was force-committed earlier,
    # when Black plays e7e5 and g1/f3 newly become the yellow last-move highlight, turn syncs to 'b'!
    t = StateTracker(stability_frames=1)
    b = chess.Board()
    t.update(_board_to_classification(b))
    b.push_uci("e2e4")
    t.update(_board_to_classification(b), highlighted_squares=[(6, 4), (4, 4)])
    b_pre = b.copy()
    b_pre.turn = chess.WHITE
    b_pre.push_uci("g1f3")
    st_pre = t.update(_board_to_classification(b_pre), highlighted_squares=[(6, 4), (4, 4)], force_commit=True)
    assert st_pre is not None and st_pre.turn == "b"
    # Now Black plays e7e5 and g1/f3 newly become the yellow last-move highlight!
    b.push_uci("e7e5")
    b.push_uci("g1f3")
    st_sync = t.update(_board_to_classification(b), highlighted_squares=[(7, 6), (5, 5)])
    assert st_sync is not None
    assert st_sync.turn == "b", f"Disjoint premove highlight sync failed: got {st_sync.turn}"

    # Part 2: End-to-end PipelineController + DWM overlay + real ONNX CNN on Chess.com premove flow
    light, dark = (238, 238, 210), (118, 150, 86)
    b_e2e4 = chess.Board()
    b_e2e4.push_uci("e2e4")
    b_queued = b_e2e4.copy()
    b_queued.turn = chess.WHITE
    b_queued.push_uci("g1f3")
    b_fired = b_e2e4.copy()
    b_fired.push_uci("e7e5")
    b_fired.push_uci("g1f3")

    desk_start = embed_board_in_desktop(render_board_bgr(chess.STARTING_FEN, 512, light_rgb=light, dark_rgb=dark), 1280, 800, 260, 120)
    desk_e4 = embed_board_in_desktop(
        render_board_bgr(b_e2e4.fen(), 512, light_rgb=light, dark_rgb=dark, highlights=[(6, 4), (4, 4)]),
        1280, 800, 260, 120,
    )
    img_q = render_board_bgr(b_queued.fen(), 512, light_rgb=light, dark_rgb=dark, highlights=[(6, 4), (4, 4)]).copy()
    _tint_square_bgr(img_q, 7, 6, (50.0, 42.0, 244.0), 0.55)
    _tint_square_bgr(img_q, 5, 5, (50.0, 42.0, 244.0), 0.55)
    desk_q = embed_board_in_desktop(img_q, 1280, 800, 260, 120)
    desk_fired = embed_board_in_desktop(
        render_board_bgr(b_fired.fen(), 512, light_rgb=light, dark_rgb=dark, highlights=[(7, 6), (5, 5)]),
        1280, 800, 260, 120,
    )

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
        clears_init = len(bridge.clears)

        # 1. Play 1. e4 and wait for its analysis + overlay settle
        capturer.set_frame(desk_e4)
        dl1 = time.perf_counter() + 4.5
        while time.perf_counter() < dl1 and not any(
            a.fen.startswith(b_e2e4.board_fen() + " b") and a.lines for a in bridge.analyses
        ):
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert any(f.startswith(b_e2e4.board_fen() + " b") for f in seen_full_fens)
        _wait_for_settle(controller)
        clears_before_pm = len(bridge.clears)

        # 2. Queue Chess.com red premove Ng1->f3 and dwell 260ms -> MUST NOT commit queued fake FEN!
        capturer.set_frame(desk_q)
        t_hold = time.perf_counter() + 0.28
        while time.perf_counter() < t_hold:
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert not any(f.startswith(b_queued.board_fen()) for f in seen_full_fens), (
            f"Queued premove prematurely committed! fens={seen_full_fens}"
        )

        # 3. Opponent plays 1... e5 and White's premove 2. Nf3 fires -> MUST commit with BLACK to move!
        capturer.set_frame(desk_fired)
        dl2 = time.perf_counter() + 4.5
        while time.perf_counter() < dl2 and not any(f.startswith(b_fired.board_fen()) for f in seen_full_fens):
            QCoreApplication.processEvents()
            time.sleep(0.015)

        matched = [f for f in seen_full_fens if f.startswith(b_fired.board_fen())]
        assert matched, f"Premove execution 1. e4 e5 2. Nf3 was missed! fens={seen_full_fens}"
        assert matched[-1].split()[1] == "b", f"Turn inverted after Chess.com premove! got FEN={matched[-1]}"
        assert len(bridge.clears) == clears_before_pm, (
            f"Chess.com premove caused {len(bridge.clears) - clears_before_pm} overlay flickers!"
        )
    finally:
        controller.enable_clear_ack(False)
        controller.stop()
        controller._engine.close()
        overlay.close()
