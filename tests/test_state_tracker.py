"""Tests for StateTracker: move tracking, castling, en passant, promotions, orientation, and debouncing."""

from __future__ import annotations

import chess
import numpy as np

from chess_overlay.models import PieceClassification
from chess_overlay.vision.state_tracker import (
    CLASS_SYMBOLS,
    StateTracker,
    grid_to_placement_fen,
    repair_king_anomalies,
)


def _board_to_classification(
    board: chess.Board,
    white_at_bottom: bool = True,
    mean_conf: float = 0.99,
) -> PieceClassification:
    grid = []
    confs = []
    for r in range(8):
        row = []
        crow = []
        for c in range(8):
            file_i = c if white_at_bottom else 7 - c
            rank_i = (7 - r) if white_at_bottom else r
            p = board.piece_at(chess.square(file_i, rank_i))
            row.append(p.symbol() if p is not None else ".")
            crow.append(mean_conf)
        grid.append(tuple(row))
        confs.append(tuple(crow))
    return PieceClassification(
        grid=tuple(grid),
        confidences=tuple(confs),
        mean_confidence=mean_conf,
        min_confidence=mean_conf,
        inference_ms=5.0,
    )


def test_full_game_sequence_castling_en_passant_and_promotion():
    tracker = StateTracker(orientation_mode="auto", turn_mode="auto", stability_frames=2)
    b = chess.Board()

    # Push opening + kingside castling + double pawn push + en passant capture!
    moves = [
        "e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6",
        "e1g1",  # White kingside castle -> removes KQ castling rights
        "d7d5", "e4d5", "f6d5", "d2d4", "e5e4",
        "f3e5",  # Clear f3 so f2f4 is legal
        "f8e7",
        "f2f4",  # Double pawn push sets en passant square f3!
        "e4f3",  # Black en passant capture!
    ]

    # Commit starting position (needs 2 stable frames)
    cls0 = _board_to_classification(b)
    assert tracker.update(cls0) is None
    st = tracker.update(cls0)
    assert st is not None
    assert st.turn == "w"
    assert st.white_at_bottom is True
    assert "KQkq" in st.fen

    for uci in moves:
        b.push_uci(uci)
        cls = _board_to_classification(b)
        assert tracker.update(cls) is None  # Debounce frame 1
        st = tracker.update(cls)            # Commit frame 2
        assert st is not None, f"Failed to commit move {uci}"
        assert st.last_move_uci == uci
        assert st.turn == ("w" if b.turn == chess.WHITE else "b")
        # Compare placement, turn, castling rights, and en passant square!
        got_parts = st.fen.split()[:4]
        exp_parts = b.fen().split()[:4]
        assert got_parts == exp_parts, f"After {uci}: got {got_parts} vs expected {exp_parts}"


def test_promotion_tracking():
    tracker = StateTracker(stability_frames=1)
    b = chess.Board("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    st0 = tracker.update(_board_to_classification(b))
    assert st0 is not None and st0.turn == "w"

    b.push_uci("a7a8q")
    st1 = tracker.update(_board_to_classification(b))
    assert st1 is not None
    assert st1.last_move_uci == "a7a8q"
    assert st1.turn == "b"
    assert st1.in_check_square is not None  # Black king on e8 is now in check from a8Q!


def test_two_ply_jump_tracking():
    tracker = StateTracker(stability_frames=1)
    b = chess.Board()
    assert tracker.update(_board_to_classification(b)) is not None

    # Skip emitting intermediate move: both e2e4 and e7e5 happen between scans
    b.push_uci("e2e4")
    b.push_uci("e7e5")
    st = tracker.update(_board_to_classification(b))
    assert st is not None
    assert st.turn == "w"
    assert st.fen.split()[0] == b.board_fen()


def test_flipped_black_orientation_auto_detection():
    tracker = StateTracker(orientation_mode="auto", turn_mode="auto", stability_frames=1)
    b = chess.Board()
    st0 = tracker.update(_board_to_classification(b, white_at_bottom=False))
    assert st0 is not None
    assert st0.white_at_bottom is False
    assert st0.turn == "w"  # White always moves first from starting position

    b.push_uci("d2d4")
    st1 = tracker.update(_board_to_classification(b, white_at_bottom=False))
    assert st1 is not None
    assert st1.white_at_bottom is False
    assert st1.turn == "b"
    assert st1.last_move_uci == "d2d4"


def test_static_check_and_highlight_turn_inference():
    # 1. White king in check -> MUST be White's turn regardless of orientation
    t1 = StateTracker(stability_frames=1)
    b_w_check = chess.Board("4k3/8/8/8/8/8/4r3/4K3 w - - 0 1")
    st = t1.update(_board_to_classification(b_w_check, white_at_bottom=False))
    assert st is not None and st.turn == "w"

    # 2. Black king in check -> MUST be Black's turn
    t2 = StateTracker(stability_frames=1)
    b_b_check = chess.Board("4k3/4R3/8/8/8/8/8/4K3 b - - 0 1")
    st2 = t2.update(_board_to_classification(b_b_check, white_at_bottom=True))
    assert st2 is not None and st2.turn == "b"

    # 3. Static non-check position with highlight on e2 (empty) and e4 (White pawn) -> Black to move!
    t3 = StateTracker(stability_frames=1)
    b_after_e4 = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
    st3 = t3.update(_board_to_classification(b_after_e4, white_at_bottom=True), highlighted_squares=[(6, 4), (4, 4)])
    assert st3 is not None and st3.turn == "b"

    # 4. Highlight on e7 (empty) and e5 (Black pawn) -> White to move!
    t4 = StateTracker(stability_frames=1)
    b_after_e5 = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2")
    st4 = t4.update(_board_to_classification(b_after_e5, white_at_bottom=True), highlighted_squares=[(1, 4), (3, 4)])
    assert st4 is not None and st4.turn == "w"


def test_animation_glitch_rejection_preserves_committed_state():
    tracker = StateTracker(stability_frames=2, min_confidence=0.60)
    b = chess.Board()
    cls0 = _board_to_classification(b)
    tracker.update(cls0)
    committed = tracker.update(cls0)
    assert committed is not None

    # Glitch 1: missing White king (being dragged)
    bad_grid = [list(r) for r in cls0.grid]
    bad_grid[7][4] = "."
    bad_cls = PieceClassification(
        grid=tuple(tuple(r) for r in bad_grid),
        confidences=cls0.confidences,
        mean_confidence=0.95,
        min_confidence=0.90,
        inference_ms=4.0,
    )
    assert tracker.update(bad_cls) is None
    assert tracker.current_state == committed

    # Glitch 2: pawn on back rank
    bad_grid2 = [list(r) for r in cls0.grid]
    bad_grid2[0][0] = "P"
    bad_cls2 = PieceClassification(
        grid=tuple(tuple(r) for r in bad_grid2),
        confidences=cls0.confidences,
        mean_confidence=0.95,
        min_confidence=0.90,
        inference_ms=4.0,
    )
    assert tracker.update(bad_cls2) is None

    # Glitch 3: low confidence blur frame
    low_conf = _board_to_classification(b, mean_conf=0.35)
    assert tracker.update(low_conf) is None
    assert tracker.current_state == committed


def test_auto_turn_correction_when_initial_guess_wrong():
    tracker = StateTracker(stability_frames=1)
    # Start mid-game without highlight -> defaults to White to move
    b = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
    st0 = tracker.update(_board_to_classification(b, white_at_bottom=True))
    assert st0 is not None and st0.turn == "w"

    # Actually Black moves e7e5! Tracker must auto-correct and output White to move!
    b.push_uci("e7e5")
    st1 = tracker.update(_board_to_classification(b, white_at_bottom=True))
    assert st1 is not None
    assert st1.last_move_uci == "e7e5"
    assert st1.turn == "w"


def _board_to_prob_classification(
    board: chess.Board,
    white_at_bottom: bool = True,
    base_conf: float = 0.97,
    overrides: dict[tuple[int, int], dict[str, float]] | None = None,
) -> PieceClassification:
    """Build a realistic PieceClassification with full (8, 8, 13) softmax class_probs."""
    sym_to_idx = {s: i for i, s in enumerate(CLASS_SYMBOLS)}
    probs = np.full((8, 8, 13), (1.0 - base_conf) / 12.0, dtype=np.float32)
    grid: list[list[str]] = []
    confs: list[list[float]] = []

    for r in range(8):
        row: list[str] = []
        crow: list[float] = []
        for c in range(8):
            file_i = c if white_at_bottom else 7 - c
            rank_i = (7 - r) if white_at_bottom else r
            p = board.piece_at(chess.square(file_i, rank_i))
            sym = p.symbol() if p is not None else "."
            probs[r, c, sym_to_idx[sym]] = base_conf
            row.append(sym)
            crow.append(base_conf)
        grid.append(row)
        confs.append(crow)

    if overrides:
        for (r, c), dist in overrides.items():
            vec = np.zeros(13, dtype=np.float32)
            for sym, pv in dist.items():
                vec[sym_to_idx[sym]] = float(pv)
            rem = max(0.0, 1.0 - float(vec.sum()))
            zeros = vec == 0.0
            if zeros.any() and rem > 0.0:
                vec[zeros] = rem / float(zeros.sum())
            vec /= float(vec.sum())
            probs[r, c] = vec
            top_i = int(np.argmax(vec))
            grid[r][c] = CLASS_SYMBOLS[top_i]
            confs[r][c] = float(vec[top_i])

    flat = [v for row in confs for v in row]
    return PieceClassification(
        grid=tuple(tuple(r) for r in grid),
        confidences=tuple(tuple(r) for r in confs),
        mean_confidence=float(sum(flat) / 64.0),
        min_confidence=float(min(flat)),
        inference_ms=6.0,
        class_probs=probs,
    )


def test_cosmetic_king_cold_start_wizard_hat_recovery():
    """Reproduces the exact RoChess! purple wizard-hat Black King on e7 (q=0.39, P(k)=0.076)."""
    exp_fen = "8/p3k1pp/2R2p2/2Pr4/1p4P1/1P6/P4PP1/5K2 w - - 0 1"
    board = chess.Board(exp_fen)
    cls_hat = _board_to_prob_classification(
        board,
        overrides={
            (1, 4): {"q": 0.3854, "n": 0.1807, "r": 0.1002, "k": 0.0757, ".": 0.0617, "P": 0.0378},
            (0, 4): {".": 0.6240, "N": 0.0971, "n": 0.0396, "K": 0.0359, "k": 0.0326},
        },
    )
    assert cls_hat.grid[1][4] == "q"  # Raw CNN missed Black King completely

    tracker = StateTracker(stability_frames=1)
    st = tracker.update(cls_hat, highlighted_squares=[(3, 3), (5, 3)])
    assert st is not None
    assert st.fen == exp_fen
    assert st.grid[1][4] == "k"
    assert st.grid[0][4] == "."
    assert st.turn == "w"


def test_cosmetic_king_midgame_move_and_subsequent_moves():
    """Mid-game King moves onto a square wearing an extreme hat (even high-conf 'n'=0.92!) -> tracked."""
    b = chess.Board("8/p5pp/2R1kp2/2P5/1p4P1/1P1r4/P4PP1/4K3 b - - 0 35")
    tracker = StateTracker(stability_frames=1)
    st0 = tracker.update(_board_to_prob_classification(b))
    assert st0 is not None and st0.turn == "b"

    # 35... Ke7 with extreme hat causing CNN to predict 'n' at 0.92!
    b.push_uci("e6e7")
    cls_ke7 = _board_to_prob_classification(
        b,
        overrides={(1, 4): {"n": 0.92, "q": 0.04, "k": 0.01}},
    )
    st1 = tracker.update(cls_ke7)
    assert st1 is not None
    assert st1.last_move_uci == "e6e7"
    assert st1.grid[1][4] == "k"
    assert st1.turn == "w"

    # 36. Kf1 followed by 36... Rd5 while hatted Black King stays on e7 (raw CNN predicts 'q')
    b.push_uci("e1f1")
    cls_kf1 = _board_to_prob_classification(
        b,
        overrides={(1, 4): {"q": 0.42, "n": 0.20, "k": 0.07}},
    )
    st2 = tracker.update(cls_kf1)
    assert st2 is not None and st2.last_move_uci == "e1f1" and st2.turn == "b"

    b.push_uci("d3d5")
    cls_rd5 = _board_to_prob_classification(
        b,
        overrides={(1, 4): {"q": 0.39, "n": 0.18, "k": 0.08}},
    )
    st3 = tracker.update(cls_rd5)
    assert st3 is not None and st3.last_move_uci == "d3d5" and st3.turn == "w"
    assert st3.fen.split()[0] == b.board_fen()


def test_cosmetic_king_hat_tip_spillover_rank8_and_ghost():
    """Tall hat tips protruding into rank 8 (back-rank pawn or ghost piece) are cleanly cleared."""
    # Case 1: Cold start where e7 King -> 'q'(0.40) AND hat tip on e8 -> illegal back-rank pawn 'p'(0.48)
    b = chess.Board("8/p3k1pp/2R2p2/2Pr4/1p4P1/1P6/P4PP1/5K2 w - - 0 1")
    cls_spill = _board_to_prob_classification(
        b,
        overrides={
            (1, 4): {"q": 0.40, "n": 0.18, "k": 0.08},
            (0, 4): {"p": 0.48, ".": 0.35, "n": 0.07},
        },
    )
    t1 = StateTracker(stability_frames=1)
    st1 = t1.update(cls_spill, highlighted_squares=[(3, 3), (5, 3)])
    assert st1 is not None
    assert st1.grid[1][4] == "k"
    assert st1.grid[0][4] == "."
    assert st1.fen == b.fen()

    # Case 2: Mid-game Ke6 -> Ke7 where hat tip on e8 triggers a ghost Knight 'N'(0.42, P('.')=0.32)
    b_prev = chess.Board("8/p5pp/2R1kp2/2Pr4/1p4P1/1P6/P4PP1/5K2 b - - 0 1")
    t2 = StateTracker(stability_frames=1)
    assert t2.update(_board_to_prob_classification(b_prev)) is not None

    b_next = b_prev.copy()
    b_next.push_uci("e6e7")
    cls_ghost = _board_to_prob_classification(
        b_next,
        overrides={
            (1, 4): {"q": 0.39, "k": 0.08, "n": 0.18},
            (0, 4): {"N": 0.42, ".": 0.32, "n": 0.10},
        },
    )
    st2 = t2.update(cls_ghost)
    assert st2 is not None
    assert st2.last_move_uci == "e6e7"
    assert st2.grid[1][4] == "k"
    assert st2.grid[0][4] == "."


def test_cosmetic_king_color_swap_and_both_kings_hatted():
    """Handles bright hat causing K<->k color swap (W=2, B=0) and BOTH Kings hatted (W=0, B=0)."""
    b = chess.Board("8/p3k1pp/2R2p2/2Pr4/1p4P1/1P6/P4PP1/5K2 w - - 0 1")

    # Bright white hat on Black King e7 -> predicted as White King 'K'(0.55, P(k)=0.14)
    cls_swap = _board_to_prob_classification(
        b,
        overrides={(1, 4): {"K": 0.55, "k": 0.14, "Q": 0.10}},
    )
    t1 = StateTracker(stability_frames=1)
    st1 = t1.update(cls_swap, highlighted_squares=[(3, 3), (5, 3)])
    assert st1 is not None and st1.fen == b.fen()

    # Both Kings wear hats simultaneously (f1 -> 'Q', e7 -> 'q')
    cls_both = _board_to_prob_classification(
        b,
        overrides={
            (1, 4): {"q": 0.42, "k": 0.08, "n": 0.15},
            (7, 5): {"Q": 0.46, "K": 0.09, "B": 0.14},
        },
    )
    t2 = StateTracker(stability_frames=1)
    st2 = t2.update(cls_both, highlighted_squares=[(3, 3), (5, 3)])
    assert st2 is not None and st2.fen == b.fen()


def test_missing_king_occluded_board_never_hallucinates():
    """Safety tests: genuinely missing/occluded Kings MUST STILL be rejected (never hallucinated)."""
    b = chess.Board("8/p3k1pp/2R2p2/2Pr4/1p4P1/1P6/P4PP1/5K2 w - - 0 1")

    # 1. Black King genuinely removed/occluded ('.' at 0.98), all other pieces crisp 0.97 with P(k) <= 0.003
    cls_missing = _board_to_prob_classification(
        b,
        base_conf=0.97,
        overrides={(1, 4): {".": 0.98}},
    )
    t1 = StateTracker(stability_frames=1)
    assert t1.update(cls_missing) is None

    # 2. Popup occludes 6 squares including Black King (low_conf_count >= 5) -> rejected!
    cls_popup = _board_to_prob_classification(
        b,
        overrides={
            (1, 4): {"q": 0.40, "k": 0.08},
            (1, 3): {"p": 0.45, ".": 0.40},
            (2, 3): {"r": 0.50, ".": 0.35},
            (2, 4): {"b": 0.48, ".": 0.40},
            (3, 4): {"n": 0.52, ".": 0.35},
            (3, 5): {"p": 0.49, ".": 0.38},
        },
    )
    assert repair_king_anomalies(cls_popup).grid == cls_popup.grid
    assert t1.update(cls_popup) is None

    # 3. White King on e1 occluded -> '.' while checking Black Rook on e2 stays crisp 'r'(0.98):
    #    MUST NOT hallucinate Kxe2!
    b_chk = chess.Board("4k3/8/8/8/8/8/4r3/4K3 w - - 0 1")
    t2 = StateTracker(stability_frames=1)
    assert t2.update(_board_to_prob_classification(b_chk)) is not None
    cls_occ_e1 = _board_to_prob_classification(
        b_chk,
        base_conf=0.98,
        overrides={(7, 4): {".": 0.98}},
    )
    assert t2.update(cls_occ_e1) is None
