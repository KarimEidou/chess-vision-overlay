"""Tests for PieceClassifier ONNX model accuracy on seen & STRICTLY UNSEEN piece sets."""

from __future__ import annotations

import chess
import pytest

from chess_overlay.vision.piece_classifier import PieceClassifier
from chess_overlay.vision.state_tracker import grid_to_placement_fen

from .conftest import MODEL_PATH, render_board_bgr

TEST_POSITIONS = [
    chess.STARTING_FEN,
    "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 4 7",
    "2r3k1/1p3pbp/p2p2p1/3P4/4PP2/1BN2Q2/PP4PP/3R2K1 b - - 0 22",
]


@pytest.fixture(scope="module")
def classifier() -> PieceClassifier:
    assert MODEL_PATH.exists(), f"Missing trained ONNX model at {MODEL_PATH}"
    return PieceClassifier(MODEL_PATH)


@pytest.mark.parametrize(
    "style,light_rgb,dark_rgb,white_bottom,jpeg",
    [
        ("cburnett", (238, 238, 210), (118, 150, 86), True, None),
        ("merida", (240, 217, 181), (181, 136, 99), True, None),
        ("kosal", (234, 233, 210), (75, 115, 153), False, None),
        ("maestro", (140, 146, 158), (74, 80, 92), True, 75),
        ("staunty", (222, 198, 166), (144, 100, 66), False, None),
    ],
)
def test_seen_styles_exact_board_recognition(
    qapp, classifier: PieceClassifier, style, light_rgb, dark_rgb, white_bottom, jpeg
):
    total_sq = 0
    correct_sq = 0
    for fen in TEST_POSITIONS:
        board_img = render_board_bgr(
            fen,
            board_px=512,
            style=style,
            split="train",
            light_rgb=light_rgb,
            dark_rgb=dark_rgb,
            white_at_bottom=white_bottom,
            highlights=[(6, 4), (4, 4)],
            legal_dots=[(3, 3), (3, 4)],
            draw_coords=True,
            jpeg_quality=jpeg,
        )
        res = classifier.classify_board(board_img)
        assert res.inference_ms < 500.0
        expected_board = chess.Board(fen)
        for r in range(8):
            for c in range(8):
                file_i = c if white_bottom else 7 - c
                rank_i = (7 - r) if white_bottom else r
                p = expected_board.piece_at(chess.square(file_i, rank_i))
                exp_ch = p.symbol() if p is not None else "."
                if res.grid[r][c] == exp_ch:
                    correct_sq += 1
                total_sq += 1

    acc = correct_sq / total_sq
    assert acc >= 0.99, f"Seen style {style} accuracy too low: {acc * 100:.2f}% ({correct_sq}/{total_sq})"


@pytest.mark.parametrize(
    "style,light_rgb,dark_rgb",
    [
        ("fresca", (238, 238, 210), (118, 150, 86)),
        ("gioco", (240, 217, 181), (181, 136, 99)),
        ("tatiana", (234, 233, 210), (75, 115, 153)),
        ("celtic", (222, 227, 230), (140, 162, 173)),
    ],
)
def test_unseen_heldout_styles_high_generalization(qapp, classifier: PieceClassifier, style, light_rgb, dark_rgb):
    """Evaluate strictly held-out piece styles never shown during CNN training."""
    total_sq = 0
    correct_sq = 0
    for fen in TEST_POSITIONS:
        board_img = render_board_bgr(
            fen,
            board_px=512,
            style=style,
            split="test",
            light_rgb=light_rgb,
            dark_rgb=dark_rgb,
            highlights=[(6, 4), (4, 4)],
            draw_coords=True,
        )
        res = classifier.classify_board(board_img)
        expected_board = chess.Board(fen)
        for r in range(8):
            for c in range(8):
                p = expected_board.piece_at(chess.square(c, 7 - r))
                exp_ch = p.symbol() if p is not None else "."
                if res.grid[r][c] == exp_ch:
                    correct_sq += 1
                total_sq += 1

    acc = correct_sq / total_sq
    assert acc >= 0.96, f"UNSEEN style {style} accuracy too low: {acc * 100:.2f}% ({correct_sq}/{total_sq})"


def test_starting_board_calibration_preserves_perfect_accuracy(qapp, classifier: PieceClassifier):
    start_img = render_board_bgr(chess.STARTING_FEN, board_px=512, style="fresca", split="test")
    mid_fen = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"
    mid_img = render_board_bgr(mid_fen, board_px=512, style="fresca", split="test")

    try:
        classifier.calibrate_from_starting_board(start_img, white_at_bottom=True)
        assert classifier.is_calibrated and classifier.use_calibration
        res = classifier.classify_board(mid_img)
        got_placement = grid_to_placement_fen(res.grid, white_at_bottom=True)
        assert got_placement == chess.Board(mid_fen).board_fen()
    finally:
        classifier.clear_calibration()


@pytest.mark.parametrize("piece_below, occupied", [("K", False), ("k", False), ("K", True), ("Q", False)])
def test_crown_recheck_requires_empty_interior_and_king(classifier, piece_below, occupied):
    import numpy as np
    grid = [list("........") for _ in range(8)]
    grid[7][4] = piece_below
    patches = np.full((1, 48, 48, 3), [240, 217, 181], dtype=np.uint8)
    patches[0, 34:, 16:32] = [78, 75, 110]
    if occupied:
        patches[0, 10:28, 15:30] = [45, 45, 45]
    pred = np.array([classifier.classes.index("P")])
    conf = np.array([0.38])
    probs = np.zeros((1, len(classifier.classes)))
    classifier._check_crown(patches, [52], pred, conf, probs, grid)
    if not occupied and piece_below.lower() == "k":
        assert classifier.classes[pred[0]] == "."
        assert conf[0] >= 0.9 and probs[0, pred[0]] == conf[0]
    else:
        assert classifier.classes[pred[0]] == "P" and conf[0] == 0.38
