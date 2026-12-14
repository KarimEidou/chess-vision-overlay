"""Release regression checks for move tracking, recognition and UI timing."""
from unittest.mock import patch

import chess
import cv2
import numpy as np
import pytest

from chess_overlay.ui.motion import EvaluationMotion
from chess_overlay.vision.board_detector import _patch_means, _compute_forward_gradients, _score_candidate_grid
from chess_overlay.vision.piece_classifier import PieceClassifier, extract_64_squares_rgb, extract_selected_squares_rgb
from chess_overlay.vision.state_tracker import _find_1ply_transition
from .conftest import MODEL_PATH, render_board_bgr


@pytest.mark.parametrize("size", [320,384,387,400,512,640,816])
def test_full_and_incremental_tiles_match(size):
    frame = np.random.default_rng(size).integers(0,256,(size,size,3),dtype=np.uint8)
    np.testing.assert_array_equal(extract_64_squares_rgb(frame),extract_selected_squares_rgb(frame,range(64)))


@pytest.mark.parametrize("size",[160,387,512,816])
def test_sparse_samples_and_grid_match_full_reference(qapp,size):
    board = render_board_bgr(chess.STARTING_FEN,board_px=size)
    rng = np.random.default_rng(size)
    x,y = rng.integers(0,size,(2,2,8))
    avg = cv2.boxFilter(board,cv2.CV_32F,(9,11),borderType=cv2.BORDER_REPLICATE)
    expected = np.stack([avg[yy[:,None],xx] for yy in y for xx in x],axis=2)
    np.testing.assert_allclose(_patch_means(board,x,y,9,11),expected,atol=0.0001)
    assert _score_candidate_grid(board,0,0,size,size) == _score_candidate_grid(
        board,0,0,size,size,*_compute_forward_gradients(board))


def test_frame_cache_isolation_and_invalidation(qapp):
    model = PieceClassifier(MODEL_PATH)
    data = render_board_bgr(chess.STARTING_FEN)
    first = model.classify_board(data)
    first.class_probs.fill(0)
    assert model.classify_board(data).class_probs.max() > .9
    with patch.object(model,"_run_squares_inference", wraps=model._run_squares_inference) as run:
        model.classify_board(data.copy())
        assert not run.called
        data[30,30,0] ^= 1
        model.classify_board(data)
        assert run.call_count == 1
        model.use_calibration = True
        model.classify_board(data)
        assert run.call_count == 2


@pytest.mark.parametrize("uci",["e1g1","e1c1","e8g8","e8c8"])
def test_masked_castling(uci):
    turn = "w" if uci[1]=="1" else "b"
    before = chess.Board(f"r3k2r/8/8/8/8/8/8/R3K2R {turn} KQkq - 0 1")
    after = before.copy()
    after.push_uci(uci)
    actual, move = _find_1ply_transition(before,after.board_fen())
    assert move.uci()==uci and actual.fen()==after.fen()


def test_animation_elapsed_time_retarget_and_stop():
    anim = EvaluationMotion()
    with patch("time.perf_counter") as clock:
        clock.return_value = 0
        anim.aim(0.5,0.9)
        clock.return_value = .096
        assert anim.sample()==pytest.approx(.7)
        anim.aim(anim.sample(),.1)
        assert anim.sample()==pytest.approx(.7)
        clock.return_value = .3
        assert anim.sample()==.1


def test_intermediate_frame_does_not_duplicate_click(qapp):
    from scripts.replay_checks import recovery
    assert recovery() == (1,1)
