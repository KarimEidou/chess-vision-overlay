"""Stress regressions for full and incremental square recognition."""

import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import chess
import cv2
import numpy as np
import pytest

from chess_overlay.vision.piece_classifier import (
    CLASSES,
    PieceClassifier,
    _compute_patch_descriptor,
    extract_64_squares_rgb,
    extract_selected_squares_rgb,
)

from .conftest import MODEL_PATH, render_board_bgr


@pytest.fixture
def classifier():
    return PieceClassifier(MODEL_PATH, num_threads=1)


@pytest.mark.parametrize("size", [160, 180, 255, 287, 288, 289])
def test_small_board_resampling_matches_for_incremental_scans(size):
    frame = np.random.default_rng(size).integers(0, 256, (size, size, 3), dtype=np.uint8)
    full = extract_64_squares_rgb(frame)
    np.testing.assert_array_equal(full, extract_selected_squares_rgb(frame, range(64)))


@pytest.mark.parametrize("shape", [(384, 392), (512, 384), (391, 384)])
def test_rectangular_tiles_match_at_resize_boundary(shape):
    board = np.random.default_rng(42).integers(0, 256, (*shape, 3), dtype=np.uint8)
    full = extract_64_squares_rgb(board, input_size=np.uint8(48))
    np.testing.assert_array_equal(full, extract_selected_squares_rgb(board, range(64)))


def test_invalid_crops_fail_consistently_with_a_warm_cache(classifier):
    board = np.zeros((384, 384, 3), dtype=np.uint8)
    classifier.classify_board(board)
    for invalid in (board.astype(np.uint16), board.astype(np.float32), board[:, :, :2]):
        with pytest.raises(ValueError, match="BGR"):
            classifier.classify_board(invalid)
        with pytest.raises(ValueError, match="BGR"):
            extract_selected_squares_rgb(invalid, [0])
    with pytest.raises(ValueError):
        extract_selected_squares_rgb(board, [-9])
    with pytest.raises(ValueError):
        extract_64_squares_rgb(board, input_size=0)


def test_empty_dirty_scan_keeps_previous_probabilities_independent(classifier):
    board = np.zeros((64, 64, 3), dtype=np.uint8)
    prev = classifier.classify_board(board)
    result = classifier.classify_dirty_squares(board, prev, [-1, 64])
    assert result.inference_ms == 0
    assert not np.shares_memory(prev.class_probs, result.class_probs)
    assert classifier.classify_dirty_squares(board, replace(prev, class_probs=None), []).class_probs is None


def test_dirty_celtic_king_keeps_zoom_confirmation(qapp, classifier):
    image = render_board_bgr(chess.STARTING_FEN, board_px=512, style="celtic", split="test")
    full = classifier.classify_board(image)
    assert full.grid[0][4] == "k"
    dirty = classifier.classify_dirty_squares(image, full, [4, 60])
    assert dirty.grid == full.grid
    np.testing.assert_allclose(dirty.class_probs, full.class_probs, atol=1e-6)


def test_dirty_queen_does_not_replace_a_king_outside_the_batch(qapp, classifier):
    image = render_board_bgr(chess.STARTING_FEN)
    prev = classifier.classify_board(image)
    prediction = np.zeros((1, 13), dtype=np.float32)
    prediction[0, CLASSES.index("Q")] = 0.9
    prediction[0, CLASSES.index("K")] = 0.1
    classifier._predict = Mock(return_value=prediction)
    dirty = classifier.classify_dirty_squares(image, prev, [59])
    assert dirty.grid[7][3:5] == ("Q", "K")
    classifier._predict.assert_called_once()


def test_king_arrival_and_departure_recheck_unchanged_crown(qapp, classifier):
    image = np.full((384, 384, 3), (181, 217, 240), np.uint8)
    tile = image[:48, :48]
    tile[:] = (86, 150, 118)
    for color, width in ((247, -1), (12, 2)):
        cv2.ellipse(tile, (24, 48), (4, 14), 0, 0, 360, (color,) * 3, width, cv2.LINE_AA)
    before = classifier.classify_board(image)
    king = render_board_bgr(chess.STARTING_FEN, board_px=384, draw_coords=False)[336:, 192:240]
    for contents in (king, (181, 217, 240)):
        image[48:96, :48] = contents
        dirty = classifier.classify_dirty_squares(image, before, [8])
        full = classifier.classify_board(image)
        assert dirty.grid == full.grid
        np.testing.assert_allclose(dirty.class_probs, full.class_probs, atol=1e-6)
        before = full


def test_bad_onnx_batch_does_not_poison_retry(classifier):
    tiles = np.zeros((2, 48, 48, 3), dtype=np.uint8)
    tiles[1] = 255
    good = np.zeros((2, 13), dtype=np.float32)
    bad = [good[:1], good[:, :12], np.full_like(good, np.nan), good.astype(np.uint8)]
    classifier._session = Mock()
    classifier._session.run.side_effect = [[rows] for rows in [*bad, good]]
    for _ in bad:
        with pytest.raises(ValueError, match="ONNX"):
            classifier._predict(tiles)
        assert not classifier._logits
    np.testing.assert_allclose(classifier._predict(tiles), 1 / 13)


def test_model_shape_and_probability_order_survive_stale_metadata(tmp_path, monkeypatch):
    model = tmp_path / "model.onnx"
    model.touch()
    session = Mock()
    session.get_inputs.return_value = [SimpleNamespace(name="squares", shape=["batch", 3, 48, 48])]
    session.get_outputs.return_value = [SimpleNamespace(name="logits")]
    monkeypatch.setattr("chess_overlay.vision.piece_classifier.ort.InferenceSession", Mock(return_value=session))
    for labels, empty_column in ((["P"] * 13, 0), (CLASSES[::-1], 12)):
        meta = {"input_size": 49, "classes": labels}
        (tmp_path / "model_meta.json").write_text(json.dumps(meta), encoding="utf-8")
        logits = np.zeros((1, 13), dtype=np.float32)
        logits[0, empty_column] = 12
        session.run.return_value = [logits]
        classifier = PieceClassifier(model)
        assert classifier.input_size == 48
        result = classifier.classify_board(np.zeros((384, 384, 3), dtype=np.uint8))
        assert result.grid[0][0] == "."
        assert result.class_probs[0, 0, 0] > 0.99


def test_calibration_rejects_corrupt_vectors_without_replacing_good_data(qapp, classifier, tmp_path):
    classifier.calibrate_from_starting_board(render_board_bgr(chess.STARTING_FEN))
    saved = classifier._calib_templates
    empty = _compute_patch_descriptor(np.zeros((48, 48, 3), dtype=np.uint8))
    path = tmp_path / "bad.npz"
    remaining = {f"cls_{i}": np.stack(rows) for i, rows in saved.items() if i != 1}
    np.savez(path, **remaining)
    assert not classifier.load_calibration(path)
    for row in (empty[:16], empty, np.full_like(empty, np.nan), empty * 100):
        np.savez(path, cls_1=row[None], **remaining)
        assert not classifier.load_calibration(path)
        assert classifier._calib_templates is saved


def test_calibration_rejects_misleading_start_positions(qapp, classifier):
    board = chess.Board()
    board.push_uci("e2e4")
    moved = render_board_bgr(board.fen(), board_px=384, style="maestro")
    cv2.circle(moved, (216, 312), 6, (80, 80, 80), -1)
    swapped = render_board_bgr(chess.STARTING_FEN.replace("RNBQK", "RNBKQ"))
    faint = np.full((384, 384, 3), 128, np.uint8)
    cells = faint.reshape(8, 48, 8, 48, 3)
    cells[:2, 14:34, :, 14:34] = 115
    cells[6:, 14:34, :, 14:34] = 141
    for image in (moved, swapped, faint):
        with pytest.raises(ValueError):
            classifier.calibrate_from_starting_board(image)
        assert not classifier.is_calibrated


def test_calibration_preserves_cnn_empty_at_float32_cutoff(classifier):
    tile = np.zeros((48, 48, 3), dtype=np.uint8)
    tile[10:38, 10:38] = 255
    classifier._calib_templates = {1: [_compute_patch_descriptor(tile)]}
    classifier.use_calibration = True
    probs = np.full((1, 13), 0.52 / 12, dtype=np.float32)
    probs[0, 0] = 0.48
    classifier._predict = Mock(return_value=probs)
    indices, _, _ = classifier._run_squares_inference(tile[None])
    assert classifier.classes[indices[0]] == "."
