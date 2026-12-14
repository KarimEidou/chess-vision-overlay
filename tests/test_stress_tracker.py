"""Deterministic frame sequences for chess history and ambiguous observations."""

from dataclasses import replace

import chess
import pytest

from chess_overlay.models import chess_square_to_grid, uci_to_grid_coords
from chess_overlay.vision.state_tracker import StateTracker, _infer_turn_from_highlights
from tests.test_state_tracker import _board_to_classification as frame
from tests.test_state_tracker import _board_to_prob_classification as probabilities


def test_rejected_frame_breaks_consecutive_consensus():
    good = frame(chess.Board())
    for bad in (
        replace(good, mean_confidence=0.1),
        replace(good, mean_confidence=float("nan")),
        replace(good, mean_confidence=float("inf")),
        replace(good, grid=good.grid[:-1]),
        replace(good, confidences=good.confidences[:-1]),
    ):
        tracker = StateTracker(stability_frames=2)
        assert tracker.update(good) is None
        assert tracker.update(bad) is None
        assert tracker.update(good) is None
        assert tracker.update(good).fen == chess.STARTING_FEN


@pytest.mark.parametrize("white", [True, False])
def test_occluded_king_cannot_capture_an_unchanged_rook(white):
    board = chess.Board("4k3/8/8/8/8/8/4r3/4K3 w - - 0 1")
    tracker = StateTracker(stability_frames=1)
    scores = {chess_square_to_grid(chess.E2, white): {"r": 0.92, "K": 0.08}}
    original = tracker.update(probabilities(board, white, overrides=scores))
    scores[chess_square_to_grid(chess.E1, white)] = {".": 0.99}
    assert tracker.update(probabilities(board, white, overrides=scores)) is None
    assert tracker.current_state is original


@pytest.mark.parametrize("white", [True, False])
def test_tied_king_candidates_do_not_depend_on_scan_order(white):
    board = chess.Board("8/8/8/8/8/8/8/4K3 w - - 0 1")
    scores = {chess_square_to_grid(sq, white): {"q": 0.55, "k": 0.45} for sq in (chess.C7, chess.G7)}
    assert StateTracker(stability_frames=1).update(probabilities(board, white, overrides=scores)) is None


@pytest.mark.parametrize("white", [True, False])
@pytest.mark.parametrize("mode", ["immediate", "late", "resume"])
def test_exact_double_push_highlight_recovers_en_passant(white, mode):
    board = chess.Board()
    for move in ("a2a4", "h7h6", "a4a5", "b7b5"):
        board.push_uci(move)
    tracker = StateTracker(stability_frames=1)
    observed = frame(board, white)
    if mode != "immediate":
        assert not tracker.update(observed).turn_confirmed
        if mode == "resume":
            tracker.suspend_board_lock()
    pair = uci_to_grid_coords("b7b5", white)
    state = tracker.update(observed, pair)
    assert state.turn_confirmed and tracker.is_turn_confirmed
    assert state.highlighted_squares == pair
    assert state.fen.split()[1:4] == ["w", "KQkq", "b6"]
    board.push_uci("a5b6")
    assert tracker.update(frame(board, white)).last_move_uci == "a5b6"


@pytest.mark.parametrize("white", [True, False])
def test_turn_override_and_same_orientation_preserve_verified_history(white):
    tracker = StateTracker(stability_frames=1)
    board = chess.Board()
    tracker.update(frame(board, white))
    tracker.configure(turn_mode="b")
    assert tracker.configure(turn_mode="auto")[0].turn == "w"
    for move in ("e2e4", "a7a6", "e4e5", "d7d5"):
        board.push_uci(move)
        tracker.update(frame(board, white))
    state = tracker.update(frame(board, white), force_commit=True)
    assert state.last_move_uci == "d7d5"
    tracker.configure(orientation_mode="white" if white else "black")
    assert tracker.current_state.fen == board.fen()
    assert tracker.configure(turn_mode="b")[0].turn == "b"
    restored, changed = tracker.configure(turn_mode="auto")
    assert changed and restored.turn_confirmed and tracker.is_turn_confirmed
    assert restored.fen == board.fen()
    board.push_uci("g1f3")
    tracker.update(frame(board, white))
    board.pop()
    assert tracker.update(frame(board, white)).fen == board.fen()


def test_unconfirmed_manual_turn_without_evidence_stays_unconfirmed_on_auto():
    board = chess.Board()
    board.push_uci("e2e4")
    tracker = StateTracker(stability_frames=1)
    assert not tracker.update(frame(board)).turn_confirmed
    assert tracker.configure(turn_mode="b")[0].turn_confirmed and tracker.is_turn_confirmed
    auto, _ = tracker.configure(turn_mode="auto")
    assert auto.turn == "b" and not auto.turn_confirmed and not tracker.is_turn_confirmed


@pytest.mark.parametrize("white", [True, False])
@pytest.mark.parametrize("step", [1, 2])
def test_legal_repetitions_keep_lost_castling_rights(white, step):
    board = chess.Board()
    tracker = StateTracker(stability_frames=1)
    tracker.update(frame(board, white))
    for ply, move in enumerate("g1f3 g8f6 h1g1 h8g8 g1h1 g8h8 f3g1 f6g8".split(), 1):
        board.push_uci(move)
        if ply % step:
            continue
        state = tracker.update(frame(board, white), uci_to_grid_coords(move, white))
        assert state.fen == board.fen()
        assert state.last_move_uci == move
    assert tracker.update(frame(board, white), force_commit=True).fen == board.fen()
    tracker.suspend_board_lock()
    assert tracker.update(frame(board, not white)).fen == board.fen()


@pytest.mark.parametrize("white", [True, False])
def test_late_previous_move_and_uncastled_king_rook_cannot_flip_turn(white):
    board = chess.Board()
    tracker = StateTracker(stability_frames=1)
    tracker.update(frame(board, white))
    board.push_uci("e2e4")
    tracker.update(frame(board, white))
    board.push_uci("e7e5")
    state = tracker.update(frame(board, white), uci_to_grid_coords("e2e4", white))
    assert state.fen == board.fen()
    assert _infer_turn_from_highlights(state.grid, uci_to_grid_coords("e1h1", white), white) is None
    tracker.configure(turn_mode="b")
    assert tracker.configure(turn_mode="auto")[0].fen == board.fen()


@pytest.mark.parametrize("line", [
    "e2e3 e7e5 e3e4",
    "g1f3 e7e5 f3g1",
    "e2e4 e7e6 g1f3 e6e5",
    "e2e3 e7e6 e3e4 e6e5",
])
def test_exact_last_move_disambiguates_skipped_intermediate_squares(line):
    tracker = StateTracker(stability_frames=1)
    board = chess.Board()
    tracker.update(frame(board))
    for move in line.split():
        board.push_uci(move)
    state = tracker.update(frame(board), uci_to_grid_coords(move, True))
    assert state.fen == board.fen()
    assert state.last_move_uci == move


def test_forced_refresh_and_resume_respect_checkmate_over_manual_turn():
    board = chess.Board("k7/2P5/K7/8/8/8/8/8 w - - 0 1")
    tracker = StateTracker(stability_frames=1, turn_mode="w")
    tracker.update(frame(board))
    board.push_uci("c7c8q")
    assert board.is_checkmate()
    assert tracker.update(frame(board)).turn == "b"
    assert tracker.update(frame(board), force_commit=True).fen == board.fen()
    tracker.suspend_board_lock()
    assert tracker.update(frame(board)).fen == board.fen()


def test_same_highlights_allow_correcting_a_promotion_choice():
    board = chess.Board("k7/2P5/K7/8/8/8/8/8 w - - 0 1")
    tracker = StateTracker(stability_frames=1)
    tracker.update(frame(board))
    pair = uci_to_grid_coords("c7c8q", True)
    board.push_uci("c7c8q")
    tracker.update(frame(board), pair)
    board.pop()
    board.push_uci("c7c8n")
    observed = frame(board)
    assert not tracker.is_queued_premove_grid(observed.grid, highlighted_squares=pair)
    assert tracker.update(observed, pair).fen == board.fen()


def test_rejected_position_does_not_lock_orientation_and_sparse_rotation_preserves_fen():
    tracker = StateTracker(stability_frames=1)
    adjacent = chess.Board("8/8/8/8/3K4/3k4/8/8 w - - 0 1")
    assert tracker.update(frame(adjacent)) is None
    board = chess.Board("7k/8/8/8/8/1R6/8/2K5 w - - 0 1")
    assert tracker.update(frame(board)).fen == board.fen()
    rotated = tracker.update(frame(board, False))
    assert not rotated.white_at_bottom and rotated.fen == board.fen()


def test_weak_single_square_observations_cannot_advance_a_correction(monkeypatch):
    board = chess.Board("5rk1/5p2/3b1qp1/3P4/4Q1Pr/7n/P4P2/R3R2K b - - 0 32")
    pair = uci_to_grid_coords("h1g1", True)
    tracker = StateTracker(stability_frames=3)
    stale = probabilities(board, overrides={(5, 7): {"b": 0.97}})
    tracker.update(stale, pair, force_commit=True)
    tracker.confirm_legal_sequence(chess.Board(tracker.current_state.fen))
    strong = probabilities(board)
    weak = probabilities(board, overrides={(5, 7): {"n": 0.51, "b": 0.49}})
    monkeypatch.setattr("chess_overlay.vision.state_tracker.time.perf_counter", lambda: now)
    for i, observed in enumerate((strong, weak, strong, strong, strong)):
        now = 10.0 + i * 0.125
        tracker.update(observed, pair)
        assert tracker.current_state.grid == (stale.grid if i < 4 else strong.grid)
    phantom = probabilities(board, overrides={(3, 4): {"n": 0.51}})
    for _ in range(3):
        assert tracker.update(phantom) is None
    assert tracker.current_state.grid == strong.grid
