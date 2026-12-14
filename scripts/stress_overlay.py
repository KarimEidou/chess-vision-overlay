"""Exercise both sides through the real vision, engine, HUD and autoplay loop.

The only board and input device are in memory. Run from a developer checkout
with python -m scripts.stress_overlay --games 4 --plies 40.
"""
from __future__ import annotations

import argparse
import os
import random
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import chess
import numpy as np
from PySide6.QtWidgets import QApplication

from chess_overlay.config import AppConfig, EngineConfig
from chess_overlay.engine import StockfishEngine
from chess_overlay.models import chess_square_to_grid
from chess_overlay.pipeline import controller
from chess_overlay.ui import overlay_window
from chess_overlay.ui.main_window import MainWindow
from chess_overlay.vision.board_detector import BoardDetector
from chess_overlay.vision.piece_classifier import PieceClassifier
from tests.conftest import MODEL_PATH, STOCKFISH_PATH, embed_board_in_desktop, render_board_bgr
from tests.test_autoplay import Mouse
from tests.test_pipeline_and_ui import _MockCapturer


def play(app, number, limit, seed):
    rng = random.Random(seed + number)
    white = number % 2 == 0
    size = (512, 448, 576, 400)[number % 4]
    left, top = 245, 106
    board = chess.Board()
    mouse = Mouse()
    events = []
    timings = []

    def desktop():
        marks = []
        if board.move_stack:
            move = board.peek()
            marks = [chess_square_to_grid(s, white) for s in (move.from_square, move.to_square)]
        frame = render_board_bgr(board.fen(), board_px=size, white_at_bottom=white, highlights=marks)
        return embed_board_in_desktop(frame, 1280, 800, left, top)

    cap = _MockCapturer(desktop())
    cfg = AppConfig(engine=EngineConfig(stockfish_path=str(STOCKFISH_PATH), threads=1, hash_mb=16,
                                        depth=8, use_movetime=False, multipv=1))
    cfg.ui.play_for_win = number % 4 >= 2
    model = PieceClassifier(MODEL_PATH)
    engine = StockfishEngine(cfg.engine)
    ctl = controller.PipelineController(cfg, cap, BoardDetector(), model, engine)
    ctl.autoplay_changed.connect(lambda active, message: events.append((active, message)))

    def wait(condition, stage):
        deadline = time.monotonic() + 12
        while True:
            app.processEvents()
            if condition():
                return
            if time.monotonic() > deadline or ctl._autoplay is None:
                raise AssertionError(
                    f"Game {number + 1}, ply {board.ply()}, {stage}, {board.fen()}, "
                    f"status {getattr(ctl._autoplay, 'status', events)}, "
                    f"recognized {getattr(ctl._tracker.current_state, 'fen', None)}"
                )
            time.sleep(0.005)

    def confirmed():
        expected = session.expected
        return (expected is not None and expected.turn == board.turn
                and expected.board_fen() == board.board_fen() and not session.pending)

    try:
        with tempfile.TemporaryDirectory() as folder, patch.object(controller, "WindowsMouse", return_value=mouse), \
                patch.object(overlay_window, "_USER32", None), patch.object(overlay_window, "_GET_WIN_LONG_PTR", None):
            win = MainWindow(cfg, cap, ctl, engine, config_path=Path(folder) / "config.json",
                             enable_system_integrations=False)
            try:
                win.move(1350, 50)
                win.show()
                win._toggle_autoplay()
                session = ctl._autoplay
                assert session and win._auto_active and win.overlay._eval_only
                ctl.start()
                wait(lambda: session.expected is not None, "initial board")
                assert session.white == white and session.expected.board_fen() == board.board_fen()
                moves = 0
                while board.ply() < limit and not board.is_game_over():
                    if board.turn == white:
                        start = time.monotonic()
                        wait(lambda: len(mouse.moves) > moves and session.pending is not None, "input")
                        timings.append(1000 * (time.monotonic() - start))
                        moves += 1
                        assert len(mouse.moves) == moves, "Duplicate or missing input"
                        assert session.expected.board_fen() == board.board_fen()
                        assert session.expected.turn == board.turn
                        move = session.pending[0]
                        assert move in board.legal_moves, (board.fen(), move)
                        for point, sq in zip(mouse.moves[-1], (move.from_square, move.to_square), strict=True):
                            row, col = chess_square_to_grid(sq, white)
                            assert abs(point[0] - left - (col + 0.5) * size / 8) <= 4
                            assert abs(point[1] - top - (row + 0.5) * size / 8) <= 4
                    else:
                        move = rng.choice(sorted(board.legal_moves, key=chess.Move.uci))
                    board.push(move)
                    # Every fourth input receives an immediate reply. The scanner sees
                    # only the resulting two-ply transition, never the intervening frame.
                    if (board.turn != white and moves % 4 == 0 and board.ply() < limit
                            and not board.is_game_over()):
                        board.push(rng.choice(sorted(board.legal_moves, key=chess.Move.uci)))
                    if board.ply() == 5:
                        mouse.focus = False
                        wait(lambda: session.interrupted, "focus lost")
                        assert len(mouse.moves) == moves
                    cap.set_frame(desktop())
                    mouse.focus = True
                    if board.is_game_over():
                        wait(lambda: ctl._autoplay is None, "automatic stop")
                        app.processEvents()
                        assert events[-1] == (False, session.result_message(board)), events
                    elif board.turn != white or board.ply() == limit:
                        wait(confirmed, "placement verification")
                ctl.set_paused(True)
                app.processEvents()
                assert ctl._autoplay is None and not win._auto_active and len(mouse.moves) == moves
                print(f"Game {number + 1}, {engine.engine_name}, {'white' if white else 'black'}, "
                      f"{size}px, {board.ply()} plies, {moves} inputs, {board.result()}", flush=True)
                return board.ply(), timings
            finally:
                ctl.stop()
                win.close()
                app.processEvents()
    finally:
        engine.close()
        assert not engine._worker.is_alive(), "Engine worker did not exit"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=2)
    parser.add_argument("--plies", type=int, default=20)
    parser.add_argument("--seed", type=int, default=135)
    args = parser.parse_args()
    if args.games < 1 or args.plies < 2 or args.plies % 2:
        parser.error("Use a positive game count and an even number of plies (at least two).")
    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)
    total, samples = 0, []
    for n in range(args.games):
        plies, delays = play(app, n, args.plies, args.seed)
        total += plies
        samples.extend(delays)
    median, p95 = np.percentile(samples, [50, 95])
    print(f"{total} plies, {len(samples)} verified inputs, wait median {median:.1f} ms, p95 {p95:.1f} ms")


if __name__ == "__main__":
    main()
