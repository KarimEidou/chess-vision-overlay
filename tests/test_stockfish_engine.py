"""Real Stockfish 19 integration tests: MultiPV, mate puzzles, sign conventions, preemption, lifecycle."""

from __future__ import annotations

import threading
import time

import chess
import pytest

from chess_overlay.config import EngineConfig
from chess_overlay.engine.stockfish_engine import StockfishEngine

from .conftest import STOCKFISH_PATH


@pytest.fixture
def engine():
    assert STOCKFISH_PATH.exists(), f"Missing Stockfish binary at {STOCKFISH_PATH}"
    cfg = EngineConfig(
        stockfish_path=str(STOCKFISH_PATH),
        depth=12,
        multipv=3,
        threads=2,
        hash_mb=32,
    )
    eng = StockfishEngine(cfg)
    yield eng
    eng.close()


def test_starting_position_multipv3(engine: StockfishEngine):
    res = engine.analyze_sync(chess.STARTING_FEN, white_at_bottom=True, timeout=15.0)
    assert res.is_final
    assert len(res.lines) == 3
    assert [ln.rank for ln in res.lines] == [1, 2, 3]
    # Distinct opening moves with valid SAN & reasonable eval near 0
    best_ucis = [ln.best_uci for ln in res.lines]
    assert len(set(best_ucis)) == 3
    assert res.best_line is not None
    assert res.best_line.score_cp is not None
    assert -120 <= res.best_line.score_cp <= 150
    assert len(res.best_line.san_moves) >= 1


def test_mate_in_1_white_and_black_sign_convention(engine: StockfishEngine):
    # White to move: Qa8# or Qb7#? Use unambiguous back-rank mate: 6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1 -> Ra8#
    res_w = engine.analyze_sync("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", timeout=10.0)
    assert res_w.best_line is not None
    assert res_w.best_line.best_uci == "a1a8"
    assert res_w.best_line.best_san == "Ra8#"
    assert res_w.best_line.mate_in == 1  # Positive => White delivers mate!
    assert res_w.best_line.format_score() == "+M1"
    assert res_w.best_line.win_probability_white() > 0.95

    # Black to move: Ra1# -> mate_in MUST be -1 (White-perspective sign convention!)
    res_b = engine.analyze_sync("r5k1/8/8/8/8/8/5PPP/6K1 b - - 0 1", timeout=10.0)
    assert res_b.best_line is not None
    assert res_b.best_line.best_uci == "a8a1"
    assert res_b.best_line.best_san == "Ra1#"
    assert res_b.best_line.mate_in == -1  # Negative => Black delivers mate!
    assert res_b.best_line.format_score() == "-M1"
    assert res_b.best_line.win_probability_white() < 0.05


def test_terminal_checkmate_and_stalemate_do_not_hang(engine: StockfishEngine):
    # Scholar's mate checkmated position
    res_mate = engine.analyze_sync("r1bqkb1r/pppp1Qpp/2n2n2/4p3/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 4", timeout=5.0)
    assert res_mate.is_final
    assert res_mate.lines == ()

    # Stalemate
    res_stale = engine.analyze_sync("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", timeout=5.0)
    assert res_stale.is_final
    assert res_stale.lines == ()


def test_rapid_preemption_returns_latest_fen_cleanly(engine: StockfishEngine):
    fens = [
        chess.STARTING_FEN,
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
        "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2",
        "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1",
    ]
    done = threading.Event()
    final_results = []

    def _cb(res):
        if res.is_final:
            final_results.append(res)
            if res.fen == fens[-1]:
                done.set()

    for fen in fens:
        engine.analyze_async(fen, True, _cb)
        time.sleep(0.025)

    assert done.wait(timeout=12.0), "Final preempted FEN never completed"
    assert final_results[-1].fen == fens[-1]
    assert final_results[-1].best_line is not None
    assert final_results[-1].best_line.best_uci == "a1a8"
