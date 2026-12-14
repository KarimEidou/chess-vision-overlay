"""Lifecycle, recovery and cancellation tests using the project's own UCI process."""

from __future__ import annotations

from dataclasses import replace
import random
import threading
import time

import chess
import pytest

from chess_overlay.config import EngineConfig
from chess_overlay.engine import StockfishEngine
from .conftest import STOCKFISH_PATH

MATE = "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1"
STALEMATE = "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"
CONFIG = EngineConfig(stockfish_path=str(STOCKFISH_PATH), depth=6, threads=1, hash_mb=16, multipv=3)
DEEP = replace(CONFIG, use_movetime=False, depth=24)


def wait_until(predicate, timeout=5):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "Stockfish did not reach the expected state"
        time.sleep(0.005)


@pytest.fixture
def engine():
    manager = StockfishEngine(CONFIG)
    try:
        yield manager
    finally:
        manager.close()
        assert not manager._worker.is_alive()


def test_failing_consumers_do_not_kill_the_worker(engine, caplog):
    # Exercise terminal, syntax error and normal best-move notifications.
    for fen in (STALEMATE, "broken", chess.STARTING_FEN):
        received = threading.Event()

        def failing_callback(result):
            received.set()
            raise RuntimeError("test consumer failure")

        engine.analyze_async(fen, True, failing_callback)
        assert received.wait(5)
        assert engine.analyze_sync(MATE, timeout=5).best_line.best_san == "Ra8#"
    assert caplog.text.count("test consumer failure") >= 3


def test_timeout_stops_only_its_own_search(engine):
    engine.update_config(DEEP)
    assert engine.analyze_sync(STALEMATE).is_final
    with pytest.raises(TimeoutError):
        engine.analyze_sync(chess.STARTING_FEN, timeout=0.10)
    wait_until(lambda: engine._active_analysis is None and engine._latest_job is None, timeout=1)

    # A timeout from a superseded sync caller must not cancel a subsequent job.
    failed = threading.Event()

    def short_request():
        try:
            engine.analyze_sync(chess.STARTING_FEN, timeout=0.25)
        except TimeoutError:
            failed.set()

    caller = threading.Thread(target=short_request)
    caller.start()
    wait_until(lambda: engine._active_analysis is not None)
    new_id = engine.analyze_async(chess.STARTING_FEN, True, lambda _: None)
    caller.join(2)
    assert failed.is_set() and not engine._is_job_stale(new_id)


@pytest.mark.parametrize("change", [dict(hash_mb=32), dict(depth=6), dict(multipv=1)])
def test_config_change_invalidates_partial_search(engine, change):
    engine.update_config(DEEP)
    results = []
    engine.analyze_async(chess.STARTING_FEN, True, results.append)
    wait_until(lambda: engine._active_analysis is not None)
    engine.update_config(replace(DEEP, **change))
    wait_until(lambda: engine._active_analysis is None, timeout=1)
    assert not any(result.is_final for result in results)
    engine.update_config(CONFIG)
    result = engine.analyze_sync(chess.STARTING_FEN, timeout=5)
    assert result.depth == CONFIG.depth and len(result.lines) == CONFIG.multipv


def test_unavailable_path_then_recovery_and_crash_restart(engine, tmp_path):
    engine.update_config(replace(CONFIG, stockfish_path=str(tmp_path / "missing.exe")))
    result = engine.analyze_sync(chess.STARTING_FEN, timeout=5)
    assert result.error and not result.lines and not engine.is_running
    engine.update_config(CONFIG)
    assert engine.analyze_sync(MATE, timeout=5).best_line.best_san == "Ra8#"
    first = engine._engine
    # Terminate only this fixture's private subprocess. No process-name lookup.
    first.transport.kill()
    first.returncode.result(timeout=5)
    assert engine.analyze_sync(MATE, timeout=5).best_line.best_san == "Ra8#"
    assert engine.is_running and not engine.last_error and engine._engine is not first


def test_rapid_alternating_searches_keep_legal_unique_pvs(engine):
    rng = random.Random(135)
    board = chess.Board()
    for ply in range(30):
        for _ in range(10):
            engine.analyze_async(board.fen(), True, lambda _: None)
            engine.cancel_current()
        board.push(rng.choice(list(board.legal_moves)))
        result = engine.analyze_sync(board.fen(), bool(ply % 2), timeout=5)
        assert result.fen == board.fen() and result.white_at_bottom == bool(ply % 2)
        assert result.is_final and not result.error
        assert len(result.lines) == len({line.best_uci for line in result.lines}) == min(
            CONFIG.multipv, board.legal_moves.count()
        )
        for line in result.lines:
            scratch = board.copy(stack=False)
            for uci, san in zip(line.uci_moves, line.san_moves, strict=True):
                assert scratch.parse_san(san).uci() == uci
                scratch.push_uci(uci)


def test_close_from_callback_does_not_leave_a_subprocess(engine):
    complete = threading.Event()
    wait_until(lambda: engine.is_running)
    process = engine._engine

    def cleanup(_):
        engine.close()
        complete.set()

    engine.analyze_async(STALEMATE, True, cleanup)
    assert complete.wait(5)
    process.returncode.result(timeout=5)
    with pytest.raises(RuntimeError, match="closed"):
        engine.analyze_async(MATE, True, lambda _: None)
