"""Deterministic UCI failure and race cases that a healthy Stockfish rarely produces."""

from contextlib import contextmanager, nullcontext
from dataclasses import replace
from threading import Event
from unittest.mock import Mock, patch

import chess
import chess.engine
import pytest

from chess_overlay.config import EngineConfig
from chess_overlay.engine import stockfish_engine as sf


CONFIG = EngineConfig(stockfish_path=__file__, depth=18, threads=1, hash_mb=16, multipv=2)
TERMINAL = "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"


def _info(depth, rank, move):
    return dict(depth=depth, multipv=rank, pv=[chess.Move.from_uci(move)],
                score=chess.engine.PovScore(chess.engine.Cp(25), chess.WHITE))


def _backend(*packets):
    engine = Mock(id={"name": "Synthetic"}, options={
        "MultiPV": chess.engine.Option("MultiPV", "spin", 1, 1, 2, None),
        "Threads": chess.engine.Option("Threads", "spin", 1, 1, 1, None),
        "Hash": chess.engine.Option("Hash", "spin", 16, 16, 32, None),
    })
    engine.analysis.return_value = nullcontext(packets)
    return engine


@contextmanager
def _manager(engine, config=CONFIG):
    with patch.object(chess.engine.SimpleEngine, "popen_uci", return_value=engine):
        manager = sf.StockfishEngine(config)
        try:
            yield manager
        finally:
            manager.close()
            assert not manager._worker.is_alive()


@pytest.mark.parametrize("intermediate", [False, True])
def test_cancel_during_result_assembly_discards_obsolete_update(intermediate):
    engine = _backend(_info(14, 1, "e2e4"), _info(14, 2, "d2d4"))
    config = replace(CONFIG, use_movetime=not intermediate)
    stale = []
    entered, resume = Event(), Event()
    constructor = sf.AnalysisResult

    def prepare(**kwargs):
        if kwargs["fen"] == chess.STARTING_FEN:
            entered.set()
            assert resume.wait(5)
        return constructor(**kwargs)

    with patch.object(sf, "AnalysisResult", prepare), _manager(engine, config) as manager:
        manager.analyze_async(chess.STARTING_FEN, True, stale.append)
        try:
            assert entered.wait(5)
            manager.cancel_current()
        finally:
            resume.set()
        assert manager.analyze_sync(TERMINAL).is_final
        assert not stale


def test_configuration_failure_releases_process_and_allows_retry():
    engine = _backend(_info(15, 1, "e2e4"))
    engine.configure.side_effect = TimeoutError()
    with _manager(engine) as manager:
        failure = manager.analyze_sync(chess.STARTING_FEN)
        assert "TimeoutError" in failure.error and not manager.is_running
        assert engine.quit.called
        engine.configure.side_effect = None
        assert manager.analyze_sync(chess.STARTING_FEN).best_line.best_uci == "e2e4"
        assert not manager.last_error


def test_shutdown_interrupts_initial_uci_handshake():
    entered, stopped = Event(), Event()
    transport = Mock()
    transport.kill.side_effect = stopped.set

    def wait_for_uciok(cls, path, **kwargs):
        # SimpleEngine.popen constructs the engine before awaiting protocol.initialize().
        cls(transport, Mock())
        entered.set()
        stopped.wait(6)
        raise chess.engine.EngineTerminatedError("startup interrupted")

    with patch.object(chess.engine.SimpleEngine, "popen_uci", classmethod(wait_for_uciok)):
        manager = sf.StockfishEngine(CONFIG)
        try:
            assert entered.wait(5)
            manager.close()
            transport.kill.assert_called_once()
            assert not manager._worker.is_alive()
        finally:
            stopped.set()
            manager.close()


def test_uci_capabilities_and_last_resort_process_cleanup():
    engine = _backend(_info(15, 1, "e2e4"))
    del engine.options["MultiPV"]
    engine.quit.side_effect = engine.close.side_effect = TimeoutError()
    with _manager(engine, replace(CONFIG, threads=2, hash_mb=64)) as manager:
        result = manager.analyze_sync(chess.STARTING_FEN)
        assert result.best_line.best_uci == "e2e4"
        engine.configure.assert_called_once_with({"Threads": 1, "Hash": 32})
        assert engine.analysis.call_args.kwargs["multipv"] == 1
    engine.transport.kill.assert_called_once()


def test_partial_variations_never_promote_second_choice_or_mix_depths():
    engine = _backend(_info(15, 1, "e2e4"), _info(16, 2, "d2d4"), _info(16, 0, "c2c4"))
    with _manager(engine, replace(CONFIG, multipv=3)) as manager:
        result = manager.analyze_sync(chess.STARTING_FEN)
        assert engine.analysis.call_args.kwargs["multipv"] == 2
        assert result.depth == 15
        assert [line.best_uci for line in result.lines] == ["e2e4"]


def test_duplicate_during_rank_swap_keeps_last_complete_depth():
    engine = _backend(_info(13, 1, "c2c4"), _info(13, 2, "d2d4"),
                      _info(14, 1, "e2e4"), _info(14, 2, "d2d4"), _info(14, 1, "d2d4"))
    with _manager(engine) as manager:
        result = manager.analyze_sync(chess.STARTING_FEN)
        assert result.depth == 14
        assert [line.best_uci for line in result.lines] == ["e2e4", "d2d4"]


@pytest.mark.parametrize("packet", [_info(15, 1, "0000"), _info(15, 2, "d2d4")])
def test_no_usable_first_variation_is_an_error_only_for_live_positions(packet):
    with _manager(_backend(packet)) as manager:
        result = manager.analyze_sync(chess.STARTING_FEN)
        assert result.is_final and result.error and not result.lines
        assert not manager.analyze_sync(TERMINAL).error


@pytest.mark.parametrize("fen, first", [
    ("8/8/8/8/8/1k6/6p1/7K w - - 0 45", "h1g2"),
    ("8/8/8/8/8/1k6/8/R6K w - - 149 45", "h1h2"),
])
def test_variations_end_at_automatic_draw(fen, first):
    board = chess.Board(fen)
    moves = [chess.Move.from_uci(move) for move in (first, "b3b4")]
    assert sf._pv_to_san(board, moves) == ((first,), (board.san(moves[0]),))
    assert not board.move_stack
