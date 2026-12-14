import threading
import time
import chess
import pytest
from chess_overlay.autoplay import Autoplay, NeedAlternatives, position_key
from chess_overlay.models import AnalysisResult, EngineLine
from .test_autoplay import Mouse, RECT, position, EngineConfig, StockfishEngine, STOCKFISH_PATH


def cycle(white=True, rounds=1):
    board = chess.Board()
    session = Autoplay(Mouse(), RECT, position(board, white))
    for _ in range(rounds):
        for uci in ("g1f3", "g8f6", "f3g1", "f6g8"):
            if board.turn == white:
                session.pending = (board.parse_uci(uci), [])
            board.push_uci(uci)
            if board.turn == white:
                session.observe(position(board, white), RECT)
    if not white:
        board.push_uci("g1f3")
        session.observe(position(board, white), RECT)
    state = position(board, white)
    session.observe(state, RECT)
    assert sum(session.visits.values()) == 1 + 4 * rounds + int(not white)
    return session, state


def result(state, score=12, alt=6, mate=None):
    white = state.white_at_bottom
    moves = ("g1f3", "e2e4") if white else ("g8f6", "e7e5")
    sign = 1 if white else -1
    lines = [EngineLine(1, (moves[0],), (), sign * score, mate, 16)]
    if alt is not None:
        lines.append(EngineLine(2, (moves[1],), (), sign * alt, None, 16))
    return AnalysisResult(state.fen, "w" if white else "b", white, tuple(lines), is_final=True)


@pytest.mark.parametrize("white", [True, False])
@pytest.mark.parametrize("rounds", [1, 2])
def test_verified_cycle(white, rounds):
    session, state = cycle(white, rounds)
    def choose(**kwargs):
        return session.plan(state, result(state, **kwargs), RECT)[0].uci()
    usual, other = ("g1f3", "e2e4") if white else ("g8f6", "e7e5")
    assert choose() == usual
    session.play_for_win = True
    assert choose() == other
    assert choose(alt=-100) == usual
    assert choose(score=200) == (usual if rounds == 1 else other)
    if rounds == 1:
        assert choose(mate=3 if white else -3) == usual
    with pytest.raises(NeedAlternatives):
        choose(alt=None)
    assert choose(alt=None) == usual
    plan = session.plan(state, result(state), RECT)
    session.execute(state, plan)
    session.deadline = 0
    assert session.plan(state, result(state, alt=-500), RECT) == plan


def test_key_rights():
    b = chess.Board()
    key = position_key(b)
    b.castling_rights = 0
    assert key != position_key(b)
    b = chess.Board("8/8/8/3pP3/8/8/8/K6k w - d6 0 1")
    key = position_key(b)
    b.ep_square = None
    assert key != position_key(b)


def test_wider_search():
    engine = StockfishEngine(EngineConfig(stockfish_path=str(STOCKFISH_PATH), multipv=1,
                                          use_movetime=True, movetime_ms=150))
    done = threading.Event()
    finals = []
    def callback(res):
        if res.is_final:
            finals.append(res)
            done.set()
    try:
        assert len(engine.analyze_sync(chess.STARTING_FEN).lines) == 1
        start = time.perf_counter()
        engine.analyze_async(chess.STARTING_FEN, True, callback, min_lines=3)
        assert done.wait(5)
        print("Wider search ms", round((time.perf_counter()-start)*1000, 2))
        assert len(finals[0].lines) == 3
        assert len(engine.analyze_sync(chess.STARTING_FEN).lines) == 1
    finally:
        engine.close()


def test_stockfish_prefers_fresh_winning_line():
    board = chess.Board()
    board.remove_piece_at(chess.D8)
    state = position(board)
    engine = StockfishEngine(EngineConfig(stockfish_path=str(STOCKFISH_PATH), multipv=3,
                                          use_movetime=True, movetime_ms=300))
    try:
        analysis = engine.analyze_sync(state.fen)
        session = Autoplay(Mouse(), RECT, state)
        session.play_for_win = True
        first = session.plan(state, analysis, RECT)[0]
        board.push(first)
        # Simulate two previous sightings of Stockfish's preferred continuation.
        session.visits[position_key(board)] = 2
        plan = session.plan(state, analysis, RECT)
        chosen = next(line for line in analysis.lines if line.best_uci == plan[0].uci())
        assert plan[0] != first and chosen.score_cp > 0
        assert session.execute(state, plan)
        assert session.mouse.moves == [plan[1]]
    finally:
        engine.close()
