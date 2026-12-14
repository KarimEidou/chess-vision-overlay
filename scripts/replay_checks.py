"""Reproduce move confirmation and interruptions without sending mouse input."""
from types import SimpleNamespace
from unittest.mock import patch
import chess
import numpy as np
from chess_overlay import __version__
from chess_overlay.autoplay import WindowsMouse, Autoplay
from chess_overlay.models import BoardRect
from chess_overlay.vision.state_tracker import _find_1ply_transition
from chess_overlay.pipeline.controller import PipelineController
from tests.conftest import QApplication, MODEL_PATH, STOCKFISH_PATH, render_board_bgr
from tests.test_pipeline_and_ui import _MockCapturer, AppConfig, BoardDetector, StockfishEngine, PieceClassifier


def trajectory():
    m = WindowsMouse.__new__(WindowsMouse)
    peaks = []
    for length in [80,102,144,204,285,410,650,816,1080]:
        coords = [(0,0)]
        def send(count, p, size):
            event = p._obj.mouse
            coords.append((event.x*1920//65536,event.y*1080//65536))
            return 1
        m.user = SimpleNamespace(GetSystemMetrics=lambda i:(0,0,1920,1080)[i-76],SendInput=send)
        m.focused = lambda points: True
        m.busy = lambda: False
        m._cursor = lambda: coords[-1]
        m._at = lambda pt: pt == coords[-1]
        dest = (length,length//2)
        with patch("time.sleep"):
            assert m._glide(dest,[dest],lambda:True)
        assert coords[-1] == dest
        peaks.append(np.max(np.diff(np.array(coords)[:,0]))/length)
    print("Median largest requested horizontal cursor step, fraction of distance",round(float(np.median(peaks)),4))


def legal_replay():
    import random
    rng = random.Random(130)
    checked = 0
    for _ in range(30):
        board = chess.Board()
        for _ in range(60):
            moves = sorted(board.legal_moves,key=lambda m:m.uci())
            if not moves:
                break
            move = rng.choice(moves)
            new = board.copy(stack=False)
            new.push(move)
            result = _find_1ply_transition(board,new.board_fen())
            assert result and result[1] == move and result[0].fen() == new.fen()
            checked += 1
            board = new
    print("Correct legal transitions",checked)


def recovery():
    # A legal-looking intermediate board during e2e4 must not induce another click.
    from tests.test_autoplay import Mouse, position, analysis
    _app = QApplication.instance() or QApplication([])
    model = PieceClassifier(MODEL_PATH)
    cfg = AppConfig()
    cfg.engine.stockfish_path = str(STOCKFISH_PATH)
    engine = StockfishEngine(cfg.engine)
    old = chess.Board()
    def moved(uci):
        b = old.copy()
        b.push_uci(uci)
        return b
    mouse = Mouse()
    start = position(old)
    rect = BoardRect(0,0,512,512)
    session = Autoplay(mouse,rect,start)
    session.execute(start,session.plan(start, analysis(start,"e2e4"),rect))
    session.deadline = 0
    successes = 0
    cap = _MockCapturer(render_board_bgr(chess.STARTING_FEN))
    ctl = PipelineController(cfg,cap,BoardDetector(),model,engine)
    try:
        for move in ("e2e3","e2e4"):
            img=render_board_bgr(moved(move).fen())
            cap.set_frame(img)
            det=BoardDetector().detect_in_manual_region(img,0,0)
            ctl._tracker.reset()
            state=ctl._tracker.update(model.classify_board(img),force_commit=True)
            if not state:
                raise AssertionError("Invalid replay fixture")
            try:
                ctl._advance_autoplay(session,det,state,None,True)
            except RuntimeError as err:
                print("Interrupted by transient frame",err)
                break
            if session.pending is None and session.expected.board_fen()==moved("e2e4").board_fen():
                successes+=1
        print("Recovered after transient position",successes,"input sequences",len(mouse.moves))
    finally:
        engine.close()
    return successes,len(mouse.moves)


if __name__ == "__main__":
    print(__version__)
    trajectory()
    legal_replay()
    assert recovery() == (1, 1), "Recovery must confirm one move without a duplicate input"
