"""Simulate the desktop and intercept all mouse input."""
import time
from types import SimpleNamespace

import chess
import numpy as np
import pytest

from chess_overlay.autoplay import Autoplay, WindowsMouse
from chess_overlay.models import BoardRect, uci_to_grid_coords
from chess_overlay.pipeline import controller as pipeline
from chess_overlay.vision.piece_classifier import PieceClassifier
from .conftest import MODEL_PATH, STOCKFISH_PATH, embed_board_in_desktop, render_board_bgr
from .test_pipeline_and_ui import (_MockCapturer, AppConfig, BoardDetector, EngineConfig,
                                   PipelineController, StockfishEngine, VisionConfig)


class Mouse:
    focus = True

    def cancelled(self):
        return False

    def __init__(self):
        self.moves = []

    def drag(self, points, current):
        return self.play(points, current)

    def focused(self, points):
        return self.focus

    def busy(self):
        return False

    def play(self, points, current):
        assert current()
        self.moves.append(points)
        return True


def position(board, white=True):
    return SimpleNamespace(fen=board.fen(), is_valid=True, white_at_bottom=white)


def analysis(state, move):
    return SimpleNamespace(fen=state.fen, is_final=True, white_at_bottom=state.white_at_bottom,
                           best_line=SimpleNamespace(best_uci=move), error="")


RECT = BoardRect(-800, 100, 800, 800)


@pytest.mark.parametrize("white", [True, False])
def test_turn_and_coordinates(white):
    board = chess.Board()
    mouse = Mouse()
    session = Autoplay(mouse, RECT, position(board, white))
    for uci in ("e2e4", "e7e5", "g1f3", "b8c6"):
        state = position(board, white)
        result = analysis(state, uci)
        plan = session.plan(state, result, RECT)
        if board.turn == white:
            session.execute(state, plan)
            assert session.plan(state, result, RECT) is None
        else:
            assert plan is None
        board.push_uci(uci)
    assert len(mouse.moves) == 2
    x = -350 if white else -450
    assert mouse.moves[0] == [(x, 750), (x, 550)]


def test_stale_illegal_unfocused_and_unconfirmed():
    mouse = Mouse()
    state = position(chess.Board())
    session = Autoplay(mouse, RECT, state)
    result = analysis(state, "e2e4")
    result.is_final = False
    assert session.plan(state, result, RECT) is None
    result.is_final = True
    result.fen = "old"
    assert session.plan(state, result, RECT) is None
    with pytest.raises(ValueError):
        session.plan(state, analysis(state, "e2e5"), RECT)
    mouse.focus = False
    with pytest.raises(RuntimeError):
        session.plan(state, analysis(state, "e2e4"), RECT)
    mouse.focus = True
    session.execute(state, session.plan(state, analysis(state, "e2e4"), RECT))
    session.deadline = 0
    assert session.expected.fen() == state.fen
    assert session.pending is not None
    session.execute(state, session.plan(state, result, RECT))
    session.deadline = 0
    with pytest.raises(RuntimeError):
        session.plan(state, result, RECT)
    assert len(mouse.moves) == 2


@pytest.mark.parametrize("interrupt", ["none", "cancel", "cursor", "focus", "blocked"])
def test_windows_click_sequence(monkeypatch, interrupt):
    mouse = WindowsMouse.__new__(WindowsMouse)
    events = []
    active = True
    cursor = (-200, 400)
    motion = []

    def read(ptr):
        ptr._obj.x, ptr._obj.y = cursor
        return True

    def send(n, ptr, size):
        nonlocal cursor
        data = ptr._obj.mouse
        if data.flags == 0xC001:
            cursor = (data.x * 2400 // 65536 - 800, data.y * 900 // 65536)
            motion.append(cursor)
            return 1
        if data.flags == 2:
            events.append(cursor)
        events.append(data.flags)
        return 0 if interrupt == "blocked" else 1

    def wait(seconds):
        nonlocal active, cursor
        if not events:
            return
        if events[-1] == 2:
            if interrupt == "cancel":
                active = False
            elif interrupt == "cursor":
                cursor = (0, 0)

    monkeypatch.setattr("chess_overlay.autoplay.time.sleep", wait)
    mouse.user = SimpleNamespace(GetSystemMetrics=lambda i: (-800, 0, 2400, 900)[i-76], GetCursorPos=read, SendInput=send)
    mouse.focused = lambda points: interrupt != "focus" or 4 not in events
    mouse.busy = lambda: False
    points = [(-350, 750), (-350, 550)]
    if interrupt in ("focus", "cursor", "blocked"):
        with pytest.raises(RuntimeError):
            mouse.play(points, lambda: active)
    else:
        assert mouse.play(points, lambda: active) == (interrupt == "none")
    expected = [points[0], 2]
    if interrupt != "blocked":
        expected.append(4)
    if interrupt == "none":
        expected.extend([points[1], 2, 4])
    assert events == expected
    assert len(motion) >= 4 and points[0] in motion


def test_real_engine_to_mock_mouse(qapp, monkeypatch):
    mouse = Mouse()
    monkeypatch.setattr(pipeline, "WindowsMouse", lambda: mouse)
    cfg = AppConfig(engine=EngineConfig(stockfish_path=str(STOCKFISH_PATH), depth=8, threads=2),
                    vision=VisionConfig(scan_interval_ms=30, stability_frames=1))
    frame = embed_board_in_desktop(render_board_bgr(chess.STARTING_FEN), screen_w=1280,
                                   screen_h=800, board_x=260, board_y=120)
    engine = StockfishEngine(cfg.engine)
    ctl = PipelineController(cfg, _MockCapturer(frame), BoardDetector(min_board_px=160),
                             PieceClassifier(MODEL_PATH), engine)
    def wait_for(fn):
        end = time.monotonic() + 10
        while not fn() and time.monotonic() < end:
            qapp.processEvents()
            time.sleep(0.02)
        assert fn()

    try:
        ctl.start()
        wait_for(lambda: ctl._last_analysis and ctl._last_analysis.is_final)
        assert not mouse.moves
        ctl.toggle_autoplay()
        wait_for(lambda: mouse.moves)
        move = ctl._last_analysis.best_line.best_uci
        for (x,y), (r,c) in zip(mouse.moves[0], uci_to_grid_coords(move, True), strict=True):
            assert abs(x - (292 + 64*c)) <= 3 and abs(y - (152 + 64*r)) <= 3
        ctl.set_paused(True)
        assert ctl._autoplay is None and len(mouse.moves) == 1
    finally:
        ctl.stop()
        engine.close()


def test_fraction_matches_reference():
    rng = np.random.default_rng(42)
    a, b = rng.integers(0, 256, (2,128,128,3), dtype=np.uint8)
    for threshold in (0, 16, 125, 255):
        mask = np.abs(a.astype(int)-b).max(axis=2) > threshold
        expected = mask.reshape(8,16,8,16).mean(axis=(1,3))
        np.testing.assert_array_equal(pipeline.compute_square_change_fractions(a,b,threshold),expected)



def test_cache_eviction_and_changed_pixels():
    model = PieceClassifier(MODEL_PATH)
    rng = np.random.default_rng(12)
    batch = rng.integers(0, 256, (64, model.input_size, model.input_size, 3), dtype=np.uint8)
    original = model._predict(batch)
    np.testing.assert_array_equal(model._predict(batch), original)
    for i in range(5):
        model._predict(batch ^ (i + 1))
    assert len(model._logits) == 256
    np.testing.assert_allclose(model._predict(batch), original, atol=1e-6)


def test_autoplay_ui(qapp, tmp_path, monkeypatch):
    from chess_overlay.ui.main_window import MainWindow
    cfg = AppConfig()
    mouse = Mouse()
    monkeypatch.setattr(pipeline, "WindowsMouse", lambda: mouse)
    cap = _MockCapturer(np.zeros((900,1600,3), dtype=np.uint8))
    engine = StockfishEngine(cfg.engine)
    ctl = PipelineController(cfg, cap, BoardDetector(), PieceClassifier(MODEL_PATH), engine)
    win = MainWindow(cfg, cap, ctl, engine, config_path=tmp_path/"test.json",
                     enable_system_integrations=False)
    try:
        registered = []
        manager = SimpleNamespace(register_all=lambda autoplay: registered.append(autoplay) or ["Alt+A"])
        win._register_shortcuts(manager)
        assert registered == [True] and "Alt+A start" in win._foot_perf_lbl.text()
        win._toggle_autoplay()
        assert ctl._autoplay is not None and win.overlay._eval_only
        from chess_overlay.models import AnalysisResult, BoardDetection, EngineLine
        ov = win.overlay
        ov.set_board_detection(BoardDetection(BoardRect(100, 100, 400, 400), 1, (255,)*3, (0,)*3))
        line = EngineLine(1, ("e2e4",), ("e4",), 45, None, 16)
        ov.set_analysis(AnalysisResult(chess.STARTING_FEN, "w", True, (line,)))
        win._on_clear_overlay_requested()
        assert ov.board_interior_signature() == ("blank",)
        def rendered_alpha():
            img = ov.grab().toImage()
            # Disabling the bar shrinks the left margin to 10 pixels.
            x = max(0, ov._board_local.left() - 14)
            y = ov._board_local.center().y()
            dpr = img.devicePixelRatio()
            return img.pixelColor(int(x * dpr), int(y * dpr)).alpha()
        assert rendered_alpha() > 0
        win._cb_eval_bar.setChecked(False)
        assert rendered_alpha() == 0
        win._cb_eval_bar.setChecked(True)
        assert rendered_alpha() > 0
        assert not ctl._autoplay.play_for_win
        win._cb_win.setChecked(True)
        assert ctl._autoplay.play_for_win and cfg.ui.play_for_win
        assert win._version_badge.text() == "AUTO"
        badge = win._version_badge
        for rule in ("background-color: transparent", "color: #000000",
                     "border: 1px solid #000000", "border-radius: 10px"):
            assert rule in badge.styleSheet()
        win.show()
        for compact in (True, False):
            win._apply_compact_mode(compact, save=False)
            qapp.processEvents()
            assert badge.isVisible() and badge.height() == 20
            assert badge.width() >= badge.fontMetrics().horizontalAdvance("AUTO") + 16
            assert not badge.grab().isNull()
        ctl.autoplay_status.emit("W", "Analyzing")
        assert win._version_badge.text() == "AUTO"
        ctl.autoplay_status.emit("B", "Verifying move")
        assert win._version_badge.text() == "AUTO"
        assert "Alt+A stop" in win._foot_perf_lbl.text()
        win._toggle_autoplay()
        assert ctl._autoplay is None and not win.overlay._paused_blank and not ov._eval_only
    finally:
        win.close()
        engine.close()


def test_promotion_and_position_jump_stop():
    board = chess.Board("7k/P7/8/8/8/8/8/4K3 w - - 0 1")
    state = position(board)
    session = Autoplay(Mouse(), RECT, state)
    assert session.plan(state, analysis(state, "a7a8q"), RECT)[0].promotion == chess.QUEEN
    with pytest.raises(RuntimeError):
        session.plan(position(chess.Board()), None, RECT)
    assert not session.mouse.moves


@pytest.mark.parametrize("mode", ["miss", "delay", "fast", "popup", "manual"])
def test_autoplay_recovery(qapp, monkeypatch, mode):
    board = chess.Board()
    def desktop():
        return embed_board_in_desktop(render_board_bgr(board.fen()), screen_w=1280,
                                      screen_h=800, board_x=260, board_y=120)
    cap = _MockCapturer(desktop())
    actions = []
    class Game(Mouse):
        def play(self, points, current):
            assert current()
            actions.append("click")
            return True

        def drag(self, points, current):
            assert current()
            actions.append("drag")
            return True

    monkeypatch.setattr(pipeline, "WindowsMouse", Game)
    cfg = AppConfig(engine=EngineConfig(stockfish_path=str(STOCKFISH_PATH), depth=8, threads=2),
                    vision=VisionConfig(scan_interval_ms=25, stability_frames=1))
    engine = StockfishEngine(cfg.engine)
    ctl = PipelineController(cfg, cap, BoardDetector(min_board_px=160), PieceClassifier(MODEL_PATH), engine)
    messages = []
    ctl.autoplay_changed.connect(lambda active, msg: messages.append(msg))
    ctl.autoplay_status.connect(lambda side, msg: messages.append(msg))

    def wait_for(condition):
        deadline = time.monotonic() + 6
        while time.monotonic() < deadline:
            qapp.processEvents()
            if condition():
                return
            time.sleep(0.02)
        pytest.fail(str((actions, messages, ctl._mode, ctl._tracker.current_state)))

    try:
        ctl.toggle_autoplay()
        ctl.start()
        wait_for(lambda: ctl._autoplay and ctl._autoplay.pending)
        session = ctl._autoplay
        move = session.pending[0]
        assert session.expected.board_fen() == board.board_fen()
        if mode == "miss":
            wait_for(lambda: session.attempts == 2)
            assert actions == ["click", "drag"]
        elif mode == "delay":
            time.sleep(0.67)
            assert actions == ["click"]
        if mode in ("popup", "manual"):
            session.mouse.focus = False
            wait_for(lambda: session.interrupted)
            cap.set_frame(np.zeros_like(desktop()))
            time.sleep(1.4)
            assert actions == ["click"]
            if mode == "manual":
                session.mouse.busy = lambda: True
                cap.set_frame(desktop())
                session.mouse.focus = True
                wait_for(lambda: session.status == "Release mouse or keys")
            move = next(m for m in board.legal_moves if m != move)
        board.push(move)
        if mode in ("fast", "popup"):
            board.push_uci("e7e5")
        cap.set_frame(desktop())
        session.mouse.focus = True
        if mode == "manual":
            session.mouse.busy = lambda: False
        wait_for(lambda: session.expected.board_fen() == board.board_fen())
        if mode == "manual":
            assert not session.pending and actions == ["click"]
            board.push_uci("e7e5")
            cap.set_frame(desktop())
        if mode in ("fast", "popup", "manual"):
            wait_for(lambda: len(actions) == 2)
            assert actions == ["click", "click"]
        else:
            time.sleep(0.3)
            assert session.pending is None
            assert session.expected.turn == chess.BLACK
            assert actions.count("click") == 1
            assert ctl._autoplay is session
    finally:
        ctl.stop()
        engine.close()


@pytest.mark.parametrize("cancel", [False, True])
def test_drag_release(monkeypatch, cancel):
    m = WindowsMouse.__new__(WindowsMouse)
    positions, buttons = [], []
    m._cursor = lambda: positions[-1] if positions else (30, 40)
    def send(n, ptr, size):
        data = ptr._obj.mouse
        positions.append((data.x * 1600 // 65536, data.y * 900 // 65536))
        return 1
    m.user = SimpleNamespace(GetSystemMetrics=lambda i: (0, 0, 1600, 900)[i-76], SendInput=send)
    m._at = lambda pt: m._cursor() == pt
    m._button = buttons.append
    m.focused = lambda pts: True
    m.busy = lambda: False
    monkeypatch.setattr("chess_overlay.autoplay.time.sleep", lambda s: None)
    points = [(120, 400), (120, 200)]
    assert m.drag(points, lambda: not cancel or not buttons or len(positions) < 22) == (not cancel)
    assert buttons == [2, 4]
    assert (positions[-1] == points[1]) == (not cancel)


def test_ambiguous_turn_never_clicks(qapp, monkeypatch):
    mouse = Mouse()
    monkeypatch.setattr(pipeline, "WindowsMouse", lambda: mouse)
    board = chess.Board()
    for move in ["e2e4", "e7e5", "g1f3"]:
        board.push_uci(move)
    frame = embed_board_in_desktop(render_board_bgr(board.fen()), screen_w=1280,
                                   screen_h=800, board_x=260, board_y=120)
    cfg = AppConfig(vision=VisionConfig(stability_frames=1))
    engine = StockfishEngine(cfg.engine)
    ctl = PipelineController(cfg, _MockCapturer(frame), BoardDetector(), PieceClassifier(MODEL_PATH), engine)
    try:
        ctl.toggle_autoplay()
        ctl.start()
        end = time.monotonic() + 5
        while time.monotonic() < end and ctl._autoplay and ctl._autoplay.status != "Waiting for turn evidence":
            time.sleep(0.03)
        assert ctl._autoplay and ctl._autoplay.status == "Waiting for turn evidence"
        assert not mouse.moves
    finally:
        ctl.stop()
        engine.close()


def test_turn_resync_requires_exact_position(qapp):
    tracker = pipeline.StateTracker(stability_frames=1)
    board = chess.Board()
    board.push_uci("e2e4")
    tracker.update(PieceClassifier(MODEL_PATH).classify_board(render_board_bgr(board.fen())))
    with pytest.raises(ValueError):
        tracker.confirm_legal_sequence(chess.Board())
    fixed = tracker.confirm_legal_sequence(board)
    assert fixed.turn == "b" and fixed.fen == board.fen() and tracker.is_turn_confirmed



@pytest.mark.parametrize("white", [False, True])
@pytest.mark.parametrize("piece", "qrbn")
@pytest.mark.parametrize("fast", [False, True])
def test_promotion_resume(white, piece, fast):
    board = chess.Board("k7/8/8/8/8/7K/P5p1/5R2 b - - 0 1")
    if white:
        board = board.mirror()
    state = position(board, white)
    mouse = Mouse()
    session = Autoplay(mouse, RECT, state)
    base = "g7f8" if white else "g2f1"
    result = analysis(state, base + "q")
    plan = session.plan(state, result, RECT)
    assert session.execute(state, plan)
    assert session.plan(state, result, RECT) is None
    assert len(mouse.moves) == 1
    board.push_uci(base + piece)
    if fast:
        board.push(next(iter(board.legal_moves)))
    session.observe(position(board, white), RECT)
    assert session.pending is None and session.expected.fen() == board.fen()
    if not fast:
        board.push(next(iter(board.legal_moves)))
    state = position(board, white)
    if not board.is_game_over():
        reply = next(iter(board.legal_moves))
        assert session.plan(state, analysis(state, reply.uci()), RECT)[0] == reply


def test_black_promotion_restart_and_continue(qapp, monkeypatch):
    board = chess.Board("k7/8/8/8/8/7K/P5p1/5R2 b - - 0 1")
    mouse = Mouse()
    monkeypatch.setattr(pipeline, "WindowsMouse", lambda: mouse)
    cfg = AppConfig(engine=EngineConfig(stockfish_path=str(STOCKFISH_PATH), movetime_ms=140))
    engine = StockfishEngine(cfg.engine)
    classifier = PieceClassifier(MODEL_PATH)
    cap = _MockCapturer(np.zeros((800,1280,3), np.uint8))
    ctl = PipelineController(cfg, cap, BoardDetector(), classifier, engine)
    ctl._tracker = SimpleNamespace(is_turn_confirmed=True)
    ctl._locked_det = SimpleNamespace(rect=BoardRect(260, 120, 512, 512))
    def frame():
        image = render_board_bgr(board.fen(), white_at_bottom=False)
        cap.set_frame(embed_board_in_desktop(image, screen_w=1280, screen_h=800, board_x=260, board_y=120))
        state = position(board, False)
        state.grid = classifier.classify_board(image).grid
        ctl._tracker.current_state = state
        ctl._mode = "WATCHING_LOCKED"
        ctl._last_analysis = engine.analyze_sync(board.fen(), False)
        ctl._check_autoplay()
    try:
        ctl.toggle_autoplay()
        ctl.toggle_autoplay()
        ctl.toggle_autoplay()
        session = ctl._autoplay
        frame()
        assert len(mouse.moves) == 1 and session.waiting_promotion, session.status
        # At a fixed time limit different Stockfish searches can choose a rook
        # or queen. Autoplay must follow the actual final line, including its suffix.
        assert ctl._last_analysis.is_final
        assert session.pending[0].uci() == ctl._last_analysis.best_line.best_uci
        assert session.pending[0].uci() in {"g2f1q", "g2f1r"}
        session.deadline = time.monotonic() + 12
        frame()
        assert ctl._autoplay is session and len(mouse.moves) == 1
        board.push(session.pending[0])
        board.push(next(iter(board.legal_moves)))
        frame()
        assert ctl._autoplay is session and session.expected.board_fen() == board.board_fen()
        assert len(mouse.moves) == 2 and session.pending[0] in board.legal_moves
    finally:
        engine.close()


def test_stale_bishop_on_h3_requires_stable_knight_reads():
    from dataclasses import replace
    board = chess.Board("5rk1/5p2/3b1qp1/3P4/4Q1Pr/7n/P4P2/R3R2K b - - 0 32")
    image = render_board_bgr(board.fen(), white_at_bottom=False)
    fresh = PieceClassifier(MODEL_PATH).classify_board(image)
    rows = list(fresh.grid)
    rows[2] = ("b",) + rows[2][1:]
    tracker = pipeline.StateTracker(stability_frames=1)
    highlights = ((0, 0), (0, 1))
    stale = tracker.update(replace(fresh, grid=tuple(rows)), highlights)
    tracker.confirm_legal_sequence(chess.Board(stale.fen))
    assert tracker.update(fresh, highlights).grid[2][0] == "b"
    tracker._pending_started_at -= 0.25
    assert tracker.update(fresh, highlights).grid[2][0] == "b"
    fixed = tracker.update(fresh, highlights)
    assert fixed.grid == fresh.grid and fixed.turn == "b"
    assert chess.Board(fixed.fen).board_fen() == board.board_fen()
    assert chess.Move.from_uci("h3g4") not in chess.Board(fixed.fen).legal_moves

def _result_card(final, white, draw=False):
    """Render the panel over the legal final position without player data."""
    import cv2

    image = render_board_bgr(final.fen(), board_px=408, white_at_bottom=white)
    blue = (206, 117, 65)
    cv2.rectangle(image, (119, 115), (289, 294), (47, 44, 42), -1)
    cv2.rectangle(image, (119, 115), (289, 161), (62, 62, 62) if draw else blue, -1)
    cv2.putText(image, "Draw" if draw else "Win", (185, 138), cv2.FONT_HERSHEY_SIMPLEX,
                0.47, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.rectangle(image, (128, 227), (280, 255), blue, -1)
    return image


@pytest.mark.parametrize("size", [408, 816])
def test_vortex_result_card(qapp, size):
    import cv2
    board = chess.Board("8/1N6/1R6/8/2Q4K/k7/4p1P1/8 w - - 0 51")
    state = position(board)
    rect = BoardRect(0, 0, size, size)
    session = Autoplay(Mouse(), rect, state)
    session.execute(state, session.plan(state, analysis(state, "c4a6"), rect))
    cap = _MockCapturer(cv2.resize(render_board_bgr(board.fen()), (size, size)))
    cfg = AppConfig()
    engine = StockfishEngine(cfg.engine)
    ctl = PipelineController(cfg, cap, BoardDetector(), PieceClassifier(MODEL_PATH), engine)
    ctl._autoplay = session
    events = []
    ctl.autoplay_changed.connect(lambda on, msg: events.append((on, msg)))
    try:
        assert not ctl._finish_visible_game(session)
        assert ctl._autoplay is session
        frame = _result_card(session.finish_candidate, white=True)
        cap.set_frame(cv2.resize(frame, (size, size)))
        assert ctl._finish_visible_game(session)
        assert ctl._autoplay is None
        assert events == [(False, "Game over - You won by checkmate")]
        assert len(session.mouse.moves) == 1
    finally:
        engine.close()


def test_terminal_results():
    b = chess.Board()
    s = Autoplay(Mouse(), RECT, position(b))
    for move in ("f2f3", "e7e5", "g2g4", "d8h4"):
        b.push_uci(move)
    assert s.result_message(b) == "Game over - You lost by checkmate"
    assert s.result_message(chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")) == "Game over - Draw by stalemate"
    assert s.result_message(chess.Board()) is None

@pytest.mark.parametrize("size", [408, 816])
def test_vortex_repetition_panel(qapp, size):
    import cv2
    board = chess.Board("5k2/2p3p1/2p1R1P1/5P1K/Pp6/8/P6r/8 w - - 0 41")
    rect = BoardRect(0, 0, size, size)
    session = Autoplay(Mouse(), rect, position(board, False))
    cfg = AppConfig()
    engine = StockfishEngine(cfg.engine)
    frame = _result_card(board, white=False, draw=True)
    frame = cv2.resize(frame, (size, size))
    cap = _MockCapturer(frame)
    ctl = PipelineController(cfg, cap, BoardDetector(), PieceClassifier(MODEL_PATH), engine)
    ctl._autoplay = session
    events = []
    ctl.autoplay_changed.connect(lambda on, msg: events.append((on, msg)))
    try:
        for cycle in range(2):
            for uci in ("h5g5", "h2g2", "g5h5", "g2h2"):
                state = position(board, False)
                if not board.turn:
                    session.execute(state, session.plan(state, analysis(state, uci), rect))
                board.push_uci(uci)
                if uci == "g2h2":
                    if cycle:
                        break
                    assert not ctl._finish_visible_game(session)
                session.observe(position(board, False), rect)
        cap.set_frame(cv2.resize(render_board_bgr(board.fen()), (size, size)))
        assert not ctl._finish_visible_game(session)
        cap.set_frame(frame)
        assert ctl._finish_visible_game(session)
        assert events == [(False, "Game over - Draw by repetition")]
        assert ctl._autoplay is None
    finally:
        engine.close()
