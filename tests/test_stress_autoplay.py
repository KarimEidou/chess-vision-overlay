"""Practice-board input checks with an entirely synthetic Windows desktop."""
from types import SimpleNamespace

import chess
import pytest

from chess_overlay import autoplay
from chess_overlay.models import BoardRect, EngineLine
from .test_autoplay import Mouse, RECT, analysis, position


class Desktop(autoplay.WindowsMouse):
    def __init__(self):
        self.user = self
        self.cursor = (600, 500)
        self.events = []
        self.held = False
        self.fail_releases = 0
        self.interrupt_key = None

    def focused(self, points):
        return True

    def GetSystemMetrics(self, index):
        return (0, 0, 1024, 768)[index - 76]

    def GetAsyncKeyState(self, key):
        return 0x8000 if self.held and key in (1, self.interrupt_key) else 0

    def _cursor(self):
        return self.cursor

    def _at(self, point):
        return self.cursor == point

    def SendInput(self, count, pointer, size):
        event = pointer._obj.mouse
        if event.flags == 0xC001:
            self.cursor = event.x * 1024 // 65536, event.y * 768 // 65536
        else:
            self.events.append(event.flags)
            if event.flags == 4 and self.fail_releases:
                self.fail_releases -= 1
                return 0
            self.held = event.flags == 2
        return 1


POINTS = [(400, 300), (400, 100)]


@pytest.mark.parametrize("span", [1, 1920, 32768, 32769, 65535, 65536])
def test_absolute_mouse_coordinate_round_trips_to_its_pixel(span):
    for offset in range(span):
        value = autoplay._absolute_pixel(offset, span)
        assert 0 <= value <= 65535
        assert value * span // 65536 == offset


@pytest.fixture
def desktop(monkeypatch):
    monkeypatch.setattr(autoplay, "time", SimpleNamespace(sleep=lambda _: None))
    return Desktop()


@pytest.mark.parametrize("action", ["play", "drag"])
@pytest.mark.parametrize("failures", [1, 2])
def test_release_failure_retries_only_mouse_up_and_aborts(desktop, action, failures):
    desktop.fail_releases = failures
    with pytest.raises(RuntimeError, match="blocked"):
        getattr(desktop, action)(POINTS, lambda: True)
    assert desktop.events == [2, 4, 4]
    assert desktop.held == (failures == 2)


@pytest.mark.parametrize("action", ["play", "drag"])
def test_offscreen_destination_aborts_before_first_input(desktop, action):
    with pytest.raises(RuntimeError, match="outside desktop"):
        getattr(desktop, action)([POINTS[0], (1024, 100)], lambda: True)
    assert desktop.cursor == (600, 500) and not desktop.events


@pytest.mark.parametrize("key", [2, 4, 16, 17, 18, 91, 92])
def test_drag_stops_for_other_buttons_and_modifiers(desktop, key):
    desktop.interrupt_key = key
    with pytest.raises(RuntimeError):
        desktop.drag(POINTS, lambda: True)
    assert desktop.events == [2, 4] and desktop.cursor == POINTS[0]


def test_cancellation_during_final_cursor_check_prevents_button_down(desktop):
    active = True

    def busy():
        nonlocal active
        if desktop.cursor == POINTS[0]:
            active = False
        return False

    desktop.busy = busy
    assert not desktop.play(POINTS, lambda: active)
    assert not desktop.events


def test_cancellation_after_both_presses_preserves_sent_move(desktop):
    active = True

    def sleep(_):
        nonlocal active
        if desktop.events == [2, 4, 2]:
            active = False

    autoplay.time.sleep = sleep
    # A new analysis can revoke current() during the final hold. Both clicks
    # were already sent, so the session must still verify the move.
    assert desktop.play(POINTS, lambda: active)
    assert not active
    assert desktop.events == [2, 4, 2, 4]


@pytest.mark.parametrize("white,uci", [(True, "h2h4"), (False, "a7a5")])
def test_drag_targets_latest_verified_square_centers(white, uci):
    board = chess.Board()
    if not white:
        board.push_uci("e2e4")
    state = position(board, white)
    session = autoplay.Autoplay(Mouse(), BoardRect(100, 100, 163, 163), state)
    plan = session.plan(state, analysis(state, uci), BoardRect(97, 100, 160, 163))
    assert session.execute(state, plan)
    session.deadline = 0
    retry = session.plan(state, None, BoardRect(103, 100, 166, 163))
    assert session.execute(state, retry)
    assert session.mouse.moves == [[(247, 232), (247, 192)], [(259, 232), (259, 192)]]


CASTLES = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"


@pytest.mark.parametrize("fen,uci", [
    (CASTLES, "e1g1"),
    ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2", "e5d6"),
])
def test_retry_requires_move_still_legal_on_observed_board(fen, uci):
    board = chess.Board(fen)
    state = position(board)
    session = autoplay.Autoplay(Mouse(), RECT, state)
    assert session.execute(state, session.plan(state, analysis(state, uci), RECT))
    session.deadline = 0
    board.castling_rights = 0
    board.ep_square = None
    with pytest.raises(RuntimeError):
        session.plan(position(board), None, RECT)
    assert len(session.mouse.moves) == 1


@pytest.mark.parametrize("bad_move", ["e1g1q", None])
def test_malformed_primary_and_alternative_moves_are_never_played(bad_move):
    board = chess.Board(CASTLES)
    state = position(board)
    session = autoplay.Autoplay(Mouse(), RECT, state)
    with pytest.raises(ValueError):
        session.plan(state, analysis(state, bad_move), RECT)
    session.play_for_win = True
    board.push_uci("e1e2")
    session.visits[autoplay.position_key(board)] = 2
    result = analysis(state, "e1e2")
    result.lines = [EngineLine(i, (uci,), (), 100, None, 16)
                    for i, uci in enumerate(("e1e2", bad_move, "h1h2"), 1)]
    result.best_line = result.lines[0]
    assert session.plan(state, result, RECT)[0].uci() == "h1h2"


def test_execute_rejects_modified_and_reused_plans_before_input():
    state = position(chess.Board())
    session = autoplay.Autoplay(Mouse(), RECT, state)
    result = analysis(state, "e2e4")
    plan = session.plan(state, result, RECT)
    plan[1][0] = (0, 0)
    with pytest.raises(RuntimeError):
        session.execute(state, plan)
    plan = session.plan(state, result, RECT)
    assert session.execute(state, plan)
    with pytest.raises(RuntimeError):
        session.execute(state, plan)
    assert session.mouse.moves == [plan[1]]


def test_fivefold_repetition_ends_session_even_with_fast_replies():
    board = chess.Board()
    session = autoplay.Autoplay(Mouse(), RECT, position(board))
    for uci in ("g1f3", "g8f6", "f3g1", "f6g8") * 4:
        if board.turn == chess.WHITE:
            state = position(board)
            plan = session.plan(state, analysis(state, uci), RECT)
            assert session.execute(state, plan)
        board.push_uci(uci)
        if board.turn == chess.WHITE:
            session.observe(position(board), RECT)
    assert session.expected.is_fivefold_repetition()
    assert session.result_message(session.expected) == "Game over - Draw by fivefold repetition"
    with pytest.raises(RuntimeError, match="game over"):
        session.plan(position(board), None, RECT)
