"""Session-only click-to-move support for Windows practice boards."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import ctypes as ct
from ctypes import wintypes as wt
from math import ceil
import os
import time

import chess

from .models import uci_to_grid_coords
from .vision.state_tracker import match_single_move


class NeedAlternatives(Exception):
    """Request a single wider search before committing a repeating move."""


def position_key(board):
    # Legal en passant and castling rights count, move clocks do not.
    return board.fen().rsplit(" ", 2)[0]


class PositionMismatch(RuntimeError):
    """A frame that may still be animating or belong to another game."""


def _engine_move(board, uci):
    if not isinstance(uci, str):
        raise ValueError("Invalid engine move")
    move = board.parse_uci(uci)
    # python-chess normalizes castling, even discarding a promotion suffix.
    if len(uci) == 5 and not move.promotion:
        raise ValueError("Invalid promotion")
    return move


class _Mouse(ct.Structure):
    _fields_ = [("x", wt.LONG), ("y", wt.LONG), ("data", wt.DWORD),
                ("flags", wt.DWORD), ("time", wt.DWORD), ("extra", ct.c_size_t)]


class _Input(ct.Structure):
    _fields_ = [("type", wt.DWORD), ("mouse", _Mouse)]


def _absolute_pixel(offset, span):
    # Round the pixel center to the nearest 16-bit coordinate, breaking ties
    # down. Truncation misses pixels on virtual desktops wider than 32768.
    return ceil((offset + 0.5) * 65536 / span - 0.5)


class WindowsMouse:
    _holding_left = False

    def __init__(self):
        u = self.user = ct.WinDLL("user32", use_last_error=True)
        u.GetForegroundWindow.restype = wt.HWND
        u.GetDesktopWindow.restype = wt.HWND
        u.ChildWindowFromPointEx.argtypes = [wt.HWND, wt.POINT, wt.UINT]
        u.ChildWindowFromPointEx.restype = wt.HWND
        u.GetWindowThreadProcessId.argtypes = [wt.HWND, ct.POINTER(wt.DWORD)]
        u.SendInput.argtypes = [wt.UINT, ct.POINTER(_Input), ct.c_int]
        self.window = u.GetForegroundWindow()
        pid = wt.DWORD()
        if not self.window or not u.GetWindowThreadProcessId(self.window, ct.byref(pid)):
            raise RuntimeError("Focus the board first")
        if pid.value == os.getpid():
            raise RuntimeError("Focus the board first")

    def cancelled(self):
        return bool(self.user.GetAsyncKeyState(27) & 0x8000)

    def focused(self, points):
        u = self.user
        # Skip invisible and transparent windows including the overlay.
        return (u.GetForegroundWindow() == self.window
                and not self.cancelled()
                and all(u.ChildWindowFromPointEx(u.GetDesktopWindow(), wt.POINT(*p), 5)
                        == self.window for p in points))

    def busy(self):
        return any(self.user.GetAsyncKeyState(k) & 0x8000
                   for k in (1, 2, 4, 16, 17, 18, 91, 92)
                   if k != 1 or not self._holding_left)

    def _button(self, flags):
        event = _Input(0, _Mouse(0, 0, 0, flags, 0, 0))
        if self.user.SendInput(1, ct.byref(event), ct.sizeof(_Input)) != 1:
            raise RuntimeError("Windows blocked mouse input")

    @contextmanager
    def _press_left(self):
        self._button(2)
        try:
            self._holding_left = True
            yield
        finally:
            self._holding_left = False
            try:
                self._button(4)
            except Exception:
                # One recovery attempt for a rejected release. Abort the move
                # even if the second release succeeds.
                self._button(4)
                raise

    def _at(self, point):
        pos = wt.POINT()
        return (self.user.GetCursorPos(ct.byref(pos))
                and abs(pos.x - point[0]) <= 2 and abs(pos.y - point[1]) <= 2)

    def _cursor(self):
        pos = wt.POINT()
        if not self.user.GetCursorPos(ct.byref(pos)):
            raise RuntimeError("Cursor unavailable")
        return pos.x, pos.y

    def _glide(self, target, points, current, dragging=False):
        # SetCursorPos can move the desktop cursor without delivering movement
        # to a frame-polled board. Send actual motion on the virtual desktop.
        x, y = self._cursor()
        left, top, width, height = (self.user.GetSystemMetrics(i) for i in range(76, 80))
        if not all(left <= px < left+width and top <= py < top+height
                   for px, py in ((x, y), target, *points)):
            raise RuntimeError("Target outside desktop")
        dx, dy = target[0] - x, target[1] - y
        # Double the sampling rate for moves, preserving the tested settling
        # and button dwell times. Drag keeps its independent release cadence.
        steps = 10 if dragging else 2 * min(10, max(5, max(abs(dx), abs(dy)) // 24))
        previous = (x, y)
        for i in range(1, steps+1):
            if not current():
                return False
            if not self.focused(points) or not self._at(previous) or self.busy():
                raise RuntimeError("Cursor or focus changed")
            t = i / steps
            t = t*t*(3-2*t)
            previous = round(x+dx*t), round(y+dy*t)
            ax = _absolute_pixel(previous[0] - left, width)
            ay = _absolute_pixel(previous[1] - top, height)
            event = _Input(0, _Mouse(ax, ay, 0, 0xC001, 0, 0))
            if not current():
                return False
            if self.user.SendInput(1, ct.byref(event), ct.sizeof(_Input)) != 1:
                raise RuntimeError("Mouse movement blocked")
            time.sleep(0.012 if dragging else 0.0045)
        time.sleep(0.045)
        if not current():
            return False
        if not self.focused(points) or not self._at(target) or self.busy():
            raise RuntimeError("Cursor or focus changed")
        return current()

    def play(self, points, current):
        for i, point in enumerate(points):
            if i and not self._at(points[i-1]):
                raise RuntimeError("Mouse moved")
            if not self._glide(point, points, current):
                return False
            with self._press_left():
                time.sleep(0.055)
            if not i:
                time.sleep(0.045)
        return True

    def drag(self, points, current):
        if not self._glide(points[0], points, current):
            return False
        with self._press_left():
            time.sleep(0.06)
            if not self._at(points[0]):
                raise RuntimeError("Drag interrupted")
            return self._glide(points[1], points, current, dragging=True)


class Autoplay:
    def __init__(self, mouse, rect=None, state=None):
        self.play_for_win = False
        self.visits = Counter()
        self.widened_fen = None
        self.mouse = mouse
        self.interrupted = False
        self.rect = None
        self.expected = None  # Last verified position, never advanced on input alone.
        self._approved_plan = None
        self.finish_candidate = None
        self.finish_settle_until = 0.0
        self.pending = None
        self.attempts = 0
        self.deadline = 0.0
        self.rescan_at = 0.0
        self.expires = time.monotonic() + 10
        self.status = "Finding board"
        self.last_status = ""
        self.retry_seen = None
        self.mismatch_since = None
        self.stalled_since = None
        self.turn_since = None
        self.engine_since = None
        self.opponent_scan = 0.0
        if state is not None:
            self.bind(rect, state)

    def bind(self, rect, state):
        self._approved_plan = None
        self.rect = rect
        self.white = state.white_at_bottom
        self.expected = chess.Board(state.fen)
        self.visits = Counter([position_key(self.expected)])
        self.expires = 0.0
        self.check_focus(rect)

    def check_focus(self, rect):
        center = (round(rect.left + rect.width / 2), round(rect.top + rect.height / 2))
        if not self.rect.is_close_to(rect, 3, 3) or not self.mouse.focused([center]):
            raise RuntimeError("Board moved or lost focus")

    def observe(self, state, rect):
        """Match the complete placement, including captures, castling and a fast reply."""
        self._approved_plan = None
        self.check_focus(rect)
        if not state.is_valid or state.white_at_bottom != self.white:
            raise RuntimeError("Board orientation or validity changed")
        placement = state.fen.split()[0]
        if self.expected.board_fen() == placement:
            return
        move = self.pending[0] if self.pending else None
        # A manual move can supersede an unconfirmed click. Only accept
        # legal continuations from the last verified placement.
        if move and (self.mismatch_since is None or time.monotonic() - self.mismatch_since < 0.25):
            # A moving pawn may look like a legal one-square move mid-animation.
            # Wait for another clean scan before accepting an alternate move.
            options = [move]
            if move.promotion:
                options.extend(chess.Move(move.from_square, move.to_square, kind)
                               for kind in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT)
                               if kind != move.promotion)
        elif self.expected.turn == self.white:
            direct = match_single_move(self.expected, chess.BaseBoard(placement))
            if direct:
                options = [direct[1]]
            else:
                options = ([move] if move else []) + [
                    m for m in self.expected.legal_moves if m != move
                ]
        else:
            options = [None]
        for option in options:
            candidate = self.expected.copy(stack=False)
            confirmed = []
            if option:
                candidate.push(option)
                confirmed.append(option)
            if candidate.board_fen() == placement:
                break
            if candidate.turn == self.white:
                raise PositionMismatch("Unexpected position")
            matched = match_single_move(candidate, chess.BaseBoard(placement))
            if matched:
                confirmed.append(matched[1])
                break
        else:
            raise PositionMismatch("Unexpected reply")
        # Commit only a complete match. Keep the verified move history so
        # python-chess can detect automatic fivefold repetition draws.
        for move in confirmed:
            self.expected.push(move)
            self.visits[position_key(self.expected)] += 1
        self.widened_fen = None
        self.finish_candidate = None
        self.pending = None
        self.attempts = 0
        self.retry_seen = None
        self.expires = 0.0

    def _prefer_win(self, board, result, best):
        def visits_after(move):
            after = self.expected.copy(stack=False)
            after.push(move)
            return self.visits[position_key(after)]

        count = visits_after(best)
        top = result.best_line
        if not count or (count == 1 and (top.mate_in is not None or top.score_cp is None)):
            return best
        if len(result.lines) == 1 and self.widened_fen != result.fen and board.legal_moves.count() > 1:
            self.widened_fen = result.fen
            self.status = "Checking alternatives"
            raise NeedAlternatives
        sign = 1 if self.white else -1
        # On the third occurrence the opponent can claim a draw regardless
        # of the engine score, since Stockfish receives only the current FEN.
        floor = 0 if count >= 2 else max(0, sign * top.score_cp - 25)
        for line in result.lines[1:]:
            if line.mate_in is not None:
                if sign * line.mate_in <= 0:
                    continue
            elif line.score_cp is None or sign * line.score_cp < floor:
                continue
            try:
                move = _engine_move(board, line.best_uci)
            except ValueError:
                continue
            if move not in self.expected.legal_moves or visits_after(move):
                continue
            after = board.copy(stack=False)
            after.push(move)
            if after.is_stalemate() or after.is_insufficient_material() or after.can_claim_fifty_moves():
                continue
            return move
        return best

    def plan(self, state, result, rect):
        self.observe(state, rect)
        board = chess.Board(state.fen)
        if not board.is_valid() or board.is_game_over() or self.expected.is_game_over():
            raise RuntimeError("Invalid position or game over")
        if self.expected.turn != board.turn:
            raise RuntimeError("Turn mismatch")
        if board.turn != self.white:
            self.status = "Opponent's turn"
            return
        if self.mouse.busy():
            self.status = "Release mouse or keys"
            return
        if self.pending:
            if self.waiting_promotion:
                self.check_promotion_timeout(time.monotonic())
                return
            self.status = "Verifying move"
            if time.monotonic() < self.deadline:
                return
            if self.attempts >= 2:
                raise RuntimeError("Move failed twice")
            move = self.pending[0]
            if move not in board.legal_moves or move not in self.expected.legal_moves:
                raise RuntimeError("Retry conflicts with verified board")
        else:
            self.status = "Analyzing your turn"
            if not result or result.fen != state.fen:
                return
            if result.error:
                raise RuntimeError("Engine error")
            if not result.is_final:
                return
            if not result.best_line or result.white_at_bottom != self.white:
                raise RuntimeError("No matching final analysis")
            move = _engine_move(board, result.best_line.best_uci)
            if not move or move not in self.expected.legal_moves:
                raise RuntimeError("Move conflicts with verified board")
            if self.play_for_win:
                move = self._prefer_win(board, result, move)
        # Even a tolerated shift can put a stale retry over the adjacent file.
        points = []
        for row, col in uci_to_grid_coords(move.uci(), self.white):
            x, y = rect.square_center_local(row, col)
            points.append((round(rect.left + x), round(rect.top + y)))
        self._approved_plan = (state.fen, move.uci(), tuple(points))
        return move, points

    @property
    def waiting_promotion(self):
        return bool(self.pending and self.pending[0].promotion)

    def check_promotion_timeout(self, now):
        if self.waiting_promotion and now >= self.deadline:
            raise RuntimeError("Promotion unconfirmed. Finish it and press Alt+A")

    def pending_repetition(self, board):
        # The pending move is not counted until its placement is confirmed.
        return self.visits[position_key(board)] >= 2

    def result_message(self, board):
        outcome = board.outcome()
        if outcome is None:
            return None
        reason = outcome.termination.name.lower().replace("_", " ")
        result = "Draw" if outcome.winner is None else ("You won" if outcome.winner == self.white else "You lost")
        return f"Game over - {result} by {reason}"

    def execute(self, state, plan, current=lambda: True):
        # Each fresh verification authorizes exactly one action. Consume the
        # immutable snapshot before yielding to a potentially blocking mouse.
        approved, self._approved_plan = self._approved_plan, None
        if (not state.is_valid or state.white_at_bottom != self.white
                or approved != (state.fen, plan[0].uci(), tuple(plan[1]))):
            raise RuntimeError("Move needs a current verified plan")
        if not current():
            return False
        perform = self.mouse.drag if self.pending else self.mouse.play
        if not perform(plan[1], current):
            return False
        final = self.expected.copy()
        final.push(plan[0])
        self.finish_candidate = final if final.is_game_over() or self.pending_repetition(final) else None
        self.pending = plan
        self.attempts += 1
        now = time.monotonic()
        self.finish_settle_until = now + 0.65
        self.deadline = now + (1.2 if self.attempts == 1 else 2.0)
        self.rescan_at = now + 0.35
        self.status = "Verifying move" if self.attempts == 1 else "Checking drag"
        if self.waiting_promotion:
            # Never retry a drag through a piece picker.
            self.deadline = now + 30.0
            piece = chess.piece_name(plan[0].promotion)
            self.status = f"Choose {piece} if prompted"
        return True
