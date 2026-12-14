"""Chess position validator, orientation & turn inferrer, and temporal state tracker.

Transforms raw per-frame 8x8 CNN classifications into rock-solid, chess-legal FENs by:
  - Rejecting mid-animation / occluded frames (king count, pawn rank, confidence checks).
  - Requiring consecutive-frame temporal consensus before emitting position changes.
  - Auto-detecting and stably locking board orientation (White-bottom vs Black-bottom).
  - Tracking legal 1-ply and 2-ply move transitions (including double castling, en passant,
    and promotions) via python-chess to preserve exact castling rights and en passant squares.
  - Inferring side-to-move on static/jumped/stepped-back positions from check legality and
    highlighted last-move squares (including Lichess castling highlight pairs).
"""

from __future__ import annotations

import time
from collections.abc import Sequence

from dataclasses import replace
import chess

from ..models import (
    OrientationMode,
    PieceClassification,
    RecognizedState,
    TurnColor,
    TurnMode,
    chess_square_to_grid,
    grid_to_chess_square,
    uci_to_grid_coords,
)

WHITE_PIECES = frozenset("PNBRQK")
BLACK_PIECES = frozenset("pnbrqk")
CLASS_SYMBOLS: tuple[str, ...] = (".", "P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k")
_WHITE_KING_IDX = 6
_BLACK_KING_IDX = 12

START_PLACEMENT = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"
START_GRID_WHITE = (
    ("r", "n", "b", "q", "k", "b", "n", "r"),
    ("p", "p", "p", "p", "p", "p", "p", "p"),
    (".", ".", ".", ".", ".", ".", ".", "."),
    (".", ".", ".", ".", ".", ".", ".", "."),
    (".", ".", ".", ".", ".", ".", ".", "."),
    (".", ".", ".", ".", ".", ".", ".", "."),
    ("P", "P", "P", "P", "P", "P", "P", "P"),
    ("R", "N", "B", "Q", "K", "B", "N", "R"),
)
START_GRID_BLACK = tuple(tuple(reversed(r)) for r in reversed(START_GRID_WHITE))


def grid_to_placement_fen(grid: Sequence[Sequence[str]], white_at_bottom: bool) -> str:
    """Convert a visual 8x8 grid (row 0 = top, col 0 = left) into FEN piece-placement field."""
    ranks: list[str] = []
    if white_at_bottom:
        rows_iter = range(8)
        cols_order = range(8)
    else:
        rows_iter = range(7, -1, -1)
        cols_order = range(7, -1, -1)

    for r in rows_iter:
        empty_run = 0
        parts: list[str] = []
        for c in cols_order:
            ch = grid[r][c]
            if ch == ".":
                empty_run += 1
            else:
                if empty_run > 0:
                    parts.append(str(empty_run))
                    empty_run = 0
                parts.append(ch)
        if empty_run > 0:
            parts.append(str(empty_run))
        ranks.append("".join(parts))
    return "/".join(ranks)


def _is_8x8(grid: Sequence[Sequence[object]]) -> bool:
    return len(grid) == 8 and all(len(row) == 8 for row in grid)


def validate_raw_grid(grid: Sequence[Sequence[str]]) -> tuple[bool, str]:
    """Check fundamental chess invariants independent of board orientation,
    including Stockfish 19's strict promotion-budget piece-count invariant."""
    if not _is_8x8(grid):
        return False, "Grid is not 8x8"

    wk = bk = wp = bp = wq = bq = wr = br = wb = bb = wn = bn = w_total = b_total = 0
    for r in range(8):
        for c in range(8):
            ch = grid[r][c]
            if ch == ".":
                continue
            if ch == "K":
                wk += 1
                w_total += 1
            elif ch == "k":
                bk += 1
                b_total += 1
            elif ch == "P":
                if r in (0, 7):
                    return False, "White pawn detected on back rank"
                wp += 1
                w_total += 1
            elif ch == "p":
                if r in (0, 7):
                    return False, "Black pawn detected on back rank"
                bp += 1
                b_total += 1
            elif ch == "Q":
                wq += 1
                w_total += 1
            elif ch == "q":
                bq += 1
                b_total += 1
            elif ch == "R":
                wr += 1
                w_total += 1
            elif ch == "r":
                br += 1
                b_total += 1
            elif ch == "B":
                wb += 1
                w_total += 1
            elif ch == "b":
                bb += 1
                b_total += 1
            elif ch == "N":
                wn += 1
                w_total += 1
            elif ch == "n":
                bn += 1
                b_total += 1
            else:
                return False, f"Unknown symbol '{ch}'"

    if wk != 1 or bk != 1:
        return False, f"Invalid king count (W={wk}, B={bk})"
    if wp > 8 or bp > 8:
        return False, f"Too many pawns (W={wp}, B={bp})"
    if w_total > 16 or b_total > 16:
        return False, f"Too many pieces (W={w_total}, B={b_total})"

    # Stockfish 19 Position::set() aborts if extra promoted pieces exceed missing pawns!
    w_extra = max(0, wq - 1) + max(0, wr - 2) + max(0, wb - 2) + max(0, wn - 2)
    b_extra = max(0, bq - 1) + max(0, br - 2) + max(0, bb - 2) + max(0, bn - 2)
    if wp + w_extra > 8 or bp + b_extra > 8:
        return False, f"Impossible promoted piece count (W={wp}+{w_extra}, B={bp}+{b_extra})"
    return True, ""


def _infer_castling_rights(board: chess.Board) -> str:
    """Conservatively infer potential castling rights when jumping into an unknown position."""
    rights = []
    if board.piece_at(chess.E1) == chess.Piece(chess.KING, chess.WHITE):
        if board.piece_at(chess.H1) == chess.Piece(chess.ROOK, chess.WHITE):
            rights.append("K")
        if board.piece_at(chess.A1) == chess.Piece(chess.ROOK, chess.WHITE):
            rights.append("Q")
    if board.piece_at(chess.E8) == chess.Piece(chess.KING, chess.BLACK):
        if board.piece_at(chess.H8) == chess.Piece(chess.ROOK, chess.BLACK):
            rights.append("k")
        if board.piece_at(chess.A8) == chess.Piece(chess.ROOK, chess.BLACK):
            rights.append("q")
    return "".join(rights) or "-"


def _build_board(placement: str, turn: TurnColor, castling: str | None = None, ep: str = "-") -> chess.Board:
    b = chess.Board(None)
    b.set_board_fen(placement)
    b.turn = chess.WHITE if turn == "w" else chess.BLACK
    c_str = castling if castling is not None else _infer_castling_rights(b)
    b.set_castling_fen(c_str)
    if ep != "-":
        try:
            b.ep_square = chess.parse_square(ep)
        except ValueError:
            b.ep_square = None
    return b


def _path_is_clear(
    grid: Sequence[Sequence[str]],
    from_rc: tuple[int, int],
    to_rc: tuple[int, int],
) -> bool:
    """Return True if every strictly intermediate square between from_rc and to_rc is empty."""
    fr, fc = from_rc
    tr, tc = to_rc
    dr = tr - fr
    dc = tc - fc
    steps = max(abs(dr), abs(dc))
    if steps <= 1:
        return True
    sr = 0 if dr == 0 else (1 if dr > 0 else -1)
    sc = 0 if dc == 0 else (1 if dc > 0 else -1)
    for k in range(1, steps):
        if grid[fr + k * sr][fc + k * sc] != ".":
            return False
    return True


def _is_plausible_move_geometry(
    piece_sym: str,
    from_rc: tuple[int, int],
    to_rc: tuple[int, int],
    white_at_bottom: bool,
    grid: Sequence[Sequence[str]],
) -> bool:
    """Check whether `piece_sym` on `to_rc` could legally have moved from empty `from_rc`.

    Filters out false highlight pairs caused by a red check square on a king or a user-clicked
    piece paired with an unrelated empty from-square!
    """
    fr, fc = from_rc
    tr, tc = to_rc
    dr = tr - fr
    dc = tc - fc
    adr = abs(dr)
    adc = abs(dc)
    if adr == 0 and adc == 0:
        return False

    p_low = piece_sym.lower()
    is_white = piece_sym in WHITE_PIECES
    fwd = -1 if (is_white == white_at_bottom) else 1
    promo_rank = 0 if fwd == -1 else 7

    # Allow any promoted piece (Q/R/B/N) arriving via 1-step forward or diagonal pawn promotion
    if tr == promo_rank and dr == fwd and adc <= 1 and p_low in ("q", "r", "b", "n"):
        return True

    if p_low == "n":
        return (adr, adc) in ((1, 2), (2, 1))
    if p_low == "k":
        return max(adr, adc) == 1
    if p_low == "r":
        return (adr == 0 or adc == 0) and _path_is_clear(grid, from_rc, to_rc)
    if p_low == "b":
        return (adr == adc) and _path_is_clear(grid, from_rc, to_rc)
    if p_low == "q":
        return (adr == 0 or adc == 0 or adr == adc) and _path_is_clear(grid, from_rc, to_rc)
    if p_low == "p":
        if fr in (0, 7) or tr in (0, 7):
            return False
        if dr == fwd and adc in (0, 1):
            return True
        start_rank = 6 if fwd == -1 else 1
        if dr == 2 * fwd and adc == 0 and fr == start_rank and grid[fr + fwd][fc] == ".":
            return True
        return False
    return False


def _check_highlight_pair(
    grid: Sequence[Sequence[str]],
    sq_a: tuple[int, int],
    sq_b: tuple[int, int],
    white_at_bottom: bool = True,
) -> TurnColor | None:
    ra, ca = sq_a
    rb, cb = sq_b
    if not (0 <= ra < 8 and 0 <= ca < 8 and 0 <= rb < 8 and 0 <= cb < 8):
        return None
    pa = grid[ra][ca]
    pb = grid[rb][cb]
    pair = (pa, pb)
    empties = sum(1 for p in pair if p == ".")
    whites = sum(1 for p in pair if p in WHITE_PIECES)
    blacks = sum(1 for p in pair if p in BLACK_PIECES)

    # Castling sites highlight either both origins, both destinations or the
    # king's move. All three require the actual post-castling arrangement.
    if ra == rb and ra in (0, 7):
        white = (ra == 7) == white_at_bottom
        row = grid[ra] if white_at_bottom else grid[ra][::-1]
        cols = {ca, cb} if white_at_bottom else {7 - ca, 7 - cb}
        king, rook = ("K", "R") if white else ("k", "r")
        for rook_from, king_to, rook_to in ((7, 6, 5), (0, 2, 3)):
            if (cols in ({4, rook_from}, {king_to, rook_to}, {4, king_to})
                    and row[4] == row[rook_from] == "."
                    and row[king_to] == king and row[rook_to] == rook
                    and (rook_from == 7 or row[1] == ".")):
                return "b" if white else "w"

    # Normal move or capture: 1 empty (from) + 1 piece (to) with valid chess-piece geometry!
    if empties == 1 and (whites == 1 or blacks == 1):
        from_rc, to_rc, piece_sym = (sq_a, sq_b, pb) if pa == "." else (sq_b, sq_a, pa)
        if not _is_plausible_move_geometry(piece_sym, from_rc, to_rc, white_at_bottom, grid):
            return None
        return "b" if piece_sym in WHITE_PIECES else "w"

    return None


def _infer_turn_from_highlights(
    grid: Sequence[Sequence[str]],
    highlighted_squares: Sequence[tuple[int, int]],
    white_at_bottom: bool = True,
) -> TurnColor | None:
    """Infer whose turn it is NOW from chess-geometry-validated highlighted last-move squares.

    When 3+ ungrouped squares are passed, checks ALL pairs and returns None if valid pairs
    disagree on side-to-move (never lets a clicked piece or premove invert turn!).
    """
    if len(highlighted_squares) < 2:
        return None

    cand = list(highlighted_squares[:6])
    if len(cand) == 2:
        return _check_highlight_pair(grid, cand[0], cand[1], white_at_bottom=white_at_bottom)

    found_turns: set[TurnColor] = set()
    for i in range(len(cand)):
        for j in range(i + 1, len(cand)):
            r_pair = _check_highlight_pair(grid, cand[i], cand[j], white_at_bottom=white_at_bottom)
            if r_pair is not None:
                found_turns.add(r_pair)
    if len(found_turns) == 1:
        return next(iter(found_turns))
    return None


def _estimate_orientation_from_grid(grid: Sequence[Sequence[str]]) -> tuple[bool, float]:
    """Estimate (white_at_bottom, confidence) from piece vertical distribution."""
    if tuple(tuple(r) for r in grid) == START_GRID_WHITE:
        return True, 1.0
    if tuple(tuple(r) for r in grid) == START_GRID_BLACK:
        return False, 1.0

    w_sum = 0.0
    w_wt = 0.0
    b_sum = 0.0
    b_wt = 0.0

    for r in range(8):
        for c in range(8):
            ch = grid[r][c]
            if ch == ".":
                continue
            wt = 2.5 if ch in ("K", "k") else (2.0 if ch in ("P", "p") else 1.0)
            if ch in WHITE_PIECES:
                w_sum += r * wt
                w_wt += wt
            elif ch in BLACK_PIECES:
                b_sum += r * wt
                b_wt += wt

    if w_wt == 0 or b_wt == 0:
        return True, 0.0

    w_mean = w_sum / w_wt
    b_mean = b_sum / b_wt
    diff = w_mean - b_mean
    conf = min(1.0, abs(diff) / 4.0)
    return diff >= 0.0, conf


def _restore_double_push_ep(
    board: chess.Board, highlights: Sequence[tuple[int, int]], white_at_bottom: bool
) -> None:
    """Restore en passant only if an exact pair replays as a legal double pawn push."""
    if len(highlights) != 2 or board.ep_square is not None:
        return
    (ra, ca), (rb, cb) = highlights
    if ca != cb or abs(ra - rb) != 2 or not (0 <= ca < 8 and 0 <= ra < 8 and 0 <= rb < 8):
        return
    src = grid_to_chess_square(ra, ca, white_at_bottom)
    dst = grid_to_chess_square(rb, cb, white_at_bottom)
    if board.piece_at(src) is not None:
        src, dst = dst, src
    pawn = chess.Piece(chess.PAWN, not board.turn)
    if board.piece_at(src) is not None or board.piece_at(dst) != pawn:
        return
    before = board.copy(stack=False)
    before.turn = pawn.color
    before.remove_piece_at(dst)
    before.set_piece_at(src, pawn)
    if before.is_valid() and before.is_legal(chess.Move(src, dst)):
        board.ep_square = (src + dst) // 2


def _find_1ply_transition(prev_board: chess.Board, target_placement: str) -> tuple[chess.Board, chess.Move] | None:
    """Return (next_board, move) if `target_placement` is reachable in 1 legal move."""
    target = chess.BaseBoard(target_placement)
    return match_single_move(prev_board, target)


def match_single_move(prev_board: chess.Board, target: chess.BaseBoard):
    """Restrict legal generation to pieces that changed colour occupancy."""
    us = prev_board.turn
    before = prev_board.occupied_co[us]
    after = target.occupied_co[us]
    sources = before & ~after
    destinations = after & ~before
    # python-chess filters castling on the rook square before emitting e1g1 etc.
    if sources & prev_board.kings:
        destinations |= sources & prev_board.rooks
    # Chess960 can leave a castling piece on its original square.
    if prev_board.chess960:
        sources = destinations = chess.BB_ALL
    if not sources or not destinations:
        return None
    for move in prev_board.generate_legal_moves(sources, destinations):
        cand = prev_board.copy(stack=False)
        cand.push(move)
        if _same_pieces(cand, target):
            return cand, move
    return None


def _same_pieces(left: chess.BaseBoard, right: chess.BaseBoard) -> bool:
    # Recognition has no promoted-piece flag or move counters.
    return (left.occupied_co == right.occupied_co and left.pawns == right.pawns
            and left.knights == right.knights and left.bishops == right.bishops
            and left.rooks == right.rooks and left.queens == right.queens and left.kings == right.kings)


def _move_matches_highlights(
    move: chess.Move,
    highlighted_squares: Sequence[tuple[int, int]],
    white_at_bottom: bool,
    board: chess.Board | None = None,
) -> bool:
    if len(highlighted_squares) < 2:
        return False
    hl_set = set(highlighted_squares[:6])
    fr_rc = chess_square_to_grid(move.from_square, white_at_bottom)
    to_rc = chess_square_to_grid(move.to_square, white_at_bottom)
    if len(hl_set) == 2:
        if {fr_rc, to_rc} == hl_set:
            return True
    elif fr_rc in hl_set and to_rc in hl_set:
        return True

    # Support Lichess (King_from + Rook_from) and Chess.com (King_to + Rook_to) castling highlights
    if board is not None and board.is_castling(move):
        if move.from_square == chess.E1 and move.to_square == chess.G1:
            alt_pairs = ((chess.E1, chess.H1), (chess.G1, chess.F1))
        elif move.from_square == chess.E1 and move.to_square == chess.C1:
            alt_pairs = ((chess.E1, chess.A1), (chess.C1, chess.D1))
        elif move.from_square == chess.E8 and move.to_square == chess.G8:
            alt_pairs = ((chess.E8, chess.H8), (chess.G8, chess.F8))
        elif move.from_square == chess.E8 and move.to_square == chess.C8:
            alt_pairs = ((chess.E8, chess.A8), (chess.C8, chess.D8))
        else:
            alt_pairs = ()
        for sq_a, sq_b in alt_pairs:
            rc_a = chess_square_to_grid(sq_a, white_at_bottom)
            rc_b = chess_square_to_grid(sq_b, white_at_bottom)
            if len(hl_set) == 2:
                if {rc_a, rc_b} == hl_set:
                    return True
            elif rc_a in hl_set and rc_b in hl_set:
                return True
    return False


def _find_2ply_transition(
    prev_board: chess.Board,
    target_placement: str,
    highlighted_squares: Sequence[tuple[int, int]] = (),
    white_at_bottom: bool = True,
) -> tuple[chess.Board, chess.Move] | None:
    """Fast 2-ply legal search restricted to squares that changed between prev and target.

    Supports up to 8 changed squares (e.g., consecutive kingside/queenside castling by both sides).
    When multiple 2-ply sequences reach `target_placement`, prefers the one whose second move
    matches `highlighted_squares` so `last_move_uci` and `ep_square` stay exact.
    """
    target_b = chess.Board(None)
    target_b.set_board_fen(target_placement)

    changed_sqs: set[int] = set()
    for sq in chess.SQUARES:
        if prev_board.piece_at(sq) != target_b.piece_at(sq):
            changed_sqs.add(sq)

    if len(changed_sqs) == 0 or len(changed_sqs) > 8:
        return None

    fallback: tuple[chess.Board, chess.Move] | None = None
    has_hl = len(highlighted_squares) >= 2

    for m1 in prev_board.legal_moves:
        if m1.from_square not in changed_sqs and m1.to_square not in changed_sqs:
            continue
        b1 = prev_board.copy(stack=False)
        b1.push(m1)
        for m2 in b1.legal_moves:
            if m2.from_square not in changed_sqs and m2.to_square not in changed_sqs and m2.to_square != m1.to_square:
                continue
            b2 = b1.copy(stack=False)
            b2.push(m2)
            if _same_pieces(b2, target_b):
                if not has_hl or _move_matches_highlights(m2, highlighted_squares, white_at_bottom, board=b1):
                    return b2, m2
                if fallback is None:
                    fallback = (b2, m2)
    return fallback


def _order_ply_moves(
    board: chess.Board,
    diff_sqs: set[int],
    target_pieces: tuple[chess.Piece | None, ...],
    prev_to_sq: int | None = None,
) -> list[chess.Move]:
    """Filter and prioritize legal moves touching `diff_sqs` (vacating & exact-landing moves first)
    so 3-ply and 4-ply premove searches locate real continuations in tens of nodes."""
    scored: list[tuple[int, chess.Move]] = []
    for mv in board.legal_moves:
        f_in = mv.from_square in diff_sqs
        t_in = mv.to_square in diff_sqs
        if not f_in and not t_in and (prev_to_sq is None or mv.to_square != prev_to_sq):
            continue
        score = 0
        if f_in and target_pieces[mv.from_square] is None:
            score += 4
        elif f_in:
            score += 2
        if t_in:
            moved_p = board.piece_at(mv.from_square)
            if moved_p is not None and mv.promotion is not None:
                moved_p = chess.Piece(mv.promotion, moved_p.color)
            score += 4 if target_pieces[mv.to_square] == moved_p else 1
        if board.is_capture(mv):
            score += 1
        scored.append((score, mv))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [mv for _, mv in scored]


def _find_3ply_transition(
    prev_board: chess.Board,
    target_placement: str,
    highlighted_squares: Sequence[tuple[int, int]] = (),
    white_at_bottom: bool = True,
    max_nodes: int = 2500,
) -> tuple[chess.Board, chess.Move] | None:
    """Fast pruned 3-ply legal search for rapid premove chains (move + premove + premove).

    Uses move-ordered in-place push/pop, per-ply changed-square upper bounds, and a bounded
    secondary pass for identical-square trade+refill or check+retreat 3-ply sequences.
    """
    target_b = chess.Board(None)
    target_b.set_board_fen(target_placement)
    target_pieces = tuple(target_b.piece_at(sq) for sq in chess.SQUARES)

    changed_sqs: set[int] = {sq for sq in chess.SQUARES if prev_board.piece_at(sq) != target_pieces[sq]}
    if len(changed_sqs) == 0 or len(changed_sqs) > 10:
        return None

    b = prev_board.copy(stack=False)
    has_hl = len(highlighted_squares) >= 2
    fallback: tuple[chess.Board, chess.Move] | None = None
    nodes = 0

    def _search_from_m1(m1: chess.Move) -> tuple[chess.Board, chess.Move] | None:
        nonlocal fallback, nodes
        b.push(m1)
        diff1 = {sq for sq in chess.SQUARES if b.piece_at(sq) != target_pieces[sq]}
        if 1 <= len(diff1) <= 8:
            for m2 in _order_ply_moves(b, diff1, target_pieces, prev_to_sq=m1.to_square):
                nodes += 1
                if nodes > max_nodes:
                    b.pop()
                    return fallback
                b.push(m2)
                diff2 = {sq for sq in chess.SQUARES if b.piece_at(sq) != target_pieces[sq]}
                if 2 <= len(diff2) <= 4:
                    for m3 in b.legal_moves:
                        if m3.from_square not in diff2:
                            continue
                        if m3.to_square not in diff2 and not b.is_castling(m3):
                            continue
                        hl_match = (not has_hl) or _move_matches_highlights(
                            m3, highlighted_squares, white_at_bottom, board=b
                        )
                        b.push(m3)
                        if b.board_fen() == target_placement:
                            snap = b.copy(stack=False)
                            b.pop()
                            if hl_match:
                                b.pop()
                                b.pop()
                                return snap, m3
                            if fallback is None:
                                fallback = (snap, m3)
                        else:
                            b.pop()
                b.pop()
        b.pop()
        return None

    primary_m1 = _order_ply_moves(b, changed_sqs, target_pieces)
    primary_set = set(primary_m1)
    for m1 in primary_m1:
        hit = _search_from_m1(m1)
        if hit is not None:
            return hit
        if nodes > max_nodes:
            return fallback

    # Secondary bounded pass for trade+refill (e.g. Rxe8+ Rxe8 Rae1) or check+retreat (Bb5+ c6 Bf1)
    # where m1's from & to squares returned to their original occupancy by ply 3.
    if fallback is None and len(changed_sqs) <= 4 and nodes < max_nodes:
        extra_m1 = [
            mv
            for mv in b.legal_moves
            if mv not in primary_set and (
                b.is_capture(mv) or b.gives_check(mv)
                or (len(highlighted_squares) == 2 and _move_matches_highlights(mv, highlighted_squares, white_at_bottom))
            )
        ]
        for m1 in extra_m1:
            hit = _search_from_m1(m1)
            if hit is not None:
                return hit
            if nodes > max_nodes:
                return fallback
    return fallback


def _find_4ply_transition(
    prev_board: chess.Board,
    target_placement: str,
    highlighted_squares: Sequence[tuple[int, int]] = (),
    white_at_bottom: bool = True,
    max_nodes: int = 4000,
) -> tuple[chess.Board, chess.Move] | None:
    """Fast pruned 4-ply legal search for rapid bullet premove exchanges (2 moves each)
    landing inside a single animation/DWM settle window. Preserves exact turn & castling rights."""
    target_b = chess.Board(None)
    target_b.set_board_fen(target_placement)
    target_pieces = tuple(target_b.piece_at(sq) for sq in chess.SQUARES)

    changed_sqs: set[int] = {sq for sq in chess.SQUARES if prev_board.piece_at(sq) != target_pieces[sq]}
    if len(changed_sqs) == 0 or len(changed_sqs) > 12:
        return None

    b = prev_board.copy(stack=False)
    has_hl = len(highlighted_squares) >= 2
    fallback: tuple[chess.Board, chess.Move] | None = None
    nodes = 0

    for m1 in _order_ply_moves(b, changed_sqs, target_pieces):
        b.push(m1)
        diff1 = {sq for sq in chess.SQUARES if b.piece_at(sq) != target_pieces[sq]}
        if 1 <= len(diff1) <= 10:
            for m2 in _order_ply_moves(b, diff1, target_pieces, prev_to_sq=m1.to_square):
                b.push(m2)
                diff2 = {sq for sq in chess.SQUARES if b.piece_at(sq) != target_pieces[sq]}
                if 1 <= len(diff2) <= 8:
                    for m3 in _order_ply_moves(b, diff2, target_pieces, prev_to_sq=m2.to_square):
                        nodes += 1
                        if nodes > max_nodes:
                            b.pop()
                            b.pop()
                            return fallback
                        b.push(m3)
                        diff3 = {sq for sq in chess.SQUARES if b.piece_at(sq) != target_pieces[sq]}
                        if 2 <= len(diff3) <= 4:
                            for m4 in b.legal_moves:
                                if m4.from_square not in diff3:
                                    continue
                                if m4.to_square not in diff3 and not b.is_castling(m4):
                                    continue
                                hl_match = (not has_hl) or _move_matches_highlights(
                                    m4, highlighted_squares, white_at_bottom, board=b
                                )
                                b.push(m4)
                                if b.board_fen() == target_placement:
                                    snap = b.copy(stack=False)
                                    b.pop()
                                    if hl_match:
                                        b.pop()
                                        b.pop()
                                        b.pop()
                                        return snap, m4
                                    if fallback is None:
                                        fallback = (snap, m4)
                                else:
                                    b.pop()
                        b.pop()
                b.pop()
        b.pop()
    return fallback


def _infer_orientation_from_pawn_highlight(
    grid: Sequence[Sequence[str]],
    highlighted_squares: Sequence[tuple[int, int]],
) -> bool | None:
    """If an exact 2-square last-move highlight shows a pawn moving vertically, return exact white_at_bottom."""
    if len(highlighted_squares) != 2:
        return None
    (ra, ca), (rb, cb) = highlighted_squares[0], highlighted_squares[1]
    if not (0 <= ra < 8 and 0 <= ca < 8 and 0 <= rb < 8 and 0 <= cb < 8):
        return None
    pa, pb = grid[ra][ca], grid[rb][cb]
    if pa == "." and pb in ("P", "p"):
        src, dst, sym = (ra, ca), (rb, cb), pb
    elif pb == "." and pa in ("P", "p"):
        src, dst, sym = (rb, cb), (ra, ca), pa
    else:
        return None
    white_at_bottom = (dst[0] < src[0]) == (sym == "P")
    if not _is_plausible_move_geometry(sym, src, dst, white_at_bottom, grid):
        return None
    return white_at_bottom


def _material_increased(
    prev_grid: Sequence[Sequence[str]],
    cur_grid: Sequence[Sequence[str]],
) -> bool:
    """Return True if total White or Black pieces (or pawns) increased — impossible in a single game,
    indicating a switch to a brand-new game or puzzle."""
    pw = pb = ppw = ppb = 0
    for row in prev_grid:
        for ch in row:
            if ch in WHITE_PIECES:
                pw += 1
                if ch == "P":
                    ppw += 1
            elif ch in BLACK_PIECES:
                pb += 1
                if ch == "p":
                    ppb += 1
    cw = cb = cpw = cpb = 0
    for row in cur_grid:
        for ch in row:
            if ch in WHITE_PIECES:
                cw += 1
                if ch == "P":
                    cpw += 1
            elif ch in BLACK_PIECES:
                cb += 1
                if ch == "p":
                    cpb += 1
    return cw > pw or cb > pb or cpw > ppw or cpb > ppb


def _has_valid_probs(probs: object) -> bool:
    return getattr(probs, "shape", None) == (8, 8, 13)


def _promo_excess(grid: Sequence[Sequence[str]], is_white: bool) -> int:
    """Return how many pieces exceed Stockfish's strict pawns + extra <= 8 promotion budget."""
    p = q = r_cnt = b = n = 0
    if is_white:
        p_s, q_s, r_s, b_s, n_s = "P", "Q", "R", "B", "N"
    else:
        p_s, q_s, r_s, b_s, n_s = "p", "q", "r", "b", "n"
    for row in grid:
        for ch in row:
            if ch == p_s:
                p += 1
            elif ch == q_s:
                q += 1
            elif ch == r_s:
                r_cnt += 1
            elif ch == b_s:
                b += 1
            elif ch == n_s:
                n += 1
    extra = max(0, q - 1) + max(0, r_cnt - 2) + max(0, b - 2) + max(0, n - 2)
    return max(0, (p + extra) - 8)


def _is_legal_chess_grid(
    grid: Sequence[Sequence[str]],
    white_at_bottom_hint: bool | None = None,
) -> bool:
    """Return True if `grid` satisfies raw invariants AND is a valid chess.Board for >=1 turn."""
    if not validate_raw_grid(grid)[0]:
        return False
    if white_at_bottom_hint is not None:
        orientations = [white_at_bottom_hint]
    else:
        est_w, conf = _estimate_orientation_from_grid(grid)
        orientations = [est_w] if conf >= 0.35 else [est_w, not est_w]
    for wab in orientations:
        placement = grid_to_placement_fen(grid, wab)
        if _build_board(placement, "w").is_valid() or _build_board(placement, "b").is_valid():
            return True
    return False


def _transition_match_rank(
    prev_board: chess.Board,
    prev_grid: Sequence[Sequence[str]],
    white_at_bottom: bool,
    cand_grid: Sequence[Sequence[str]],
    allow_2ply: bool = True,
) -> int:
    """Rank how tightly `cand_grid` continues `prev_board`.
    Returns: 4=unchanged, 3=expected 1-ply, 2=flipped-turn 1-ply, 1=2-ply, 0=no legal match.
    """
    if not validate_raw_grid(cand_grid)[0]:
        return 0
    if tuple(tuple(r) for r in cand_grid) == tuple(tuple(r) for r in prev_grid):
        return 4
    placement = grid_to_placement_fen(cand_grid, white_at_bottom)
    if _find_1ply_transition(prev_board, placement) is not None:
        return 3
    flipped = prev_board.copy(stack=False)
    flipped.turn = not prev_board.turn
    flipped.ep_square = None
    if flipped.is_valid() and _find_1ply_transition(flipped, placement) is not None:
        return 2
    if allow_2ply:
        if _find_2ply_transition(prev_board, placement) is not None:
            return 1
        if flipped.is_valid() and _find_2ply_transition(flipped, placement) is not None:
            return 1
    return 0


def _build_repaired_classification(
    orig: PieceClassification,
    grid_mut: list[list[str]],
    conf_mut: list[list[float]],
) -> PieceClassification:
    flat_confs = [v for row in conf_mut for v in row]
    return PieceClassification(
        grid=tuple(tuple(row) for row in grid_mut),
        confidences=tuple(tuple(row) for row in conf_mut),
        mean_confidence=float(sum(flat_confs) / 64.0),
        min_confidence=float(min(flat_confs)),
        inference_ms=orig.inference_ms,
        class_probs=orig.class_probs,
    )


def _find_king_positions(grid: Sequence[Sequence[str]]) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    wk_pos: list[tuple[int, int]] = []
    bk_pos: list[tuple[int, int]] = []
    for r in range(8):
        for c in range(8):
            ch = grid[r][c]
            if ch == "K":
                wk_pos.append((r, c))
            elif ch == "k":
                bk_pos.append((r, c))
    return wk_pos, bk_pos


def _reachable_king_squares(pr: int, pc: int) -> list[tuple[int, int]]:
    """Return stayed + 1-step King neighbors + castling targets from (pr, pc)."""
    out: list[tuple[int, int]] = [(pr, pc)]
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nr, nc = pr + dr, pc + dc
            if 0 <= nr < 8 and 0 <= nc < 8:
                out.append((nr, nc))
    if pr in (0, 7):
        for dc in (-2, 2):
            nc = pc + dc
            if 0 <= nc < 8:
                out.append((pr, nc))
    return out


def _temporal_king_candidates(
    grid_mut: list[list[str]],
    conf_mut: list[list[float]],
    probs: object | None,
    prev_grid: Sequence[Sequence[str]],
    msym: str,
    prev_king_rc: tuple[int, int],
    other_king_rc: tuple[int, int] | None,
) -> list[tuple[int, int, float]]:
    """Return plausible (r, c, p_k) squares for a missing King reachable from `prev_king_rc`."""
    is_white = msym == "K"
    king_idx = _WHITE_KING_IDX if is_white else _BLACK_KING_IDX
    same_slice = slice(1, 7) if is_white else slice(7, 13)
    pr, pc = prev_king_rc
    out: list[tuple[int, int, float]] = []

    for r, c in _reachable_king_squares(pr, pc):
        if other_king_rc is not None and max(abs(r - other_king_rc[0]), abs(c - other_king_rc[1])) <= 1:
            continue
        ch = grid_mut[r][c]
        p_k = float(probs[r, c, king_idx]) if probs is not None else 0.0  # type: ignore[index]
        p_empty = float(probs[r, c, 0]) if probs is not None else (1.0 if ch == "." else 0.0)  # type: ignore[index]

        if ch == ".":
            # Never resurrect a dragged/occluded King onto a clean empty square
            if probs is None or p_empty >= 0.48 or p_k < 0.05:
                continue
        elif (r, c) == prev_king_rc:
            if probs is None:
                if conf_mut[r][c] >= 0.88:
                    continue
            elif p_empty >= 0.55:
                continue
        else:
            if probs is None:
                if ch == prev_grid[r][c] or conf_mut[r][c] >= 0.88:
                    continue
            else:
                if p_empty >= 0.55:
                    continue
                # Prevent an untouched high-confidence opponent piece from masquerading as a King capture
                if ch == prev_grid[r][c] and conf_mut[r][c] >= 0.85:
                    continue
                same_color_ch = (ch in WHITE_PIECES) if is_white else (ch in BLACK_PIECES)
                p_same = float(probs[r, c, same_slice].sum())  # type: ignore[index]
                if not (same_color_ch or conf_mut[r][c] < 0.88 or p_k >= 0.02 or p_same >= 0.20):
                    continue

        out.append((r, c, p_k))
    return out


def _cold_start_king_candidates(
    grid_mut: list[list[str]],
    conf_mut: list[list[float]],
    probs: object,
    msym: str,
    other_king_rc: tuple[int, int] | None,
    prev_king_rc: tuple[int, int] | None,
    prev_grid: Sequence[Sequence[str]] | None = None,
) -> list[tuple[float, int, int]]:
    """Score candidate squares for a missing King using full 13-class softmax probabilities."""
    is_white = msym == "K"
    king_idx = _WHITE_KING_IDX if is_white else _BLACK_KING_IDX
    same_slice = slice(1, 7) if is_white else slice(7, 13)
    base_excess = _promo_excess(grid_mut, is_white)
    scored: list[tuple[float, int, int]] = []

    for r in range(8):
        for c in range(8):
            if other_king_rc is not None and max(abs(r - other_king_rc[0]), abs(c - other_king_rc[1])) <= 1:
                continue
            ch = grid_mut[r][c]
            top_p = float(conf_mut[r][c])
            if prev_grid is not None and ch == prev_grid[r][c] and top_p >= 0.85 and ch != ".":
                continue
            p_empty = float(probs[r, c, 0])  # type: ignore[index]
            p_k = float(probs[r, c, king_idx])  # type: ignore[index]
            p_same = float(probs[r, c, same_slice].sum())  # type: ignore[index]

            if ch == ".":
                # Only consider borderline empty tiles with explicit King probability (excludes hat tips)
                if p_empty >= 0.52 or p_k < 0.04:
                    continue

            is_backrank_pawn = ch in ("P", "p") and r in (0, 7)
            fixes_promo = False
            if base_excess > 0 and ch != "." and ((ch in WHITE_PIECES) == is_white):
                saved = grid_mut[r][c]
                grid_mut[r][c] = msym
                fixes_promo = _promo_excess(grid_mut, is_white) < base_excess
                grid_mut[r][c] = saved

            strong_king_signal = p_k >= 0.04 and top_p < 0.95
            uncertain_cosmetic = (
                ch != "."
                and top_p < 0.78
                and p_empty < 0.45
                and (p_k >= 0.015 or (top_p < 0.62 and p_same >= 0.45))
            )
            if not (is_backrank_pawn or fixes_promo or strong_king_signal or uncertain_cosmetic):
                continue

            score = (
                3.0 * p_k
                + 1.4 * min(1.0, p_k / max(top_p, 0.05))
                + 1.2 * (1.0 - top_p)
                + 0.6 * p_same
                + (1.5 if is_backrank_pawn else 0.0)
                + (1.2 if fixes_promo else 0.0)
                + (0.4 if (prev_king_rc is not None and (r, c) == prev_king_rc) else 0.0)
                - (0.8 if ch == "." else 0.0)
            )
            scored.append((score, r, c))

    scored.sort(key=lambda item: item[0], reverse=True)
    return scored


def repair_king_anomalies(
    classification: PieceClassification,
    prev_grid: Sequence[Sequence[str]] | None = None,
    prev_board: chess.Board | None = None,
    white_at_bottom: bool | None = None,
) -> PieceClassification:
    """Repair cosmetic-King CNN anomalies without hallucinating on occluded/invalid boards.

    Handles:
      1. Tall hat tips poking into the square directly above a King (rank-8 back-rank pawn or
         low-confidence ghost piece blocking an otherwise exact legal continuation).
      2. K<->k color swaps (e.g. bright white/gold hat on a Black King -> W=2, B=0) and
         low-confidence duplicate Kings.
      3. Missing King(s) (e.g. RoChess wizard hat causing e7 King -> 'q'(0.39), P(k)=0.08),
         via temporal legal-transition continuity first and cold-start probabilistic recovery
         second. Strictly rejects occluded/blurred boards and dragged-away empty King squares.
    """
    if not _is_8x8(classification.grid) or not _is_8x8(classification.confidences):
        return classification
    probs = classification.class_probs if _has_valid_probs(classification.class_probs) else None
    wk_pos, bk_pos = _find_king_positions(classification.grid)
    raw_ok, _ = validate_raw_grid(classification.grid)

    # Stage 0: Fast path for already-valid grids (only checks hat-tip ghost right above a King)
    if raw_ok:
        if prev_board is None or prev_grid is None or white_at_bottom is None or probs is None:
            return classification
        ghosts: list[tuple[int, int]] = []
        for kr, kc in (wk_pos[0], bk_pos[0]):
            if kr >= 1:
                gr, gc = kr - 1, kc
                if (
                    classification.grid[gr][gc] != "."
                    and prev_grid[gr][gc] == "."
                    and classification.confidences[gr][gc] < 0.78
                    and float(probs[gr, gc, 0]) >= 0.20
                ):
                    ghosts.append((gr, gc))
        if not ghosts:
            return classification
        if _transition_match_rank(prev_board, prev_grid, white_at_bottom, classification.grid, allow_2ply=True) > 0:
            return classification
        grid_mut = [list(r) for r in classification.grid]
        conf_mut = [list(r) for r in classification.confidences]
        for gr, gc in ghosts:
            grid_mut[gr][gc] = "."
            conf_mut[gr][gc] = max(0.65, float(probs[gr, gc, 0]))
        if _transition_match_rank(prev_board, prev_grid, white_at_bottom, grid_mut, allow_2ply=True) > 0:
            return _build_repaired_classification(classification, grid_mut, conf_mut)
        return classification

    grid_mut = [list(r) for r in classification.grid]
    conf_mut = [list(r) for r in classification.confidences]
    changed = False

    prev_wk_rc: tuple[int, int] | None = None
    prev_bk_rc: tuple[int, int] | None = None
    if prev_grid is not None:
        pwk, pbk = _find_king_positions(prev_grid)
        if len(pwk) == 1:
            prev_wk_rc = pwk[0]
        if len(pbk) == 1:
            prev_bk_rc = pbk[0]

    # Stage 1: Clean up tall hat-tip back-rank pawn spillover on top row (row 0)
    if probs is not None:
        for c in range(8):
            if grid_mut[0][c] in ("P", "p") and conf_mut[0][c] < 0.85 and float(probs[0, c, 0]) >= 0.18:
                below = grid_mut[1][c]
                if below in ("K", "k") or (below != "." and (len(wk_pos) == 0 or len(bk_pos) == 0)):
                    grid_mut[0][c] = "."
                    conf_mut[0][c] = max(0.65, float(probs[0, c, 0]))
                    changed = True
        if changed and _is_legal_chess_grid(grid_mut, white_at_bottom):
            return _build_repaired_classification(classification, grid_mut, conf_mut)

    # Stage 2a: K<->k color swap (e.g. bright hat on Black King -> W=2, B=0 or dark hat on White King)
    wk_pos, bk_pos = _find_king_positions(grid_mut)
    if (len(wk_pos) == 2 and len(bk_pos) == 0) or (len(bk_pos) == 2 and len(wk_pos) == 0):
        swap_to_black = len(wk_pos) == 2
        dup_positions = wk_pos if swap_to_black else bk_pos
        miss_sym = "k" if swap_to_black else "K"
        miss_idx = _BLACK_KING_IDX if swap_to_black else _WHITE_KING_IDX
        prev_miss_rc = prev_bk_rc if swap_to_black else prev_wk_rc
        prev_dup_rc = prev_wk_rc if swap_to_black else prev_bk_rc

        best_swap: tuple[tuple[int, int, int, float, float], tuple[int, int]] | None = None
        for r, c in dup_positions:
            cand = [row[:] for row in grid_mut]
            cand[r][c] = miss_sym
            t_rank = (
                _transition_match_rank(prev_board, prev_grid, white_at_bottom, cand, allow_2ply=True)
                if (prev_board is not None and prev_grid is not None and white_at_bottom is not None)
                else 0
            )
            p_miss = float(probs[r, c, miss_idx]) if probs is not None else 0.0
            allowed = (
                (prev_miss_rc == (r, c))
                or (t_rank > 0)
                or (probs is not None and (conf_mut[r][c] < 0.96 or p_miss >= 0.01))
            )
            if not allowed:
                continue
            if t_rank == 0 and not _is_legal_chess_grid(cand, white_at_bottom):
                continue
            key = (
                t_rank,
                1 if prev_miss_rc == (r, c) else 0,
                1 if prev_dup_rc != (r, c) else 0,
                p_miss,
                1.0 - conf_mut[r][c],
            )
            if best_swap is None or key > best_swap[0]:
                best_swap = (key, (r, c))
            elif key == best_swap[0]:
                # Two equally likely color swaps cannot be resolved by row order.
                return classification
        if best_swap is not None:
            sr, sc = best_swap[1]
            grid_mut[sr][sc] = miss_sym
            conf_mut[sr][sc] = max(0.70 if best_swap[0][0] > 0 else 0.66, conf_mut[sr][sc])
            return _build_repaired_classification(classification, grid_mut, conf_mut)

    # Stage 2b: General duplicate King demotion (requires full softmax probabilities)
    if probs is not None and (len(wk_pos) == 2 or len(bk_pos) == 2):
        def _best_alt(rc: tuple[int, int], k_idx_v: int) -> tuple[int, float]:
            r_v, c_v = rc
            b_idx = -1
            b_p = -1.0
            for idx_v in range(13):
                if idx_v == k_idx_v:
                    continue
                if r_v in (0, 7) and CLASS_SYMBOLS[idx_v] in ("P", "p"):
                    continue
                pv_v = float(probs[r_v, c_v, idx_v])
                if pv_v > b_p:
                    b_p = pv_v
                    b_idx = idx_v
            return b_idx, b_p

        for k_sym, k_idx, pos_list, other_list, prev_k_rc in (
            ("K", _WHITE_KING_IDX, wk_pos, bk_pos, prev_wk_rc),
            ("k", _BLACK_KING_IDX, bk_pos, wk_pos, prev_bk_rc),
        ):
            if len(pos_list) != 2:
                continue
            other_rc = other_list[0] if len(other_list) == 1 else None
            p0, p1 = pos_list[0], pos_list[1]
            adj0 = other_rc is not None and max(abs(p0[0] - other_rc[0]), abs(p0[1] - other_rc[1])) <= 1
            adj1 = other_rc is not None and max(abs(p1[0] - other_rc[0]), abs(p1[1] - other_rc[1])) <= 1
            impostor: tuple[int, int] | None = None
            forced_alt: tuple[int, float] | None = None

            if adj0 and not adj1:
                impostor = p0
            elif adj1 and not adj0:
                impostor = p1
            elif prev_k_rc in (p0, p1) and prev_grid is not None:
                old_rc = prev_k_rc
                new_rc = p1 if prev_k_rc == p0 else p0
                p_k_old = float(probs[old_rc[0], old_rc[1], k_idx])
                p_k_new = float(probs[new_rc[0], new_rc[1], k_idx])
                p_empty_old = float(probs[old_rc[0], old_rc[1], 0])
                is_reachable_move = new_rc in _reachable_king_squares(old_rc[0], old_rc[1])

                # Check if the King actually MOVED old_rc -> new_rc while old_rc kept a residual ghost 'K'!
                moved_rank = 0
                if (
                    is_reachable_move
                    and prev_board is not None
                    and white_at_bottom is not None
                    and p_k_new >= 0.50
                    and (p_empty_old >= 0.08 or p_k_new > p_k_old + 0.05)
                ):
                    cand_m = [row[:] for row in grid_mut]
                    cand_m[old_rc[0]][old_rc[1]] = "."
                    moved_rank = _transition_match_rank(prev_board, prev_grid, white_at_bottom, cand_m, allow_2ply=True)

                if moved_rank > 0:
                    impostor = old_rc
                    forced_alt = (0, max(0.60, p_empty_old))
                else:
                    # Only demote `new_rc` as impostor if we aren't erasing a newly-moved confident King!
                    alt_idx, alt_p = _best_alt(new_rc, k_idx)
                    would_erase_new_king = (
                        is_reachable_move
                        and prev_grid[new_rc[0]][new_rc[1]] == "."
                        and alt_idx == 0
                        and p_k_new >= 0.50
                    )
                    if not would_erase_new_king:
                        impostor = new_rc
            else:
                score0, score1 = (float(probs[r, c, k_idx]) for r, c in pos_list)
                if score0 != score1:
                    impostor = p0 if score0 < score1 else p1

            if impostor is None:
                continue
            ir, ic = impostor
            if forced_alt is not None:
                grid_mut[ir][ic] = CLASS_SYMBOLS[forced_alt[0]]
                conf_mut[ir][ic] = forced_alt[1]
                changed = True
                continue

            adj_imp = other_rc is not None and max(abs(ir - other_rc[0]), abs(ic - other_rc[1])) <= 1
            prev_diff = prev_grid is not None and prev_grid[ir][ic] != k_sym and (ir, ic) != prev_k_rc
            if not (conf_mut[ir][ic] < 0.88 or adj_imp or prev_diff):
                continue
            best_alt_idx, best_alt_p = _best_alt((ir, ic), k_idx)
            if best_alt_idx >= 0 and best_alt_p >= 0.12:
                grid_mut[ir][ic] = CLASS_SYMBOLS[best_alt_idx]
                conf_mut[ir][ic] = max(0.60, best_alt_p)
                changed = True

        if changed and _is_legal_chess_grid(grid_mut, white_at_bottom):
            return _build_repaired_classification(classification, grid_mut, conf_mut)

    # Stage 3: Missing King repair (supports 1 or both Kings wearing cosmetic hats)
    wk_pos, bk_pos = _find_king_positions(grid_mut)
    if len(wk_pos) > 1 or len(bk_pos) > 1:
        return classification
    missing_syms: list[str] = []
    if len(wk_pos) == 0:
        missing_syms.append("K")
    if len(bk_pos) == 0:
        missing_syms.append("k")
    if not missing_syms:
        return classification

    # Stage 3a: Temporal continuity from committed position
    if prev_grid is not None:
        if len(missing_syms) == 1:
            msym = missing_syms[0]
            other_rc = bk_pos[0] if msym == "K" else wk_pos[0]
            prev_k_rc = prev_wk_rc if msym == "K" else prev_bk_rc
            if prev_k_rc is not None:
                t_cands = _temporal_king_candidates(
                    grid_mut, conf_mut, probs, prev_grid, msym, prev_k_rc, other_rc
                )
                best_t: tuple[tuple[int, int, float, float], int, int, tuple[int, int] | None] | None = None
                for r, c, p_k in t_cands:
                    cand = [row[:] for row in grid_mut]
                    cand[r][c] = msym
                    ghost_rc: tuple[int, int] | None = None
                    if (
                        r >= 1
                        and probs is not None
                        and cand[r - 1][c] != "."
                        and prev_grid[r - 1][c] == "."
                        and conf_mut[r - 1][c] < 0.78
                        and float(probs[r - 1, c, 0]) >= 0.20
                    ):
                        ghost_rc = (r - 1, c)

                    if prev_board is not None and white_at_bottom is not None:
                        rank = _transition_match_rank(prev_board, prev_grid, white_at_bottom, cand, allow_2ply=True)
                        used_ghost: tuple[int, int] | None = None
                        if rank == 0 and ghost_rc is not None:
                            cand_g = [row[:] for row in cand]
                            cand_g[ghost_rc[0]][ghost_rc[1]] = "."
                            rank = _transition_match_rank(
                                prev_board, prev_grid, white_at_bottom, cand_g, allow_2ply=True
                            )
                            if rank > 0:
                                used_ghost = ghost_rc
                        if rank > 0:
                            key = (rank, 1 if used_ghost is None else 0, p_k, 1.0 - conf_mut[r][c])
                            if best_t is None or key > best_t[0]:
                                best_t = (key, r, c, used_ghost)
                    else:
                        # Standalone prev_grid mode without prev_board: require stayed or vacated-prev
                        stayed = (r, c) == prev_k_rc
                        if not stayed and grid_mut[prev_k_rc[0]][prev_k_rc[1]] != ".":
                            continue
                        ok_leg = _is_legal_chess_grid(cand, white_at_bottom)
                        used_ghost = None
                        if not ok_leg and ghost_rc is not None:
                            cand_g = [row[:] for row in cand]
                            cand_g[ghost_rc[0]][ghost_rc[1]] = "."
                            if _is_legal_chess_grid(cand_g, white_at_bottom):
                                ok_leg = True
                                used_ghost = ghost_rc
                        if ok_leg:
                            key = (2 if stayed else 1, 1 if used_ghost is None else 0, p_k, 1.0 - conf_mut[r][c])
                            if best_t is None or key > best_t[0]:
                                best_t = (key, r, c, used_ghost)

                if best_t is not None:
                    _, rr, rc, used_ghost = best_t
                    grid_mut[rr][rc] = msym
                    conf_mut[rr][rc] = max(0.70, conf_mut[rr][rc])
                    if used_ghost is not None and probs is not None:
                        gr, gc = used_ghost
                        grid_mut[gr][gc] = "."
                        conf_mut[gr][gc] = max(0.65, float(probs[gr, gc, 0]))
                    return _build_repaired_classification(classification, grid_mut, conf_mut)

        elif len(missing_syms) == 2 and prev_wk_rc is not None and prev_bk_rc is not None:
            w_t = _temporal_king_candidates(grid_mut, conf_mut, probs, prev_grid, "K", prev_wk_rc, None)
            b_t = _temporal_king_candidates(grid_mut, conf_mut, probs, prev_grid, "k", prev_bk_rc, None)
            best_pair_t: tuple[tuple[int, float, float], int, int, int, int] | None = None
            for wr, wc, wpk in w_t:
                for br, bc, bpk in b_t:
                    if max(abs(wr - br), abs(wc - bc)) <= 1:
                        continue
                    cand = [row[:] for row in grid_mut]
                    cand[wr][wc] = "K"
                    cand[br][bc] = "k"
                    if prev_board is not None and white_at_bottom is not None:
                        rank = _transition_match_rank(prev_board, prev_grid, white_at_bottom, cand, allow_2ply=True)
                    else:
                        rank = 1 if _is_legal_chess_grid(cand, white_at_bottom) else 0
                    if rank > 0:
                        key = (rank, wpk + bpk, 2.0 - conf_mut[wr][wc] - conf_mut[br][bc])
                        if best_pair_t is None or key > best_pair_t[0]:
                            best_pair_t = (key, wr, wc, br, bc)
            if best_pair_t is not None:
                _, wr, wc, br, bc = best_pair_t
                grid_mut[wr][wc] = "K"
                grid_mut[br][bc] = "k"
                conf_mut[wr][wc] = max(0.70, conf_mut[wr][wc])
                conf_mut[br][bc] = max(0.70, conf_mut[br][bc])
                return _build_repaired_classification(classification, grid_mut, conf_mut)

    # Stage 3b: Cold-start probabilistic repair (requires full 13-class softmax probabilities)
    if probs is None:
        return classification
    if classification.mean_confidence < 0.70:
        return classification
    low_conf_count = sum(1 for r in range(8) for c in range(8) if conf_mut[r][c] < 0.65)
    if low_conf_count > (4 if len(missing_syms) == 1 else 6):
        return classification

    if len(missing_syms) == 1:
        msym = missing_syms[0]
        other_rc = bk_pos[0] if msym == "K" else wk_pos[0]
        prev_k_rc = prev_wk_rc if msym == "K" else prev_bk_rc
        cands = _cold_start_king_candidates(grid_mut, conf_mut, probs, msym, other_rc, prev_k_rc, prev_grid)
        if len(cands) > 1 and cands[0][0] == cands[1][0]:
            return classification
        for _score, r, c in cands[:6]:
            cand = [row[:] for row in grid_mut]
            cand[r][c] = msym
            if _is_legal_chess_grid(cand, white_at_bottom):
                grid_mut[r][c] = msym
                conf_mut[r][c] = max(0.66, conf_mut[r][c])
                return _build_repaired_classification(classification, grid_mut, conf_mut)
            if r >= 1 and cand[r - 1][c] != ".":
                is_br_pawn = r == 1 and cand[0][c] in ("P", "p")
                if (is_br_pawn and conf_mut[0][c] < 0.85 and float(probs[0, c, 0]) >= 0.15) or (
                    conf_mut[r - 1][c] < 0.78 and float(probs[r - 1, c, 0]) >= 0.20
                ):
                    cand[r - 1][c] = "."
                    if _is_legal_chess_grid(cand, white_at_bottom):
                        grid_mut[r][c] = msym
                        conf_mut[r][c] = max(0.66, conf_mut[r][c])
                        grid_mut[r - 1][c] = "."
                        conf_mut[r - 1][c] = max(0.65, float(probs[r - 1, c, 0]))
                        return _build_repaired_classification(classification, grid_mut, conf_mut)
    else:
        w_cands = _cold_start_king_candidates(grid_mut, conf_mut, probs, "K", None, prev_wk_rc, prev_grid)[:4]
        b_cands = _cold_start_king_candidates(grid_mut, conf_mut, probs, "k", None, prev_bk_rc, prev_grid)[:4]
        pairs: list[tuple[float, int, int, int, int]] = []
        for sw, wr, wc in w_cands:
            for sb, br, bc in b_cands:
                if max(abs(wr - br), abs(wc - bc)) <= 1:
                    continue
                pairs.append((sw + sb, wr, wc, br, bc))
        pairs.sort(key=lambda item: item[0], reverse=True)
        if len(pairs) > 1 and pairs[0][0] == pairs[1][0]:
            return classification
        for _tot, wr, wc, br, bc in pairs:
            cand = [row[:] for row in grid_mut]
            cand[wr][wc] = "K"
            cand[br][bc] = "k"
            if _is_legal_chess_grid(cand, white_at_bottom):
                grid_mut[wr][wc] = "K"
                grid_mut[br][bc] = "k"
                conf_mut[wr][wc] = max(0.66, conf_mut[wr][wc])
                conf_mut[br][bc] = max(0.66, conf_mut[br][bc])
                return _build_repaired_classification(classification, grid_mut, conf_mut)

    return classification


class StateTracker:
    """Stateful chess position tracker with debouncing, legality checks, and move tracking."""

    def __init__(
        self,
        orientation_mode: OrientationMode = "auto",
        turn_mode: TurnMode = "auto",
        stability_frames: int = 2,
        min_confidence: float = 0.45,
        ignore_mouse_cursor: bool = True,
    ) -> None:
        self.orientation_mode: OrientationMode = orientation_mode
        self.turn_mode: TurnMode = turn_mode
        self.stability_frames: int = max(1, int(stability_frames))
        self.min_confidence: float = float(min_confidence)
        self.ignore_mouse_cursor: bool = bool(ignore_mouse_cursor)

        self._locked_white_at_bottom: bool | None = None
        self._committed_board: chess.Board | None = None
        self._committed_state: RecognizedState | None = None
        self._history: list[chess.Board] = []
        self._turn_confirmed_by_move: bool = False
        self._turn_confirmed_by_chess: bool = False
        self._before_manual: tuple[chess.Board, bool] | None = None

        # Soft-suspended board memory preserved across temporary board loss (Alt-Tab / tab switch)
        self._suspended_board: chess.Board | None = None
        self._suspended_state: RecognizedState | None = None
        self._suspended_history: list[chess.Board] = []
        self._suspended_white_at_bottom: bool | None = None
        self._suspended_turn_confirmed: bool = False
        self._suspended_chess_confirmed: bool = False
        self._suspended_at: float = 0.0

        self._pending_sig: str | None = None
        self._pending_count: int = 0
        self._pending_started_at: float = 0.0

    @property
    def current_state(self) -> RecognizedState | None:
        return self._committed_state

    @property
    def is_turn_confirmed(self) -> bool:
        return self._turn_confirmed_by_move

    def _has_active_suspended(self) -> bool:
        return (
            self._suspended_board is not None
            and self._suspended_state is not None
            and self._suspended_white_at_bottom is not None
            and (time.perf_counter() - self._suspended_at) <= 900.0
        )

    def _clear_suspended(self) -> None:
        self._suspended_board = None
        self._suspended_state = None
        self._suspended_history.clear()
        self._suspended_white_at_bottom = None
        self._suspended_turn_confirmed = False
        self._suspended_chess_confirmed = False
        self._suspended_at = 0.0

    def repair_classification(self, classification: PieceClassification) -> PieceClassification:
        """Repair cosmetic-King CNN anomalies (hats/crowns/spillover) using committed or suspended history."""
        prev_grid = self._committed_state.grid if self._committed_state is not None else None
        prev_board = self._committed_board
        white_hint: bool | None = None
        if self._committed_state is not None:
            white_hint = self._committed_state.white_at_bottom
        elif self.orientation_mode == "white":
            white_hint = True
        elif self.orientation_mode == "black":
            white_hint = False
        elif self._locked_white_at_bottom is not None:
            white_hint = self._locked_white_at_bottom

        if prev_board is None and self._has_active_suspended():
            susp_wab = self._suspended_white_at_bottom
            if white_hint is None or white_hint == susp_wab:
                prev_board = self._suspended_board
                prev_grid = self._suspended_state.grid if self._suspended_state is not None else None
                if white_hint is None:
                    white_hint = susp_wab

        return repair_king_anomalies(
            classification,
            prev_grid=prev_grid,
            prev_board=prev_board,
            white_at_bottom=white_hint,
        )

    def is_expected_incremental_grid(self, grid: Sequence[Sequence[str]]) -> bool:
        """Check without mutating state whether `grid` is unchanged, starting position,
        or a legal 1..4-ply continuation from the currently committed board."""
        if self._committed_board is None or self._committed_state is None:
            return False
        if not validate_raw_grid(grid)[0]:
            return False
        if tuple(tuple(r) for r in grid) == self._committed_state.grid:
            return True
        placement = grid_to_placement_fen(grid, self._committed_state.white_at_bottom)
        if placement == START_PLACEMENT:
            return True
        if _find_1ply_transition(self._committed_board, placement) is not None:
            return True
        flipped = self._committed_board.copy(stack=False)
        flipped.turn = not self._committed_board.turn
        flipped.ep_square = None
        if flipped.is_valid() and _find_1ply_transition(flipped, placement) is not None:
            return True
        if _find_2ply_transition(self._committed_board, placement) is not None:
            return True
        if _find_3ply_transition(self._committed_board, placement) is not None:
            return True
        if _find_4ply_transition(self._committed_board, placement) is not None:
            return True
        return False

    def is_expected_1ply_grid(self, grid: Sequence[Sequence[str]]) -> bool:
        """Check strictly whether `grid` is a legal 1-ply move for the CURRENT expected side-to-move.

        Used during `settle_mode` (when overlay-touched squares are frozen) so an out-of-order 2nd-ply
        opponent move on untouched squares can NEVER commit ahead of the 1st-ply move hidden under the
        overlay (which would commit Ply 2 then Ply 1 and invert turn!).
        """
        if self._committed_board is None or self._committed_state is None:
            return False
        if not validate_raw_grid(grid)[0]:
            return False
        if tuple(tuple(r) for r in grid) == self._committed_state.grid:
            return False
        placement = grid_to_placement_fen(grid, self._committed_state.white_at_bottom)
        return _find_1ply_transition(self._committed_board, placement) is not None

    def is_queued_premove_grid(
        self,
        grid: Sequence[Sequence[str]],
        premove_squares: Sequence[tuple[int, int]] = (),
        highlighted_squares: Sequence[tuple[int, int]] = (),
    ) -> bool:
        """Non-mutating check for whether `grid` represents an unexecuted queued visual premove
        (either red-highlighted Chess.com premove squares OR a stale-highlight wrong-turn preview)."""
        prev_b = self._committed_board
        prev_st = self._committed_state
        if prev_b is None or prev_st is None or not _is_8x8(grid):
            return False
        prev_grid = prev_st.grid
        changed_rc = {
            (r, c)
            for r in range(8)
            for c in range(8)
            if grid[r][c] != prev_grid[r][c]
        }
        if not changed_rc:
            return False

        wab = prev_st.white_at_bottom
        raw_placement = grid_to_placement_fen(grid, wab)
        if validate_raw_grid(grid)[0] and _find_1ply_transition(prev_b, raw_placement) is not None:
            return False

        if len(premove_squares) >= 2:
            pm_set = set(premove_squares)
            if changed_rc.issubset(pm_set):
                return True
            if validate_raw_grid(grid)[0]:
                flipped = prev_b.copy(stack=False)
                flipped.turn = not prev_b.turn
                flipped.ep_square = None
                if flipped.is_valid():
                    res_cast = _find_1ply_transition(flipped, raw_placement)
                    if res_cast is not None and flipped.is_castling(res_cast[1]):
                        k_from_rc = chess_square_to_grid(res_cast[1].from_square, wab)
                        k_to_rc = chess_square_to_grid(res_cast[1].to_square, wab)
                        if k_from_rc in pm_set or k_to_rc in pm_set:
                            return True

        # Non-red / custom-theme queued premove: chess-confirmed board whose 2-square last-move
        # highlight has NOT moved since the committed state while <=4 other squares changed illegally.
        if (
            self._turn_confirmed_by_chess
            and 1 <= len(changed_rc) <= 4
            and len(highlighted_squares) == 2
            and len(prev_st.highlighted_squares) == 2
            and frozenset(highlighted_squares[:2]) == frozenset(prev_st.highlighted_squares[:2])
        ):
            if not validate_raw_grid(grid)[0]:
                return False
            if prev_st.last_move_uci and len(prev_st.last_move_uci) == 5 and len(self._history) >= 2:
                revised = _find_1ply_transition(self._history[-2], raw_placement)
                if (revised and revised[1].uci()[:4] == prev_st.last_move_uci[:4]
                        and _move_matches_highlights(revised[1], highlighted_squares, wab)):
                    return False
            if _find_2ply_transition(prev_b, raw_placement) is not None:
                return False
            if _find_3ply_transition(prev_b, raw_placement) is not None:
                return False
            return True
        return False

    def confirm_visible_turn(self) -> RecognizedState | None:
        """Use an exact last-move pair even if it agrees with an earlier guess."""
        state = self._committed_state
        if not state or self.turn_mode != "auto" or self.is_turn_confirmed:
            return None
        if len(state.highlighted_squares) != 2:
            return None
        return self.heal_turn_from_highlight(state.grid, state.highlighted_squares)

    def confirm_legal_sequence(self, board: chess.Board) -> RecognizedState:
        """Restore turn and move rights only for an exact observed legal continuation."""
        state = self._committed_state
        if (not state or not board.is_valid()
                or grid_to_placement_fen(state.grid, state.white_at_bottom) != board.board_fen()):
            raise ValueError("Position changed during turn check")
        king = board.king(board.turn) if board.is_check() else None
        self._committed_state = replace(
            state, fen=board.fen(), turn="w" if board.turn else "b",
            in_check_square=chess_square_to_grid(king, state.white_at_bottom) if king is not None else None,
            status_note="Turn verified by legal move sequence", turn_confirmed=True,
        )
        self._committed_board = board.copy(stack=False)
        self._turn_confirmed_by_move = self._turn_confirmed_by_chess = True
        if self._history and self._history[-1].board_fen() == board.board_fen():
            self._history[-1] = board.copy(stack=False)
        return self._committed_state

    def heal_turn_from_highlight(
        self,
        grid: Sequence[Sequence[str]],
        highlighted_squares: Sequence[tuple[int, int]],
        premove_squares: Sequence[tuple[int, int]] = (),
        allow_override_confirmed: bool = False,
        classification: PieceClassification | None = None,
    ) -> RecognizedState | None:
        """Confirm or correct the side to move using highlights on the same committed position.

        Preserves exact castling rights, keeps `_history` consistent, never fires on the starting
        position or while premoves are active, and requires an exact 2-square highlight pair when
        overriding an already-confirmed turn.
        """
        if (
            self.turn_mode != "auto"
            or self._committed_board is None
            or self._committed_state is None
            or premove_squares
            or not highlighted_squares
        ):
            return None
        if self._committed_board.board_fen() == START_PLACEMENT:
            return None
        if tuple(tuple(r) for r in grid) != self._committed_state.grid:
            return None

        was_confirmed = self._turn_confirmed_by_move
        if was_confirmed:
            if not allow_override_confirmed:
                return None
            if len(highlighted_squares) != 2:
                return None

        hl_heal = _infer_turn_from_highlights(
            grid,
            highlighted_squares,
            white_at_bottom=self._committed_state.white_at_bottom,
        )
        if hl_heal is None or (
            hl_heal == self._committed_state.turn and (was_confirmed or len(highlighted_squares) != 2)
        ):
            return None

        cand = self._committed_board.copy(stack=False)
        if cand.turn != (hl_heal == "w"):
            cand.turn = not cand.turn
            cand.ep_square = None
        _restore_double_push_ep(cand, highlighted_squares, self._committed_state.white_at_bottom)
        if not cand.is_valid():
            return None

        in_check_sq = None
        if cand.is_check():
            ksq = cand.king(cand.turn)
            if ksq is not None:
                in_check_sq = chess_square_to_grid(ksq, self._committed_state.white_at_bottom)

        confidences = classification.confidences if classification is not None else self._committed_state.confidences
        mean_conf = (
            classification.mean_confidence if classification is not None else self._committed_state.mean_confidence
        )
        min_conf = (
            classification.min_confidence if classification is not None else self._committed_state.min_confidence
        )
        turn_name = "White" if hl_heal == "w" else "Black"
        note = (
            f"Turn synced from highlight ({turn_name})"
            if was_confirmed
            else f"Turn confirmed from highlight ({turn_name})"
        )
        healed = RecognizedState(
            fen=cand.fen(),
            grid=self._committed_state.grid,
            confidences=confidences,
            mean_confidence=mean_conf,
            min_confidence=min_conf,
            white_at_bottom=self._committed_state.white_at_bottom,
            turn=hl_heal,
            highlighted_squares=tuple(highlighted_squares),
            last_move_uci=self._committed_state.last_move_uci,
            in_check_square=in_check_sq,
            is_valid=True,
            status_note=note,
        )
        self._committed_board = cand
        self._committed_state = healed
        self._turn_confirmed_by_move = True
        self._turn_confirmed_by_chess = False
        if self._history and self._history[-1].board_fen() == cand.board_fen():
            self._history[-1] = cand.copy(stack=False)
        return healed

    def suspend_board_lock(self) -> None:
        """Temporarily suspend tracking when the board leaves screen (Alt-Tab / tab switch),
        preserving committed game state & history so returning tracks moves played while away."""
        if self._committed_board is not None and self._committed_state is not None:
            self._suspended_board = self._committed_board.copy(stack=False)
            self._suspended_state = self._committed_state
            self._suspended_history = [b.copy(stack=False) for b in self._history]
            self._suspended_white_at_bottom = self._committed_state.white_at_bottom
            self._suspended_turn_confirmed = self._turn_confirmed_by_move
            self._suspended_chess_confirmed = self._turn_confirmed_by_chess
            self._suspended_at = time.perf_counter()
        self._locked_white_at_bottom = None
        self._committed_board = None
        self._committed_state = None
        self._history.clear()
        self._turn_confirmed_by_move = False
        self._turn_confirmed_by_chess = False
        self._pending_sig = None
        self._pending_count = 0
        self._pending_started_at = 0.0

    def reset(self) -> None:
        self._clear_suspended()
        self._before_manual = None
        self._locked_white_at_bottom = None
        self._committed_board = None
        self._committed_state = None
        self._history.clear()
        self._turn_confirmed_by_move = False
        self._turn_confirmed_by_chess = False
        self._pending_sig = None
        self._pending_count = 0
        self._pending_started_at = 0.0

    def configure(
        self,
        orientation_mode: OrientationMode | None = None,
        turn_mode: TurnMode | None = None,
        stability_frames: int | None = None,
        min_confidence: float | None = None,
        ignore_mouse_cursor: bool | None = None,
    ) -> tuple[RecognizedState | None, bool]:
        """Update tracking preferences. Returns (updated_state, state_changed).

        Preserves castling rights when only `turn_mode` changes and keeps previous committed
        board intact if a recomputation is invalid.
        """
        ori_changed = False
        turn_changed = False

        if orientation_mode is not None and orientation_mode != self.orientation_mode:
            self.orientation_mode = orientation_mode
            self._clear_suspended()
            if orientation_mode == "white":
                self._locked_white_at_bottom = True
            elif orientation_mode == "black":
                self._locked_white_at_bottom = False
            else:
                self._locked_white_at_bottom = None
            ori_changed = True

        if turn_mode is not None and turn_mode != self.turn_mode:
            if self.turn_mode == "auto" and self._turn_confirmed_by_move and self._committed_board is not None:
                # A turn-only override must be reversible even when the last
                # move's highlights lagged behind the observed legal move.
                self._before_manual = (self._committed_board.copy(stack=False), self._turn_confirmed_by_chess)
            self.turn_mode = turn_mode
            turn_changed = True

        if stability_frames is not None:
            self.stability_frames = max(1, int(stability_frames))
        if min_confidence is not None:
            self.min_confidence = float(min_confidence)
        if ignore_mouse_cursor is not None:
            self.ignore_mouse_cursor = bool(ignore_mouse_cursor)

        if not (ori_changed or turn_changed) or self._committed_state is None:
            return self._committed_state, False

        prev_state = self._committed_state
        prev_board = self._committed_board

        # Switching between auto and the already visible side does not rotate
        # the board. Rebuilding from pieces would discard rights and clocks.
        if ori_changed and self._resolve_orientation(prev_state.grid) == prev_state.white_at_bottom:
            ori_changed = False
            self._locked_white_at_bottom = prev_state.white_at_bottom
            if not turn_changed:
                return prev_state, False

        # Fast-path when only turn_mode changed (including switching back to 'auto'):
        # preserve exact castling rights & clocks from _committed_board!
        if turn_changed and not ori_changed and prev_board is not None:
            cand = prev_board.copy(stack=False)
            confirmed = chess_confirmed = True
            highlights = prev_state.highlighted_squares
            if self.turn_mode in ("w", "b"):
                desired_white = self.turn_mode == "w"
                note_turn = f"Turn: {'White' if desired_white else 'Black'} (manual)"
            elif self._before_manual is not None and _same_pieces(self._before_manual[0], prev_board):
                cand, chess_confirmed = self._before_manual
                self._before_manual = None
                desired_white = cand.turn
                highlights = ()
                note_turn = "Turn: Auto"
            else:
                # Re-infer turn cleanly for auto mode without discarding castling history
                cand_w = prev_board.copy(stack=False)
                cand_w.turn = chess.WHITE
                cand_w.ep_square = prev_board.ep_square if prev_board.turn == chess.WHITE else None
                cand_b = prev_board.copy(stack=False)
                cand_b.turn = chess.BLACK
                cand_b.ep_square = prev_board.ep_square if prev_board.turn == chess.BLACK else None
                valid_w = cand_w.is_valid()
                valid_b = cand_b.is_valid()
                hl_t = _infer_turn_from_highlights(
                    prev_state.grid, prev_state.highlighted_squares, white_at_bottom=prev_state.white_at_bottom
                )
                if valid_w and not valid_b:
                    desired_white = True
                elif valid_b and not valid_w:
                    desired_white = False
                elif prev_board.board_fen() == START_PLACEMENT:
                    desired_white = True
                elif hl_t is not None:
                    desired_white = hl_t == "w"
                    chess_confirmed = False
                elif prev_state.last_move_uci:
                    # The mover's piece remains at its destination after a
                    # manual turn override, even when no highlight was visible.
                    move = chess.Move.from_uci(prev_state.last_move_uci)
                    mover = prev_board.color_at(move.to_square)
                    desired_white = not mover if mover is not None else prev_board.turn
                    confirmed = chess_confirmed = mover is not None
                    highlights = uci_to_grid_coords(prev_state.last_move_uci, prev_state.white_at_bottom)
                else:
                    desired_white = prev_board.turn == chess.WHITE
                    confirmed = chess_confirmed = False
                note_turn = "Turn: Auto"

            if cand.turn != desired_white:
                cand.turn = desired_white
                cand.ep_square = None
            if self.turn_mode == "auto":
                _restore_double_push_ep(cand, highlights, prev_state.white_at_bottom)
            if cand.is_valid():
                in_check_sq = None
                if cand.is_check():
                    ksq = cand.king(cand.turn)
                    if ksq is not None:
                        in_check_sq = chess_square_to_grid(ksq, prev_state.white_at_bottom)
                turn_char: TurnColor = "w" if cand.turn == chess.WHITE else "b"
                new_state = RecognizedState(
                    fen=cand.fen(),
                    grid=prev_state.grid,
                    confidences=prev_state.confidences,
                    mean_confidence=prev_state.mean_confidence,
                    min_confidence=prev_state.min_confidence,
                    white_at_bottom=prev_state.white_at_bottom,
                    turn=turn_char,
                    highlighted_squares=prev_state.highlighted_squares,
                    last_move_uci=prev_state.last_move_uci,
                    in_check_square=in_check_sq,
                    is_valid=True,
                    status_note=note_turn,
                    turn_confirmed=confirmed,
                )
                self._committed_board = cand
                self._committed_state = new_state
                self._turn_confirmed_by_move = confirmed
                self._turn_confirmed_by_chess = chess_confirmed
                if self._history:
                    self._history[-1] = cand.copy(stack=False)
                return new_state, True
            return prev_state, False

        # Orientation changed or switched back to auto turn -> clean recompute with rollback on failure
        saved_board = self._committed_board
        saved_state = self._committed_state
        self._committed_board = None
        fake_cls = PieceClassification(
            grid=prev_state.grid,
            confidences=prev_state.confidences,
            mean_confidence=prev_state.mean_confidence,
            min_confidence=prev_state.min_confidence,
            inference_ms=0.0,
        )
        recomputed = self.update(fake_cls, prev_state.highlighted_squares, force_commit=True)
        if recomputed is None:
            self._committed_board = saved_board
            self._committed_state = saved_state
            return saved_state, False
        return recomputed, True

    def _resolve_orientation(self, grid: tuple[tuple[str, ...], ...]) -> bool:
        # Only an accepted frame may change the lock. A rejected board can have
        # a very convincing but inverted distribution of pieces.
        if self.orientation_mode == "white":
            return True
        if self.orientation_mode == "black":
            return False

        if grid == START_GRID_WHITE:
            return True
        if grid == START_GRID_BLACK:
            return False

        if self._locked_white_at_bottom is not None:
            return self._locked_white_at_bottom

        return _estimate_orientation_from_grid(grid)[0]

    def _try_strip_queued_premove(
        self,
        classification: PieceClassification,
        premove_squares: Sequence[tuple[int, int]],
        ref_board: chess.Board | None = None,
        ref_state: RecognizedState | None = None,
    ) -> tuple[bool, PieceClassification]:
        """Handle Chess.com-style queued visual premoves (where the site moves the user's piece
        onto red-highlighted premove squares BEFORE the opponent has actually moved).

        Returns `(hold_committed, adjusted_classification)`:
        - `(True, classification)` when ALL visual changes are strictly queued premove previews
          (opponent hasn't moved yet -> hold current committed state and turn untouched!).
        - `(False, reverted_classification)` when the opponent DID move (and premove #1 fired)
          while a chained premove #2 is still visibly queued in red -> revert only the still-queued
          red premove squares so the true real move(s) commit cleanly with exact turn!
        - `(False, classification)` otherwise (normal move).
        """
        prev_b = ref_board if ref_board is not None else self._committed_board
        prev_st = ref_state if ref_state is not None else self._committed_state
        if (
            prev_b is None
            or prev_st is None
            or len(premove_squares) < 2
        ):
            return False, classification

        prev_grid = prev_st.grid
        wab = prev_st.white_at_bottom
        pm_set = set(premove_squares)

        changed_rc = {
            (r, c)
            for r in range(8)
            for c in range(8)
            if classification.grid[r][c] != prev_grid[r][c]
        }
        if not changed_rc:
            return False, classification

        raw_placement = grid_to_placement_fen(classification.grid, wab)
        # Never block a genuine legal 1-ply move by the player whose turn it actually is!
        if _find_1ply_transition(prev_b, raw_placement) is not None:
            return False, classification

        # Case 1: Every changed square is inside the red queued-premove highlights (normal premove,
        # diagonal pawn-capture premove onto empty square, recapture onto own piece, or multi-premove chain).
        if changed_rc.issubset(pm_set):
            return True, classification

        # Case 1b: Castling premove where Chess.com highlights King from+to (2 red squares) while visually
        # sliding both King and Rook (4 changed squares) on the opponent's turn.
        flipped = prev_b.copy(stack=False)
        flipped.turn = not prev_b.turn
        flipped.ep_square = None
        if flipped.is_valid():
            res_cast = _find_1ply_transition(flipped, raw_placement)
            if res_cast is not None and flipped.is_castling(res_cast[1]):
                k_from_rc = chess_square_to_grid(res_cast[1].from_square, wab)
                k_to_rc = chess_square_to_grid(res_cast[1].to_square, wab)
                if k_from_rc in pm_set or k_to_rc in pm_set:
                    return True, classification

        # Case 2: Chained premove (#1 fired after opponent moved, #2 is STILL queued in red!).
        # If the raw grid is already a legal 2-ply or 3-ply continuation from prev_b, keep it as-is.
        # Do NOT check 4-ply before stripping `pm_set`: a 2-ply burst + queued premove #2 (e.g.
        # 1... e5 2. Nf3 + red Bc4) can be falsely forged in 4 plies via a split tempo (e7e6, Nf3, e6e5, Bc4).
        if (changed_rc & pm_set) and (changed_rc - pm_set):
            if _find_2ply_transition(prev_b, raw_placement) is not None:
                return False, classification
            if _find_3ply_transition(prev_b, raw_placement) is not None:
                return False, classification

            # Try reverting the still-queued red premove squares back to prev_grid
            rev_grid = [list(row) for row in classification.grid]
            rev_conf = [list(row) for row in classification.confidences]
            for r, c in pm_set:
                if 0 <= r < 8 and 0 <= c < 8:
                    rev_grid[r][c] = prev_grid[r][c]
                    rev_conf[r][c] = max(0.85, rev_conf[r][c])
            if validate_raw_grid(rev_grid)[0]:
                rev_place = grid_to_placement_fen(rev_grid, wab)
                if (
                    _transition_match_rank(prev_b, prev_grid, wab, rev_grid, allow_2ply=True) in (1, 3)
                    or _find_3ply_transition(prev_b, rev_place) is not None
                    or _find_4ply_transition(prev_b, rev_place) is not None
                ):
                    return False, _build_repaired_classification(classification, rev_grid, rev_conf)

            # Chained-from-same-square premove #2: red pair has 1 empty (from) + 1 piece (to) that moved
            # off the square where premove #1 just landed -> slide that piece back to the empty red square.
            if len(pm_set) == 2:
                sq_a, sq_b = tuple(pm_set)
                pa = classification.grid[sq_a[0]][sq_a[1]]
                pb = classification.grid[sq_b[0]][sq_b[1]]
                opp_pieces = BLACK_PIECES if prev_b.turn == chess.WHITE else WHITE_PIECES
                if (pa == "." and pb in opp_pieces) or (pb == "." and pa in opp_pieces):
                    empty_rc, piece_rc, piece_sym = (sq_a, sq_b, pb) if pa == "." else (sq_b, sq_a, pa)
                    rev2_grid = [list(row) for row in classification.grid]
                    rev2_conf = [list(row) for row in classification.confidences]
                    rev2_grid[empty_rc[0]][empty_rc[1]] = piece_sym
                    rev2_grid[piece_rc[0]][piece_rc[1]] = prev_grid[piece_rc[0]][piece_rc[1]]
                    rev2_conf[empty_rc[0]][empty_rc[1]] = max(0.85, rev2_conf[empty_rc[0]][empty_rc[1]])
                    rev2_conf[piece_rc[0]][piece_rc[1]] = max(0.85, rev2_conf[piece_rc[0]][piece_rc[1]])
                    if (
                        validate_raw_grid(rev2_grid)[0]
                        and _transition_match_rank(prev_b, prev_grid, wab, rev2_grid, allow_2ply=True) in (1, 3)
                    ):
                        return False, _build_repaired_classification(classification, rev2_grid, rev2_conf)

                    # Chained recapture premove #2: premove #2 visually overwrote the opponent piece that
                    # JUST landed on `piece_rc` (vacating an opponent square in `changed_rc - pm_set`)!
                    mover_pieces = WHITE_PIECES if prev_b.turn == chess.WHITE else BLACK_PIECES
                    vanished_mover_syms = {
                        prev_grid[vr][vc]
                        for vr, vc in (changed_rc - pm_set)
                        if prev_grid[vr][vc] in mover_pieces and classification.grid[vr][vc] == "."
                    }
                    for v_sym in vanished_mover_syms:
                        rev3_grid = [row[:] for row in rev2_grid]
                        rev3_grid[piece_rc[0]][piece_rc[1]] = v_sym
                        if (
                            validate_raw_grid(rev3_grid)[0]
                            and _transition_match_rank(prev_b, prev_grid, wab, rev3_grid, allow_2ply=True) in (1, 3)
                        ):
                            return False, _build_repaired_classification(classification, rev3_grid, rev2_conf)

        return False, classification

    def update(
        self,
        classification: PieceClassification,
        highlighted_squares: Sequence[tuple[int, int]] = (),
        force_commit: bool = False,
        premove_squares: Sequence[tuple[int, int]] = (),
    ) -> RecognizedState | None:
        """Process a newly classified frame. Returns updated RecognizedState when committed,
        or None if rejected / still debouncing.
        """
        if (not self.min_confidence <= classification.mean_confidence <= 1.0
                or not 0.0 <= classification.min_confidence <= 1.0
                or not _is_8x8(classification.grid)
                or not _is_8x8(classification.confidences)):
            self._pending_sig = None
            self._pending_count = 0
            return None

        classification = self.repair_classification(classification)

        ok, _reason = validate_raw_grid(classification.grid)
        if not ok:
            self._pending_sig = None
            self._pending_count = 0
            return None

        # Intercept Chess.com-style queued visual premoves BEFORE debouncing/committing so a premove
        # previewed on the opponent's turn never corrupts the board or inverts turn!
        if not force_commit and premove_squares:
            pm_ref_board = self._committed_board
            pm_ref_state = self._committed_state
            resuming_pm = False
            if pm_ref_board is None and self._has_active_suspended():
                susp_wab = self._suspended_white_at_bottom
                if self.orientation_mode == "auto" or (
                    (self.orientation_mode == "white" and susp_wab is True)
                    or (self.orientation_mode == "black" and susp_wab is False)
                ):
                    pm_ref_board = self._suspended_board
                    pm_ref_state = self._suspended_state
                    resuming_pm = True
            if pm_ref_board is not None and pm_ref_state is not None:
                hold_premove, adjusted_cls = self._try_strip_queued_premove(
                    classification, premove_squares, ref_board=pm_ref_board, ref_state=pm_ref_state
                )
                if hold_premove:
                    self._pending_sig = None
                    self._pending_count = 0
                    if resuming_pm:
                        self._committed_board = pm_ref_board.copy(stack=False)
                        self._committed_state = pm_ref_state
                        self._history = [b.copy(stack=False) for b in self._suspended_history]
                        self._locked_white_at_bottom = pm_ref_state.white_at_bottom
                        self._turn_confirmed_by_move = self._suspended_turn_confirmed
                        self._turn_confirmed_by_chess = self._suspended_chess_confirmed
                        self._clear_suspended()
                        return self._committed_state
                    return self._committed_state
                if adjusted_cls is not classification:
                    classification = adjusted_cls
                    pm_set = set(premove_squares)
                    highlighted_squares = tuple(sq for sq in highlighted_squares if sq not in pm_set)

        sig = classification.placement_signature()

        if (
            not force_commit
            and self._committed_state is not None
            and "".join("".join(r) for r in self._committed_state.grid) == sig
        ):
            self._pending_sig = sig
            self._pending_count = self.stability_frames
            # Self-heal unconfirmed initial turn guess if clean last-move highlights now appear
            # (never self-heal while red premove highlights are active on the board!).
            healed = self.heal_turn_from_highlight(
                classification.grid,
                highlighted_squares,
                premove_squares=premove_squares,
                allow_override_confirmed=False,
                classification=classification,
            )
            if healed is not None:
                return healed
            return self._committed_state

        if not force_commit:
            # A low-confidence bishop/knight substitution must not count
            # toward the three consecutive confident readings required below.
            if (self._committed_state is not None and self._turn_confirmed_by_chess
                    and classification.min_confidence < 0.90 and not premove_squares
                    and len(highlighted_squares) == 2
                    and set(highlighted_squares) == set(self._committed_state.highlighted_squares)):
                prior = self._committed_state.grid
                changed = [(r, c) for r, row in enumerate(classification.grid)
                           for c, piece in enumerate(row) if prior[r][c] != piece]
                if len(changed) == 1:
                    r, c = changed[0]
                    if (classification.confidences[r][c] < 0.90
                            and prior[r][c] + classification.grid[r][c] in ("BN", "NB", "bn", "nb")):
                        self._pending_sig = None
                        self._pending_count = 0
                        return self._committed_state
            if sig == self._pending_sig:
                self._pending_count += 1
            else:
                self._pending_sig = sig
                self._pending_count = 1
                self._pending_started_at = time.perf_counter()
            if self._pending_count < self.stability_frames:
                return None

        diff_sq = 0
        if self._committed_state is not None:
            diff_sq = sum(
                1
                for r in range(8)
                for c in range(8)
                if classification.grid[r][c] != self._committed_state.grid[r][c]
            )

        # Check if we are resuming from a temporarily suspended board lock (e.g. after Alt-Tab / tab switch)
        resuming_from_suspended = False
        susp_diff_sq = 64
        ref_board: chess.Board | None = self._committed_board
        ref_state: RecognizedState | None = self._committed_state
        ref_history: list[chess.Board] = self._history
        ref_turn_confirmed: bool = self._turn_confirmed_by_move
        ref_chess_confirmed: bool = self._turn_confirmed_by_chess

        if self._committed_board is None and self._has_active_suspended():
            susp_wab = self._suspended_white_at_bottom
            assert susp_wab is not None and self._suspended_state is not None and self._suspended_board is not None
            is_fresh_start = (
                (self.orientation_mode == "auto" and classification.grid in (START_GRID_WHITE, START_GRID_BLACK))
                or (
                    self.orientation_mode != "auto"
                    and grid_to_placement_fen(classification.grid, self.orientation_mode == "white") == START_PLACEMENT
                )
            )
            if is_fresh_start and self._suspended_board.board_fen() != START_PLACEMENT:
                self._clear_suspended()
            else:
                ori_compatible = (
                    self.orientation_mode == "auto"
                    or (self.orientation_mode == "white" and susp_wab is True)
                    or (self.orientation_mode == "black" and susp_wab is False)
                )
                susp_diff_sq = sum(
                    1
                    for r in range(8)
                    for c in range(8)
                    if classification.grid[r][c] != self._suspended_state.grid[r][c]
                )
                rotated = self.orientation_mode == "auto" and all(
                    row == other[::-1] for row, other in zip(classification.grid, reversed(self._suspended_state.grid))
                )
                if ori_compatible and (susp_diff_sq <= 12 or rotated):
                    resuming_from_suspended = True
                    ref_board = self._suspended_board
                    ref_state = self._suspended_state
                    ref_history = self._suspended_history
                    ref_turn_confirmed = self._suspended_turn_confirmed
                    ref_chess_confirmed = self._suspended_chess_confirmed

        if resuming_from_suspended and self._suspended_white_at_bottom is not None:
            white_at_bottom = self._suspended_white_at_bottom
        else:
            white_at_bottom = self._resolve_orientation(classification.grid)
        if self.orientation_mode == "auto" and ref_state is not None:
            if all(row == other[::-1] for row, other in zip(classification.grid, reversed(ref_state.grid))):
                white_at_bottom = not ref_state.white_at_bottom
            elif not force_commit and diff_sq >= 10:
                est_w, est_conf = _estimate_orientation_from_grid(classification.grid)
                if est_conf >= 0.55:
                    white_at_bottom = est_w
        placement = grid_to_placement_fen(classification.grid, white_at_bottom)

        new_board: chess.Board | None = None
        last_move_uci: str | None = None
        note = ""
        turn_confirmed = False
        chess_confirmed = False
        used_suspended_history = False
        hl_turn = _infer_turn_from_highlights(
            classification.grid, highlighted_squares, white_at_bottom=white_at_bottom
        )

        prev_hl_pair = (
            frozenset(ref_state.highlighted_squares[:2])
            if (ref_state is not None and len(ref_state.highlighted_squares) >= 2)
            else frozenset()
        )
        hl_is_stale = (
            bool(prev_hl_pair)
            and len(highlighted_squares) >= 2
            and prev_hl_pair.issubset(set(highlighted_squares))
        )
        hl_is_exact_stale_pair = (
            bool(prev_hl_pair)
            and len(highlighted_squares) == 2
            and ref_state is not None
            and len(ref_state.highlighted_squares) == 2
            and frozenset(highlighted_squares[:2]) == prev_hl_pair
        )

        # 1. Returning to the initial arrangement can be a real move, including
        # after the rooks moved and lost castling rights. Otherwise reset.
        hist_trimmed_idx: int | None = None
        if placement == START_PLACEMENT:
            returning = False
            if ref_board is not None and self.turn_mode == "auto" and not premove_squares:
                returning = ref_board.board_fen() == placement or _find_1ply_transition(ref_board, placement) is not None
                if not returning and len(highlighted_squares) == 2:
                    pair = _find_2ply_transition(ref_board, placement, highlighted_squares, white_at_bottom)
                    returning = pair is not None and _move_matches_highlights(
                        pair[1], highlighted_squares, white_at_bottom
                    )
            if not returning:
                start_turn: TurnColor = "b" if self.turn_mode == "b" else "w"
                new_board = _build_board(placement, start_turn, castling="KQkq")
                self._history.clear()
                turn_confirmed = True
                chess_confirmed = True
                note = "Starting position"

        # 2. Try legal move transition from previously committed (or suspended pre-window-switch) board
        if new_board is None and ref_board is not None:
            prev_b = ref_board
            if prev_b.board_fen() == placement:
                new_board = prev_b.copy(stack=False)
                turn_confirmed = ref_turn_confirmed
                chess_confirmed = ref_chess_confirmed
                last_move_uci = ref_state.last_move_uci if ref_state is not None else None
                used_suspended_history = resuming_from_suspended
                if self.turn_mode in ("w", "b") or (
                    not ref_turn_confirmed and not premove_squares and hl_turn is not None
                ):
                    manual = self.turn_mode in ("w", "b")
                    desired_w = (self.turn_mode if manual else hl_turn) == "w"
                    candidate = new_board.copy(stack=False)
                    if candidate.turn != desired_w:
                        candidate.turn = desired_w
                        candidate.ep_square = None
                    if not manual:
                        _restore_double_push_ep(candidate, highlighted_squares, white_at_bottom)
                    if candidate.is_valid():
                        new_board = candidate
                        turn_confirmed = True
                        chess_confirmed = manual
                note = "Position resumed" if resuming_from_suspended else "Unchanged"
            else:
                flipped = prev_b.copy(stack=False)
                flipped.turn = not prev_b.turn
                flipped.ep_square = None
                flipped_valid = flipped.is_valid()
                prev_turn_c: TurnColor = "w" if prev_b.turn == chess.WHITE else "b"
                flip_turn_c: TurnColor = "b" if prev_turn_c == "w" else "w"

                # 2a. Standard 1-ply transition for expected turn
                res = _find_1ply_transition(prev_b, placement)
                if res is not None:
                    new_board, mv = res
                    last_move_uci = mv.uci()
                    turn_confirmed = True
                    chess_confirmed = True
                    used_suspended_history = resuming_from_suspended
                    note = f"Move tracked ({mv.uci()})"
                    # Safety net for custom non-red premove themes: if a queued premove had somehow
                    # been pre-committed earlier, when opponent plays `mv` and our premove executes,
                    # the site's last-move highlight JUMPS to a brand-new unambiguous 2-square pair
                    # different from `mv` (even on recaptures sharing `mv.to_square`) indicating the
                    # opposite turn (`hl_turn != new_turn_c`). Sync cleanly!
                    if (
                        self.turn_mode == "auto"
                        and hl_turn is not None
                        and not premove_squares
                        and len(highlighted_squares) == 2
                        and ref_state is not None
                    ):
                        new_turn_c: TurnColor = "w" if new_board.turn == chess.WHITE else "b"
                        if hl_turn != new_turn_c:
                            new_hl_pair = frozenset(highlighted_squares[:2])
                            mv_from_rc = chess_square_to_grid(mv.from_square, white_at_bottom)
                            mv_to_rc = chess_square_to_grid(mv.to_square, white_at_bottom)
                            if (
                                new_hl_pair != prev_hl_pair
                                and not (
                                    not prev_hl_pair and ref_state.last_move_uci
                                    and new_hl_pair == frozenset(uci_to_grid_coords(ref_state.last_move_uci, white_at_bottom))
                                )
                                and new_hl_pair != frozenset((mv_from_rc, mv_to_rc))
                                and mv_from_rc not in new_hl_pair
                            ):
                                synced = new_board.copy(stack=False)
                                synced.turn = chess.WHITE if hl_turn == "w" else chess.BLACK
                                synced.ep_square = None
                                if synced.is_valid():
                                    new_board = synced
                                    note = f"Move + premove highlight sync ({mv.uci()})"

                # 2a-undo. Check recent committed game history BEFORE flipped-turn fallback so
                # analysis-board takebacks / undos of reversible piece moves (Nf3, Nc6, Bc4...)
                # restore exact historical turn + castling + EP even when highlights are absent!
                if new_board is None and len(ref_history) >= 2:
                    search_start = len(ref_history) - 2
                    for h_idx in range(search_start, -1, -1):
                        hist_b = ref_history[h_idx]
                        if hist_b.board_fen() == placement:
                            hist_turn: TurnColor = "w" if hist_b.turn == chess.WHITE else "b"
                            if hl_turn is None or hl_turn == hist_turn:
                                # A repeated placement can be a new pair of legal
                                # moves. The highlighted last move distinguishes
                                # it from a takeback, even for a reversed pair.
                                if len(highlighted_squares) == 2 and not premove_squares:
                                    repeated = _find_2ply_transition(
                                        prev_b, placement, highlighted_squares, white_at_bottom
                                    )
                                    if repeated and _move_matches_highlights(
                                        repeated[1], highlighted_squares, white_at_bottom
                                    ):
                                        break
                                new_board = hist_b.copy(stack=False)
                                hist_trimmed_idx = h_idx
                                turn_confirmed = True
                                chess_confirmed = True
                                used_suspended_history = resuming_from_suspended
                                note = "Undo tracked (history)"
                                break

                # 2a-midslide. Before flipped-turn 1-ply, check if the piece from the previous
                # commit simply finished sliding further along its legal ray (e.g. e7->e6 finishing
                # at e7->e5, or Bf8->c5 finishing at Bf8->b4). Running before Step 2b preserves
                # exact en passant squares (e.g. e6 on e7e5) and clean last_move_uci!
                if (
                    new_board is None
                    and len(ref_history) >= 2
                    and not premove_squares
                    and ref_state is not None
                    and ref_state.last_move_uci is not None
                    and len(ref_state.last_move_uci) >= 4
                    and (not hl_is_stale or (hl_is_exact_stale_pair and len(ref_state.last_move_uci) == 5))
                ):
                    hist_prev_ms = ref_history[-2]
                    res_ms = _find_1ply_transition(hist_prev_ms, placement)
                    if res_ms is not None:
                        cand_ms, mv_ms = res_ms
                        cand_ms_turn: TurnColor = "w" if cand_ms.turn == chess.WHITE else "b"
                        if (
                            mv_ms.uci()[:2] == ref_state.last_move_uci[:2]
                            and (not hl_is_stale or (
                                mv_ms.promotion is not None and mv_ms.uci()[:4] == ref_state.last_move_uci[:4]
                                and _move_matches_highlights(mv_ms, highlighted_squares, white_at_bottom)
                            ))
                            and (hl_turn is None or hl_turn == cand_ms_turn)
                        ):
                            new_board = cand_ms
                            last_move_uci = mv_ms.uci()
                            hist_trimmed_idx = len(ref_history) - 2
                            turn_confirmed = True
                            chess_confirmed = True
                            used_suspended_history = resuming_from_suspended
                            note = f"Mid-slide move completed ({mv_ms.uci()})"

                if new_board is None and flipped_valid:
                    # 2b. Check 1-ply transition for opposite turn when:
                    # - The move is irreversible (pawn push, capture, castling, promotion) — can NEVER
                    #   be an analysis-board takeback, so it proves `flipped.turn` genuinely moved!
                    # - OR turn was not yet chess-confirmed (e.g. cold-start mid-game)
                    # - OR site highlights explicitly confirm the flipped turn & move
                    res_flip = _find_1ply_transition(flipped, placement)
                    if res_flip is not None:
                        cand_b, mv = res_flip
                        cand_turn: TurnColor = "w" if cand_b.turn == chess.WHITE else "b"
                        is_irreversible = (
                            flipped.is_capture(mv)
                            or flipped.piece_type_at(mv.from_square) == chess.PAWN
                            or flipped.is_castling(mv)
                            or mv.promotion is not None
                        )
                        mv_matches_hl = _move_matches_highlights(
                            mv, highlighted_squares, white_at_bottom, board=flipped
                        )
                        partial_stale_overlap = (
                            bool(prev_hl_pair)
                            and not mv_matches_hl
                            and bool(set(highlighted_squares) & prev_hl_pair)
                        )
                        blocked_by_premove_cue = ref_chess_confirmed and (
                            hl_is_stale or bool(premove_squares) or partial_stale_overlap
                        )
                        allow_flip = (not blocked_by_premove_cue) and (
                            (not ref_chess_confirmed and (hl_turn is None or hl_turn == cand_turn))
                            or (hl_turn == cand_turn and mv_matches_hl)
                            or (is_irreversible and (hl_turn is None or (hl_turn == cand_turn and not hl_is_stale)))
                        )
                        if allow_flip:
                            new_board = cand_b
                            last_move_uci = mv.uci()
                            turn_confirmed = True
                            chess_confirmed = True
                            used_suspended_history = resuming_from_suspended
                            note = f"Turn auto-corrected ({mv.uci()})"

                # 2c. Highlight-aware 2-ply transition (supports premoves & O-O + O-O).
                # When both `res2` and `res2_flip` exist (commuting independent moves) and our turn
                # is ALREADY chess-confirmed, normally keep `res2` so a lagged/premove highlight can
                # NEVER invert turn — EXCEPT when `res2`'s second move is literally finishing a mid-slide
                # of `ref_state.last_move_uci` AND `ref_history[-2]` reaches `placement` via (full_slide,
                # premove_reply) with fresh 2-square highlights matching `premove_reply`!
                if new_board is None:
                    res2 = _find_2ply_transition(
                        prev_b, placement, highlighted_squares=highlighted_squares, white_at_bottom=white_at_bottom
                    )
                    res2_flip = (
                        _find_2ply_transition(
                            flipped, placement, highlighted_squares=highlighted_squares, white_at_bottom=white_at_bottom
                        )
                        if flipped_valid
                        else None
                    )

                    chosen_2ply = None
                    midslide_2ply_note: str | None = None
                    if res2 is not None and res2_flip is not None:
                        if ref_chess_confirmed:
                            # Detect mid-slide + instant premove (e.g. e7e6 committed mid-slide, then
                            # e6->e5 completes simultaneously with White's premove g1->f3).
                            if (
                                len(ref_history) >= 2
                                and ref_state is not None
                                and ref_state.last_move_uci is not None
                                and len(ref_state.last_move_uci) >= 4
                                and not premove_squares
                                and len(highlighted_squares) == 2
                                and hl_turn == flip_turn_c
                                and not hl_is_stale
                            ):
                                try:
                                    last_mv_obj = chess.Move.from_uci(ref_state.last_move_uci)
                                except ValueError:
                                    last_mv_obj = None
                                if last_mv_obj is not None and res2[1].from_square == last_mv_obj.to_square:
                                    hist_prev_2 = ref_history[-2]
                                    for slide_mv in hist_prev_2.legal_moves:
                                        if (
                                            slide_mv.from_square == last_mv_obj.from_square
                                            and slide_mv.to_square == res2[1].to_square
                                        ):
                                            b_sl = hist_prev_2.copy(stack=False)
                                            b_sl.push(slide_mv)
                                            r_rep = _find_1ply_transition(b_sl, placement)
                                            if r_rep is not None and _move_matches_highlights(
                                                r_rep[1], highlighted_squares, white_at_bottom, board=b_sl
                                            ):
                                                chosen_2ply = r_rep
                                                hist_trimmed_idx = len(ref_history) - 2
                                                midslide_2ply_note = f"Mid-slide + premove tracked ({r_rep[1].uci()})"
                                                break
                            if chosen_2ply is None:
                                chosen_2ply = res2
                        elif hl_turn is None:
                            chosen_2ply = res2
                        else:
                            chosen_2ply = res2 if hl_turn == prev_turn_c else res2_flip
                    elif res2 is not None:
                        chosen_2ply = res2
                    elif res2_flip is not None and (hl_turn is None or hl_turn == flip_turn_c):
                        chosen_2ply = res2_flip

                    if chosen_2ply is not None:
                        new_board, mv2 = chosen_2ply
                        last_move_uci = mv2.uci()
                        turn_confirmed = True
                        chess_confirmed = True
                        used_suspended_history = resuming_from_suspended
                        note = midslide_2ply_note or f"2-ply move tracked ({mv2.uci()})"

                # 2d. Fast 3-ply transition for rapid bullet premove chains (move + premove + premove)
                # landing inside a single animation settle window — flips turn cleanly instead of
                # falling through to Step 3 and preserving the stale turn!
                if new_board is None:
                    res3 = _find_3ply_transition(
                        prev_b, placement, highlighted_squares=highlighted_squares, white_at_bottom=white_at_bottom
                    )
                    res3_flip = (
                        _find_3ply_transition(
                            flipped, placement, highlighted_squares=highlighted_squares, white_at_bottom=white_at_bottom
                        )
                        if (flipped_valid and (not ref_chess_confirmed or res3 is None))
                        else None
                    )
                    chosen_3ply = None
                    if res3 is not None and res3_flip is not None:
                        if ref_chess_confirmed or hl_turn is None:
                            chosen_3ply = res3
                        else:
                            chosen_3ply = res3 if hl_turn == flip_turn_c else res3_flip
                    elif res3 is not None:
                        chosen_3ply = res3
                    elif res3_flip is not None and (hl_turn is None or hl_turn == prev_turn_c):
                        chosen_3ply = res3_flip

                    if chosen_3ply is not None:
                        new_board, mv3 = chosen_3ply
                        last_move_uci = mv3.uci()
                        turn_confirmed = True
                        chess_confirmed = True
                        used_suspended_history = resuming_from_suspended
                        note = f"3-ply move tracked ({mv3.uci()})"

                # 2d-4ply. Pruned 4-ply transition for rapid bullet premove exchanges (2 moves each).
                # Never allow 4-ply while premoves are visibly queued or a chess-confirmed highlight is stale
                # (a single queued premove + 2-ply could otherwise be forged via a split-tempo 4-ply).
                if new_board is None and not premove_squares and not (ref_chess_confirmed and hl_is_stale):
                    res4 = _find_4ply_transition(
                        prev_b, placement, highlighted_squares=highlighted_squares, white_at_bottom=white_at_bottom
                    )
                    res4_flip = (
                        _find_4ply_transition(
                            flipped, placement, highlighted_squares=highlighted_squares, white_at_bottom=white_at_bottom
                        )
                        if (flipped_valid and (not ref_chess_confirmed or res4 is None))
                        else None
                    )
                    chosen_4ply = None
                    if res4 is not None and res4_flip is not None:
                        if ref_chess_confirmed or hl_turn is None:
                            chosen_4ply = res4
                        else:
                            chosen_4ply = res4 if hl_turn == prev_turn_c else res4_flip
                    elif res4 is not None:
                        chosen_4ply = res4
                    elif res4_flip is not None and (hl_turn is None or hl_turn == flip_turn_c):
                        chosen_4ply = res4_flip

                    if chosen_4ply is not None:
                        new_board, mv4 = chosen_4ply
                        last_move_uci = mv4.uci()
                        turn_confirmed = True
                        chess_confirmed = True
                        used_suspended_history = resuming_from_suspended
                        note = f"4-ply move tracked ({mv4.uci()})"

                # 2e. Recovery after a temporary unconfirmed partial-occlusion / capture-effect commit
                # OR a mid-slide animation commit: if the prior real board in history[-2] legally
                # advances (1-ply for mid-slide, or 1/2/3-ply after an unconfirmed occlusion commit
                # even when capture highlights stayed on the same squares!), replace cleanly!
                if new_board is None and len(ref_history) >= 2 and not premove_squares:
                    hist_prev = ref_history[-2]
                    if not ref_chess_confirmed:
                        for ply_n, finder in (
                            (1, lambda hb: _find_1ply_transition(hb, placement)),
                            (
                                2,
                                lambda hb: _find_2ply_transition(
                                    hb,
                                    placement,
                                    highlighted_squares=highlighted_squares,
                                    white_at_bottom=white_at_bottom,
                                ),
                            ),
                            (
                                3,
                                lambda hb: _find_3ply_transition(
                                    hb,
                                    placement,
                                    highlighted_squares=highlighted_squares,
                                    white_at_bottom=white_at_bottom,
                                ),
                            ),
                        ):
                            res_u = finder(hist_prev)
                            if res_u is not None:
                                cand_u, mv_u = res_u
                                cand_u_turn: TurnColor = "w" if cand_u.turn == chess.WHITE else "b"
                                if hl_turn is None or hl_turn == cand_u_turn:
                                    new_board = cand_u
                                    last_move_uci = mv_u.uci()
                                    hist_trimmed_idx = len(ref_history) - 2
                                    turn_confirmed = True
                                    chess_confirmed = True
                                    used_suspended_history = resuming_from_suspended
                                    note = f"Recovered {ply_n}-ply from history ({mv_u.uci()})"
                                    break
                    elif not hl_is_stale:
                        res_h = _find_1ply_transition(hist_prev, placement)
                        if res_h is not None:
                            cand_h, mv_h = res_h
                            cand_h_turn: TurnColor = "w" if cand_h.turn == chess.WHITE else "b"
                            hl_ok_h = hl_turn is None or hl_turn == cand_h_turn
                            same_piece_slide = (
                                ref_state is not None
                                and ref_state.last_move_uci is not None
                                and len(ref_state.last_move_uci) >= 4
                                and mv_h.uci()[:2] == ref_state.last_move_uci[:2]
                            )
                            hl_matches_h = _move_matches_highlights(
                                mv_h, highlighted_squares, white_at_bottom, board=hist_prev
                            )
                            if hl_ok_h and (same_piece_slide or hl_matches_h):
                                new_board = cand_h
                                last_move_uci = mv_h.uci()
                                hist_trimmed_idx = len(ref_history) - 2
                                turn_confirmed = True
                                chess_confirmed = True
                                used_suspended_history = resuming_from_suspended
                                note = f"Move recovered from history ({mv_h.uci()})"

                # A pawn's two steps on consecutive turns can look like a
                # single double push. An exact highlight from an originally
                # empty square can prove an intermediate landing. Never use a
                # lagged highlight of the opening move as evidence for this.
                if (new_board is not None and self.turn_mode == "auto" and not premove_squares
                        and not hl_is_stale and hl_turn is not None and len(highlighted_squares) == 2
                        and last_move_uci and ref_state is not None and hist_trimmed_idx is None
                        and not _move_matches_highlights(chess.Move.from_uci(last_move_uci), highlighted_squares, white_at_bottom)
                        and all(ref_state.grid[r][c] == "." for r, c in highlighted_squares)):
                    finder = _find_4ply_transition if hl_turn == prev_turn_c else _find_3ply_transition
                    longer = finder(prev_b, placement, highlighted_squares, white_at_bottom)
                    if longer and _move_matches_highlights(longer[1], highlighted_squares, white_at_bottom):
                        new_board, last = longer
                        last_move_uci = last.uci()
                        note = f"Move tracked from highlights ({last_move_uci})"

                # Respect explicit turn override without discarding valid en passant when turn already matches
                if new_board is not None and self.turn_mode in ("w", "b"):
                    desired_white = self.turn_mode == "w"
                    if new_board.turn != desired_white:
                        cand_override = new_board.copy(stack=False)
                        cand_override.turn = desired_white
                        cand_override.ep_square = None
                        if cand_override.is_valid():
                            new_board = cand_override

        # If resuming from a suspended board fell through Step 2 (e.g. user switched to a different tab/game
        # or >3 plies elapsed while away), re-resolve orientation cleanly for Step 3.
        if new_board is None and resuming_from_suspended:
            if self.orientation_mode == "auto":
                if susp_diff_sq >= 10:
                    white_at_bottom = self._resolve_orientation(classification.grid)
                elif self._suspended_white_at_bottom is not None:
                    white_at_bottom = self._suspended_white_at_bottom
                placement = grid_to_placement_fen(classification.grid, white_at_bottom)
                hl_turn = _infer_turn_from_highlights(
                    classification.grid, highlighted_squares, white_at_bottom=white_at_bottom
                )

        pending_piece_check = False
        # A bishop/knight substitution on one occupied square cannot be
        # a premove. Require sustained agreement before correcting the label.
        if (new_board is None and diff_sq == 1 and hl_is_exact_stale_pair
                and not force_commit and not premove_squares and ref_state and ref_board
                and white_at_bottom == ref_state.white_at_bottom
                and hl_turn == ref_state.turn):
            r, c = next((r, c) for r in range(8) for c in range(8)
                        if ref_state.grid[r][c] != classification.grid[r][c])
            pair = ref_state.grid[r][c] + classification.grid[r][c]
            if (pair in ("bn", "nb", "BN", "NB") and (r, c) not in prev_hl_pair
                    and classification.confidences[r][c] >= 0.90):
                pending_piece_check = True
                corrected = ref_board.copy(stack=False)
                corrected.set_board_fen(placement)
                if (self._pending_count >= 3 and time.perf_counter() - self._pending_started_at >= 0.20
                        and corrected.is_valid()):
                    new_board = corrected
                    turn_confirmed = ref_state.turn_confirmed
                    chess_confirmed = ref_chess_confirmed
                    last_move_uci = ref_state.last_move_uci
                    note = "Corrected piece after repeated scans"
                    self._history.clear()

        # 3. Fresh, jumped, or stepped-back position
        if new_board is None:
            # Re-check auto-orientation when jumping to a brand-new unrelated puzzle/game
            # (unreachable in 1-4 plies AND material increased or >=8 squares jumped), so switching
            # between White and Black endgame puzzles never leaves orientation stuck on the prior side!
            if (
                self.orientation_mode == "auto"
                and self._committed_state is not None
                and not force_commit
                and (diff_sq >= 8 or _material_increased(self._committed_state.grid, classification.grid))
            ):
                pawn_ori = _infer_orientation_from_pawn_highlight(classification.grid, highlighted_squares)
                if pawn_ori is not None:
                    white_at_bottom = pawn_ori
                    placement = grid_to_placement_fen(classification.grid, white_at_bottom)
                    hl_turn = _infer_turn_from_highlights(
                        classification.grid, highlighted_squares, white_at_bottom=white_at_bottom
                    )
                else:
                    est_w3, est_conf3 = _estimate_orientation_from_grid(classification.grid)
                    if est_conf3 >= 0.20:
                        white_at_bottom = est_w3
                        placement = grid_to_placement_fen(classification.grid, white_at_bottom)
                        hl_turn = _infer_turn_from_highlights(
                            classification.grid, highlighted_squares, white_at_bottom=white_at_bottom
                        )

            # Guard against non-red / custom-theme queued visual premoves on a chess-confirmed board:
            # if <=4 squares changed in a way not reachable via legal 1/2/3-ply transitions AND the
            # site's 2-square last-move highlight is STILL frozen on the exact previous move, hold the
            # committed pre-premove state cleanly instead of pre-committing and inverting turn!
            if (
                not force_commit
                and self._committed_board is not None
                and self._committed_state is not None
                and self._turn_confirmed_by_chess
                and 1 <= diff_sq <= 4
                and hl_is_exact_stale_pair
            ):
                if not pending_piece_check:
                    self._pending_sig = None
                    self._pending_count = 0
                return self._committed_state

            # Guard against transient capture VFX (explosions/particles/slashes covering the
            # capture square or neighbors), cursor/hover/small-popup occlusions, and partial
            # animation glitches: any non-legal 1..7-square mid-game jump (unreachable in 1-4 plies
            # with no material increase) must stay rock-solid across multiple frames AND wall-clock
            # dwell (stricter when any changed square has low CNN confidence < 0.75) before committing!
            if not force_commit and self._committed_board is not None:
                mat_inc = (
                    _material_increased(self._committed_state.grid, classification.grid)
                    if self._committed_state is not None
                    else False
                )
                changed_coords = (
                    [
                        (r, c)
                        for r in range(8)
                        for c in range(8)
                        if classification.grid[r][c] != self._committed_state.grid[r][c]
                    ]
                    if self._committed_state is not None
                    else []
                )
                min_changed_conf = min(
                    (classification.confidences[r][c] for r, c in changed_coords),
                    default=1.0,
                )
                vanished_sq = (
                    sum(
                        1
                        for r, c in changed_coords
                        if self._committed_state.grid[r][c] != "." and classification.grid[r][c] == "."
                    )
                    if self._committed_state is not None
                    else 0
                )
                appeared_or_replaced_sq = (
                    sum(1 for r, c in changed_coords if classification.grid[r][c] != ".")
                    if self._committed_state is not None
                    else 0
                )
                is_pure_disappearance = (
                    1 <= diff_sq <= 6 and vanished_sq >= 1 and appeared_or_replaced_sq == 0
                )
                dwell_s = time.perf_counter() - self._pending_started_at
                if is_pure_disappearance and self.ignore_mouse_cursor:
                    req_frames = max(4, self.stability_frames + 3)
                    if self._pending_count < req_frames or dwell_s < 0.70:
                        return None
                elif 1 <= diff_sq <= 7 and (not mat_inc or (diff_sq == 1 and min_changed_conf < 0.75)):
                    if min_changed_conf < 0.75:
                        req_frames = max(5, self.stability_frames + 4)
                        min_dwell = 0.85
                    elif diff_sq == 1:
                        req_frames = max(3, self.stability_frames + 2)
                        min_dwell = 0.35
                    else:
                        req_frames = max(4, self.stability_frames + 3)
                        min_dwell = 0.50
                    if self._pending_count < req_frames or dwell_s < min_dwell:
                        return None
                elif self._pending_count < self.stability_frames:
                    return None

            b_white = _build_board(placement, "w")
            b_black = _build_board(placement, "b")
            valid_w = b_white.is_valid()
            valid_b = b_black.is_valid()

            if not valid_w and not valid_b:
                return None

            if valid_w and not valid_b:
                new_board = b_white
                turn_confirmed = True
                chess_confirmed = True
                note = "White in check -> White to move"
            elif valid_b and not valid_w:
                new_board = b_black
                turn_confirmed = True
                chess_confirmed = True
                note = "Black in check -> Black to move"
            else:
                if self.turn_mode == "w":
                    new_board = b_white
                    turn_confirmed = True
                    chess_confirmed = True
                    note = "Turn: White (manual)"
                elif self.turn_mode == "b":
                    new_board = b_black
                    turn_confirmed = True
                    chess_confirmed = True
                    note = "Turn: Black (manual)"
                elif hl_turn == "w":
                    new_board = b_white
                    turn_confirmed = True
                    chess_confirmed = False
                    note = "Turn inferred from highlight (White)"
                elif hl_turn == "b":
                    new_board = b_black
                    turn_confirmed = True
                    chess_confirmed = False
                    note = "Turn inferred from highlight (Black)"
                elif self._committed_board is not None and diff_sq <= 4:
                    # Preserve previous side-to-move on minor untracked recovery jump, but leave
                    # unconfirmed so the very next highlight or move can self-heal immediately!
                    new_board = b_white if self._committed_board.turn == chess.WHITE else b_black
                    turn_confirmed = False
                    chess_confirmed = False
                    note = "Position recovered (turn preserved)"
                elif white_at_bottom:
                    new_board = b_white
                    turn_confirmed = False
                    chess_confirmed = False
                    note = "Position detected (White to move)"
                else:
                    new_board = b_black
                    turn_confirmed = False
                    chess_confirmed = False
                    note = "Position detected (Black to move)"

            if not premove_squares and hl_turn == ("w" if new_board.turn else "b"):
                _restore_double_push_ep(new_board, highlighted_squares, white_at_bottom)

        if not new_board.is_valid():
            return None

        in_check_sq: tuple[int, int] | None = None
        if new_board.is_check():
            ksq = new_board.king(new_board.turn)
            if ksq is not None:
                in_check_sq = chess_square_to_grid(ksq, white_at_bottom)

        turn_char: TurnColor = "w" if new_board.turn == chess.WHITE else "b"
        state = RecognizedState(
            fen=new_board.fen(),
            grid=classification.grid,
            confidences=classification.confidences,
            mean_confidence=classification.mean_confidence,
            min_confidence=classification.min_confidence,
            white_at_bottom=white_at_bottom,
            turn=turn_char,
            highlighted_squares=tuple(highlighted_squares),
            last_move_uci=last_move_uci,
            in_check_square=in_check_sq,
            is_valid=True,
            status_note=note,
            turn_confirmed=turn_confirmed,
        )
        if used_suspended_history:
            self._history = [b.copy(stack=False) for b in self._suspended_history]
        self._locked_white_at_bottom = white_at_bottom
        self._clear_suspended()
        if self._before_manual is not None and not _same_pieces(self._before_manual[0], new_board):
            self._before_manual = None
        self._committed_board = new_board
        self._committed_state = state
        self._turn_confirmed_by_move = turn_confirmed
        self._turn_confirmed_by_chess = chess_confirmed
        if hist_trimmed_idx is not None:
            self._history = self._history[: hist_trimmed_idx + 1]
            if not self._history or self._history[-1].board_fen() != new_board.board_fen():
                self._history.append(new_board.copy(stack=False))
        elif not self._history or self._history[-1].board_fen() != new_board.board_fen():
            self._history.append(new_board.copy(stack=False))
            if len(self._history) > 16:
                self._history = self._history[-16:]
        else:
            self._history[-1] = new_board.copy(stack=False)
        return state
