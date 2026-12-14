"""Core domain models shared across capture, vision, engine, pipeline, and UI."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import chess

TurnColor = Literal["w", "b"]
OrientationMode = Literal["auto", "white", "black"]
TurnMode = Literal["auto", "w", "b"]
ArrowStyle = Literal["glow", "flat", "classic"]
DetectionSource = Literal["auto", "locked", "manual"]


@dataclass(frozen=True)
class MonitorInfo:
    """Physical screen bounds (in Windows virtual-desktop physical pixels)."""

    index: int  # 0 = all monitors virtual screen; 1..N = individual monitors
    left: int
    top: int
    width: int
    height: int

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height

    @property
    def label(self) -> str:
        if self.index == 0:
            return f"All Monitors ({self.width}×{self.height})"
        return f"Monitor {self.index} ({self.width}×{self.height} @ {self.left},{self.top})"


@dataclass(frozen=True)
class BoardRect:
    """Exact 8x8 chessboard geometry in physical screen pixels."""

    left: float
    top: float
    width: float
    height: float
    monitor_index: int = 0

    @property
    def right(self) -> float:
        return self.left + self.width

    @property
    def bottom(self) -> float:
        return self.top + self.height

    @property
    def square_w(self) -> float:
        return self.width / 8.0

    @property
    def square_h(self) -> float:
        return self.height / 8.0

    def int_bounds(self) -> tuple[int, int, int, int]:
        """Return (left, top, width, height) rounded to integer pixels."""
        x0 = int(round(self.left))
        y0 = int(round(self.top))
        x1 = int(round(self.right))
        y1 = int(round(self.bottom))
        return x0, y0, max(8, x1 - x0), max(8, y1 - y0)

    def square_bounds_local(self, row: int, col: int) -> tuple[float, float, float, float]:
        """Return (x0, y0, x1, y1) of grid cell (row, col) relative to board top-left."""
        sw = self.square_w
        sh = self.square_h
        return col * sw, row * sh, (col + 1) * sw, (row + 1) * sh

    def square_center_local(self, row: int, col: int) -> tuple[float, float]:
        """Return (cx, cy) of grid cell (row, col) relative to board top-left."""
        return (col + 0.5) * self.square_w, (row + 0.5) * self.square_h

    def is_close_to(self, other: BoardRect, pos_tol: float = 6.0, size_tol: float = 6.0) -> bool:
        return (
            abs(self.left - other.left) <= pos_tol
            and abs(self.top - other.top) <= pos_tol
            and abs(self.width - other.width) <= size_tol
            and abs(self.height - other.height) <= size_tol
        )


def grid_to_chess_square(row: int, col: int, white_at_bottom: bool) -> chess.Square:
    """Convert visual grid (row 0=top..7=bottom, col 0=left..7=right) to python-chess Square."""
    if white_at_bottom:
        file_idx = col
        rank_idx = 7 - row
    else:
        file_idx = 7 - col
        rank_idx = row
    return chess.square(file_idx, rank_idx)


def chess_square_to_grid(square: chess.Square, white_at_bottom: bool) -> tuple[int, int]:
    """Convert python-chess Square to visual grid (row 0=top..7=bottom, col 0=left..7=right)."""
    file_idx = chess.square_file(square)
    rank_idx = chess.square_rank(square)
    if white_at_bottom:
        return 7 - rank_idx, file_idx
    return rank_idx, 7 - file_idx


def uci_to_grid_coords(uci: str, white_at_bottom: bool) -> tuple[tuple[int, int], tuple[int, int]]:
    """Convert a UCI move like 'e2e4' into ((from_row, from_col), (to_row, to_col))."""
    move = chess.Move.from_uci(uci)
    return (
        chess_square_to_grid(move.from_square, white_at_bottom),
        chess_square_to_grid(move.to_square, white_at_bottom),
    )


@dataclass(frozen=True)
class BoardDetection:
    """Result of locating an 8x8 chessboard on screen."""

    rect: BoardRect
    confidence: float
    light_rgb: tuple[int, int, int]
    dark_rgb: tuple[int, int, int]
    source: DetectionSource = "auto"


@dataclass(frozen=True)
class PieceClassification:
    """Raw 8x8 CNN output for a single board crop."""

    grid: tuple[tuple[str, ...], ...]  # 8x8 of '.', 'P'..'K', 'p'..'k'
    confidences: tuple[tuple[float, ...], ...]  # 8x8 softmax probabilities
    mean_confidence: float
    min_confidence: float
    inference_ms: float
    # Optional (8, 8, 13) float32 softmax probability tensor in CLASSES order for anomaly recovery
    class_probs: Any = field(default=None, compare=False, repr=False)

    def placement_signature(self) -> str:
        return "".join("".join(row) for row in self.grid)


@dataclass(frozen=True)
class RecognizedState:
    """Validated chess position produced by StateTracker."""

    fen: str
    grid: tuple[tuple[str, ...], ...]
    confidences: tuple[tuple[float, ...], ...]
    mean_confidence: float
    min_confidence: float
    white_at_bottom: bool
    turn: TurnColor
    highlighted_squares: tuple[tuple[int, int], ...] = ()
    last_move_uci: str | None = None
    in_check_square: tuple[int, int] | None = None
    is_valid: bool = True
    status_note: str = ""
    turn_confirmed: bool = True


@dataclass(frozen=True)
class EngineLine:
    """Single principal variation returned by Stockfish.

    IMPORTANT SIGN CONVENTION:
    `score_cp` and `mate_in` are ALWAYS from WHITE's perspective:
    - score_cp > 0: White advantage; score_cp < 0: Black advantage
    - mate_in > 0: White mates in N; mate_in < 0: Black mates in N
    """

    rank: int
    uci_moves: tuple[str, ...]
    san_moves: tuple[str, ...]
    score_cp: int | None
    mate_in: int | None
    depth: int
    nodes: int = 0
    nps: int = 0

    @property
    def best_uci(self) -> str:
        return self.uci_moves[0] if self.uci_moves else ""

    @property
    def best_san(self) -> str:
        return self.san_moves[0] if self.san_moves else self.best_uci

    @property
    def ponder_uci(self) -> str | None:
        return self.uci_moves[1] if len(self.uci_moves) >= 2 else None

    def format_score(self) -> str:
        if self.mate_in is not None:
            if self.mate_in > 0:
                return f"+M{self.mate_in}"
            if self.mate_in < 0:
                return f"-M{abs(self.mate_in)}"
            return "M0"
        if self.score_cp is None:
            return "0.0"
        # A custom UCI engine can supply integers too large to convert to a
        # float. Keep the label short and preserve the original score.
        if abs(self.score_cp) > 99_900:
            return ">+999" if self.score_cp > 0 else "<-999"
        val = self.score_cp / 100.0
        if abs(val) < 0.05:
            return "0.0"
        return f"{val:+.2f}" if abs(val) < 10.0 else f"{val:+.1f}"

    def win_probability_white(self) -> float:
        """Smooth [0.0, 1.0] White advantage estimate for eval bar visualization."""
        if self.mate_in is not None:
            if self.mate_in > 0:
                return 0.99
            if self.mate_in < 0:
                return 0.01
            return 0.5
        if self.score_cp is None:
            return 0.5
        # Lichess-style logistic curve: 50% + 50% * (2 / (1 + exp(-0.00368208 * cp)) - 1)
        import math

        cp = max(-2000, min(2000, self.score_cp))
        return 1.0 / (1.0 + math.exp(-0.00368208 * cp))


@dataclass(frozen=True)
class AnalysisResult:
    """Complete Stockfish evaluation for a given FEN."""

    fen: str
    turn: TurnColor
    white_at_bottom: bool
    lines: tuple[EngineLine, ...] = field(default_factory=tuple)
    depth: int = 0
    elapsed_ms: float = 0.0
    is_final: bool = False
    error: str = ""

    @property
    def best_line(self) -> EngineLine | None:
        return self.lines[0] if self.lines else None


@dataclass(frozen=True)
class PipelineTelemetry:
    """Live diagnostic stats displayed in the UI footer."""

    status: str  # "Scanning", "Locked • Ready", "Analyzing", "Paused", "No Board"
    board_rect: BoardRect | None = None
    detection_confidence: float = 0.0
    recognition_confidence: float = 0.0
    capture_ms: float = 0.0
    detect_ms: float = 0.0
    classify_ms: float = 0.0
    fps: float = 0.0
    error: str = ""
