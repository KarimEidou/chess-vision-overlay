"""Computer vision pipeline: chessboard localization, piece classification, and game state tracking."""

from .board_detector import BoardDetector, detect_highlighted_squares
from .piece_classifier import CLASSES, PieceClassifier
from .state_tracker import StateTracker

__all__ = [
    "BoardDetector",
    "CLASSES",
    "PieceClassifier",
    "StateTracker",
    "detect_highlighted_squares",
]
