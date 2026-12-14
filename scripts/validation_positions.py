"""Fixed additional positions for release validation. No live input or downloads."""
import argparse
from itertools import product
import random
import chess
from tests.conftest import QApplication, MODEL_PATH, render_board_bgr
from chess_overlay import __version__
from chess_overlay.models import chess_square_to_grid
from chess_overlay.vision.board_detector import detect_highlight_layers
from chess_overlay.vision.piece_classifier import PieceClassifier
from chess_overlay.vision.state_tracker import StateTracker


def evaluate():
    _app = QApplication.instance() or QApplication([])
    model = PieceClassifier(MODEL_PATH)
    rng = random.Random(130)
    positions = []
    for plies in (7, 12, 17, 24, 31, 38, 43, 48, 57, 64, 71, 80):
        board = chess.Board()
        for _ in range(plies):
            if board.is_game_over():
                break
            board.push(rng.choice(sorted(board.legal_moves, key=lambda m: m.uci())))
        positions.append(board)
    count = wrong = bad = rejected = wrong_turn = unconfirmed = 0
    for style in ("celtic", "gioco", "tatiana", "fresca"):
        for white in (True,False):
            for i, board in enumerate(positions):
                last = board.peek()
                highlights = [chess_square_to_grid(s, white) for s in (last.from_square, last.to_square)]
                pixels = (315, 446, 568, 705)[i % 4]
                img = render_board_bgr(board.fen(), board_px=pixels, white_at_bottom=white,
                                       style=style, split="test", jpeg_quality=(80,91,96)[i%3],
                                       highlights=highlights, draw_coords=True)
                cls = model.classify_board(img)
                expected = "".join(str(board.piece_at(chess.square(k%8,7-k//8)) or ".") for k in range(64))
                errors = sum(x!=y for x,y in zip(cls.placement_signature(),expected if white else expected[::-1]))
                wrong += errors
                bad += int(errors>0)
                tracker = StateTracker(stability_frames=1)
                hl, pm = detect_highlight_layers(img,(238,238,210),(118,150,86))
                state = tracker.update(cls, hl, premove_squares=pm)
                if not state:
                    rejected += 1
                elif not tracker.is_turn_confirmed:
                    unconfirmed += 1
                elif state.turn != ("w" if board.turn else "b"):
                    wrong_turn += 1
                count += 1
    print(__version__, count, "boards", wrong, "wrong squares", bad, "boards with errors",
          rejected, "rejected", unconfirmed, "unconfirmed", wrong_turn, "wrong turns")


def small_boards():
    """Measure raw errors separately from state tracking on small synthetic crops."""
    from tests.test_piece_classifier import TEST_POSITIONS

    _app = QApplication.instance() or QApplication([])
    model = PieceClassifier(MODEL_PATH)
    rng = random.Random(16782)
    positions = list(TEST_POSITIONS)
    for plies in (17, 30, 47):
        board = chess.Board()
        for _ in range(plies):
            if board.is_game_over():
                break
            board.push(rng.choice(sorted(board.legal_moves, key=chess.Move.uci)))
        positions.append(board.fen())

    sizes = (160, 169, 180, 193, 207, 224, 236, 255, 281, 315, 351, 369)
    styles = ("cburnett", "merida", "celtic", "fresca", "gioco", "tatiana")
    count = wrong = bad = 0
    for size in sizes:
        missed = 0
        for style, white, i in product(styles, (True, False), range(len(positions))):
            board = chess.Board(positions[i])
            expected = "".join(str(board.piece_at(chess.square(j % 8, 7 - j // 8)) or ".") for j in range(64))
            image = render_board_bgr(
                board.fen(), board_px=size, style=style, white_at_bottom=white,
                split="train" if style in ("cburnett", "merida") else "test",
                jpeg_quality=(None, 88, None, 78, 95, None)[i],
                light_rgb=(238, 238, 210) if i < 3 else (240, 217, 181),
                dark_rgb=(118, 150, 86) if i < 3 else (181, 136, 99),
            )
            grid = model.classify_board(image).placement_signature()
            errors = sum(a != b for a, b in zip(grid, expected if white else expected[::-1], strict=True))
            missed += errors
            bad += bool(errors)
            count += 1
        print(f"{size}px, {missed} wrong squares")
        wrong += missed
    print(f"{count} boards, {bad} with errors, {wrong} wrong squares out of {count * 64}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small", action="store_true", help="Run the 864-board small-size sweep")
    if parser.parse_args().small:
        small_boards()
    else:
        evaluate()
