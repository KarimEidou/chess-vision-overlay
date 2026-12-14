"""Run from project root with python -m scripts.benchmark_overlay."""
from statistics import median
from timeit import repeat

import chess
from tests.conftest import QApplication, MODEL_PATH, render_board_bgr
from tests.test_piece_classifier import TEST_POSITIONS
from chess_overlay.pipeline.controller import compute_square_change_fractions, _to_thumb_128
from chess_overlay.vision.piece_classifier import PieceClassifier


def measure(label, fn, count):
    samples = repeat(fn, number=count, repeat=7)
    print(label, round(median(samples)*1000/count, 5), "ms")


if __name__ == "__main__":
    app = QApplication.instance() or QApplication([])
    model = PieceClassifier(MODEL_PATH)
    cases = [(render_board_bgr(fen, board_px=512, style=style, split="test",
                              white_at_bottom=white, highlights=[(6,4),(4,4)], draw_coords=True),
              chess.Board(fen), white)
             for style in ("fresca","gioco","tatiana","celtic")
             for white in (True, False) for fen in TEST_POSITIONS]
    a, b = [_to_thumb_128(x[0]) for x in cases[:2]]
    import cv2
    if hasattr(model, "_logits"):
        measure("thumbnail std", lambda: cv2.meanStdDev(a.reshape(-1))[1][0, 0], 1000)
    else:
        measure("thumbnail std", lambda: a.std(), 1000)
    measure("thumbnail diff", lambda: compute_square_change_fractions(a,b), 1000)
    measure("unchanged diff", lambda: compute_square_change_fractions(a,a), 1000)
    errors = failed = 0
    for img, board, white in cases:
        result = model.classify_board(img)
        wrong = 0
        for i, symbol in enumerate(result.placement_signature()):
            sq = chess.square(i%8,7-i//8)
            piece = board.piece_at(sq if white else 63-sq)
            wrong += symbol != (piece.symbol() if piece else ".")
        errors += wrong
        failed += bool(wrong)
    print("square errors", errors, "/", 64*len(cases), "boards with errors", failed, "/", len(cases))
    measure("repeat full board", lambda: model.classify_board(cases[-1][0]), 3)
    measure("three positions", lambda: [model.classify_board(c[0]) for c in cases[:3]], 1)

    def cold_board():
        if hasattr(model, "_logits"):
            model._logits.clear()
        return model.classify_board(cases[0][0])

    measure("cold full board", cold_board, 1)
    prior = cold_board()
    moved = render_board_bgr("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
                             style="fresca", split="test", highlights=[(6,4),(4,4)])
    measure("repeat two squares", lambda: model.classify_dirty_squares(moved, prior, [36,52]), 25)

    # Separate positions and rendering conditions from the development set.
    board = chess.Board()
    validation = []
    for san in "d4 Nf6 c4 e6 Nc3 Bb4 e3 O-O Bd3 d5 Nf3 c5 O-O Nc6 a3 Bxc3 bxc3".split():
        board.push_san(san)
        if board.ply() in (4, 9, 13, 17):
            validation.append(board.copy())
    errors = failures = total = 0
    for style in ("fresca", "gioco", "tatiana", "celtic"):
        for size in (387, 640):
            for white in (True, False):
                for board in validation:
                    img = render_board_bgr(board.fen(), board_px=size, style=style, split="test",
                                           white_at_bottom=white, jpeg_quality=88, draw_coords=True,
                                           light_rgb=(240,217,181), dark_rgb=(181,136,99))
                    grid = model.classify_board(img).placement_signature()
                    expected = "".join(str(board.piece_at(chess.square(i%8, 7-i//8)) or ".")
                                       for i in range(64))
                    wrong = sum(p != q for p,q in zip(grid, expected if white else expected[::-1]))
                    errors += wrong
                    failures += bool(wrong)
                    total += 1
    print("validation square errors", errors, "/", 64*total, "boards with errors", failures, "/", total)
