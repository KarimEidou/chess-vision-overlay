"""Synthetic board geometry, competing grids and highlight regressions."""

import chess
import cv2
import numpy as np
import pytest

from chess_overlay.models import BoardRect
from chess_overlay.vision.board_detector import BoardDetector, detect_highlight_layers

from .conftest import embed_board_in_desktop, render_board_bgr


def _board(side, light=(210, 238, 238), dark=(86, 150, 118)):
    cells = np.array([light, dark], np.uint8)[np.indices((8, 8)).sum(axis=0) % 2]
    return cv2.resize(cells, (side, side), interpolation=cv2.INTER_NEAREST)


def test_minimum_size_with_fractional_cell_width():
    det = BoardDetector(min_board_px=165).detect(_board(165))
    assert det is not None
    assert det.rect.is_close_to(BoardRect(0, 0, 165, 165), 1, 1)


@pytest.mark.parametrize("side, x, y", [(160, 3680, 2000), (165, 1837, 997)])
def test_small_board_in_4k_frame(side, x, y):
    frame = np.full((2160, 3840, 3), 38, np.uint8)
    frame[y : y + side, x : x + side] = _board(side)
    det = BoardDetector().detect(frame, offset_x=-3840, offset_y=-133, monitor_index=2)
    assert det is not None
    assert det.rect.monitor_index == 2
    assert det.rect.is_close_to(BoardRect(x - 3840, y - 133, side, side), 1.1, 1.1)


def test_compressed_preview_keeps_piece_board_at_screen_edge(qapp):
    board = render_board_bgr(chess.STARTING_FEN, board_px=200, style="cburnett")
    desktop = embed_board_in_desktop(board, screen_w=3840, screen_h=2160, board_x=3640, board_y=1960)
    det = BoardDetector().detect(desktop)
    assert det is not None
    assert det.rect.is_close_to(BoardRect(3640, 1960, 200, 200), 2, 2)


def test_dense_table_behind_a_centered_board():
    frame = np.full((2160, 3840, 3), 35, np.uint8)
    frame[::24] = 242
    frame[:, ::24] = 242
    frame[568:1592, 1408:2432] = _board(1024)
    det = BoardDetector().detect(frame)
    assert det is not None
    assert det.rect.is_close_to(BoardRect(1408, 568, 1024, 1024), 2, 2)


def test_minimum_lock_survives_two_pixel_drift():
    frame = np.full((118, 152, 3), 39, np.uint8)
    frame[3:115, 20:132] = _board(112)
    det = BoardDetector(112).verify_locked_board(frame, BoardRect(50, 50, 112, 112), 18, 3)
    assert det is not None
    assert det.rect.int_bounds() == (52, 50, 112, 112)


@pytest.mark.parametrize("side", [165, 777])
def test_fractional_cells_at_the_edge_of_the_lock_search_radius(side):
    crop = np.zeros((side + 24, side + 24, 3), np.uint8)
    crop[4 : 4 + side, 20 : 20 + side] = _board(side)
    det = BoardDetector().verify_locked_board(crop, BoardRect(-100, 100, side, side), 12, 12)
    assert det is not None
    assert det.rect.is_close_to(BoardRect(-92, 92, side, side), 1.5, 1.5)


def test_bright_preview_does_not_outrank_larger_equally_confident_board():
    frame = np.full((480, 900, 3), 17, np.uint8)
    frame[40:440, 432:832] = _board(400, (67,) * 3, (35,) * 3)
    frame[40:304, 16:280] = _board(264, (235,) * 3, (35,) * 3)
    det = BoardDetector().detect(frame)
    assert det is not None
    assert det.rect.is_close_to(BoardRect(432, 40, 400, 400), 1, 1)


def test_equal_luminance_theme_rejects_one_square_shift():
    detector = BoardDetector()
    frame = np.full((352, 448, 3), 37, np.uint8)
    frame[43:299, 73:329] = _board(256, (136, 78, 200), (80, 150, 80))
    det = detector.detect(frame)
    assert det is not None
    assert det.light_rgb == (200, 78, 136)
    assert detector.verify_locked_board(frame[43:299, 73:329], det.rect) is not None
    assert detector.verify_locked_board(frame[43:299, 105:361], det.rect) is None


def test_soft_grayscale_board_retains_lock():
    board = cv2.GaussianBlur(_board(320, (200,) * 3, (110,) * 3), (0, 0), 1.5)
    detector = BoardDetector()
    det = detector.detect(board)
    assert det is not None
    assert detector.verify_locked_board(board, det.rect) is not None


def test_blurred_dark_theme_still_generates_a_candidate():
    frame = np.full((270, 330, 3), (34, 39, 48), np.uint8)
    frame[43:203, 71:231] = _board(160, (72, 66, 65), (50, 44, 43))
    det = BoardDetector().detect(cv2.GaussianBlur(frame, (0, 0), 1.8))
    assert det is not None
    assert det.rect.is_close_to(BoardRect(71, 43, 160, 160), 3, 4)


def test_wide_piece_bases_do_not_hide_the_grid():
    board = _board(320, (181, 217, 240), (99, 136, 181))
    for row in (0, 1, 6, 7):
        for col in range(8):
            x, y = 40 * col, 40 * row
            board[y + 30 : y + 37, x + 3 : x + 37] = 25 if row < 2 else 245
    det = BoardDetector().detect(board)
    assert det is not None
    assert det.light_rgb == (240, 217, 181)
    assert det.dark_rgb == (181, 136, 99)


def test_random_two_color_table_cannot_keep_a_stale_board_lock():
    table = 40 + 165 * np.random.default_rng(10).integers(0, 2, (8, 8))
    gray = cv2.resize(table.astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST)
    frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    assert BoardDetector().verify_locked_board(frame, BoardRect(0, 0, 256, 256)) is None


def test_heavy_grid_lines_cannot_turn_diagonal_stripes_into_a_board():
    y, x = np.indices((160, 160))
    stripes = 210 + 16 * (((x + y) // 20) % 2)
    checker = 226 - 16 * ((x // 20 + y // 20) % 2)
    for cells, is_board in ((stripes, False), (checker, True)):
        cells[(x % 20 == 0) | (y % 20 == 0)] = 45
        frame = cv2.cvtColor(cells.astype(np.uint8), cv2.COLOR_GRAY2BGR)
        det = BoardDetector().verify_locked_board(frame, BoardRect(0, 0, 160, 160))
        assert (det is not None) == is_board


@pytest.mark.parametrize("shape", [(9, 8), (8, 9), (12, 12)])
def test_larger_checker_patterns_are_not_chessboards(shape):
    tiles = 40 + 165 * (np.indices(shape).sum(axis=0) % 2 == 0)
    gray = tiles.astype(np.uint8).repeat(32, 0).repeat(32, 1)
    assert BoardDetector().detect(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)) is None


@pytest.mark.parametrize("dx, dy", [(80, 0), (40, 40)])
def test_even_square_displacement_drops_the_old_lock(dx, dy):
    frame = np.full((424, 424, 3), 37, np.uint8)
    frame[12 + dy : 332 + dy, 12 + dx : 332 + dx] = _board(320)
    old_crop = frame[:344, :344]
    assert BoardDetector().verify_locked_board(old_crop, BoardRect(12, 12, 320, 320), 12, 12) is None


def test_subpixel_fit_stays_inside_crop_on_negative_monitor():
    board = _board(256)[:, 1:]
    detector = BoardDetector()
    expected = BoardRect(-280, 35, 255, 256, 2)
    for det in (
        detector.detect(board, -280, 35, 2),
        detector.detect_in_manual_region(board, -280, 35, 2),
        detector.verify_locked_board(board, expected),
    ):
        assert det is not None
        assert det.rect.int_bounds() == expected.int_bounds()
        assert det.rect.monitor_index == 2


@pytest.mark.parametrize("rect", [BoardRect(float("nan"), 0, 256, 256), BoardRect(0, 0, float("inf"), 256)])
def test_invalid_lock_geometry_returns_no_detection(rect):
    assert BoardDetector().verify_locked_board(_board(256), rect) is None


def test_concentrated_premoves_and_integer_ignore_mask():
    board = _board(256)
    last_move = {(6, 4), (4, 4)}
    premoves = {(r, c) for r in range(2) for c in range(8) if (r + c) % 2 == 0}
    ignore = np.zeros((8, 8), np.uint8)
    for squares, tint in ((last_move, (0, 240, 240)), (premoves, (50, 42, 244))):
        for r, c in squares:
            tile = board[r * 32 : (r + 1) * 32, c * 32 : (c + 1) * 32]
            tile[:] = tile * 0.45 + np.array(tint) * 0.55
    palette = ((238, 238, 210), (118, 150, 86))
    last, queued = detect_highlight_layers(board, *palette)
    assert set(last) == last_move
    assert set(queued) == premoves
    for square in premoves:
        ignore[square] = 255
    last, queued = detect_highlight_layers(board, *palette, ignore_mask=ignore)
    assert set(last) == last_move
    assert queued == ()
