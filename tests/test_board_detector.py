"""Comprehensive tests for BoardDetector across themes, sizes, offsets, and negative screens."""

from __future__ import annotations

import chess
import cv2
import numpy as np
import pytest

from chess_overlay.vision.board_detector import BoardDetector, detect_highlighted_squares

from .conftest import embed_board_in_desktop, render_board_bgr

SAMPLE_FENS = [
    chess.STARTING_FEN,
    "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 4 7",
    "8/5pk1/6p1/3R3p/4P3/5P2/6PK/2r5 b - - 0 34",
]


@pytest.mark.parametrize(
    "name,light_rgb,dark_rgb,board_px,bx,by,wood,jpeg",
    [
        ("chesscom_green_640", (238, 238, 210), (118, 150, 86), 640, 360, 160, False, None),
        ("lichess_brown_594_frac", (240, 217, 181), (181, 136, 99), 594, 410, 185, False, None),
        ("chesscom_blue_480", (234, 233, 210), (75, 115, 153), 480, 520, 240, False, None),
        ("small_youtube_320_jpg", (238, 238, 210), (118, 150, 86), 320, 290, 210, False, 72),
        ("dark_slate_560", (142, 148, 160), (74, 80, 92), 560, 300, 170, False, None),
        ("wood_textured_600", (224, 200, 168), (144, 100, 66), 600, 340, 140, True, None),
        ("large_800_bw", (250, 250, 250), (165, 165, 165), 800, 280, 110, False, None),
    ],
)
def test_detect_board_across_themes_and_sizes(
    qapp, name, light_rgb, dark_rgb, board_px, bx, by, wood, jpeg
):
    board_img = render_board_bgr(
        SAMPLE_FENS[0],
        board_px=board_px,
        style="cburnett",
        light_rgb=light_rgb,
        dark_rgb=dark_rgb,
        highlights=[(6, 4), (4, 4)],
        draw_coords=True,
        wood_texture=wood,
        jpeg_quality=jpeg,
    )
    screen = embed_board_in_desktop(board_img, screen_w=1920, screen_h=1080, board_x=bx, board_y=by)
    det = BoardDetector().detect(screen)
    assert det is not None, f"Failed to detect board for case {name}"
    assert det.confidence >= 0.65, f"Low confidence {det.confidence} for {name}"
    assert abs(det.rect.left - bx) <= 3.0, f"{name}: left {det.rect.left} vs {bx}"
    assert abs(det.rect.top - by) <= 3.0, f"{name}: top {det.rect.top} vs {by}"
    assert abs(det.rect.width - board_px) <= 4.0, f"{name}: width {det.rect.width} vs {board_px}"
    assert abs(det.rect.height - board_px) <= 4.0, f"{name}: height {det.rect.height} vs {board_px}"


def test_detect_dual_monitor_with_negative_offset(qapp):
    board_img = render_board_bgr(SAMPLE_FENS[1], board_px=520, style="merida")
    # Simulate 3840x1080 dual-monitor capture where left monitor starts at x=-1920
    screen = embed_board_in_desktop(board_img, screen_w=3840, screen_h=1080, board_x=2350, board_y=200)
    det = BoardDetector().detect(screen, offset_x=-1920, offset_y=0, monitor_index=0)
    assert det is not None
    expected_left = -1920 + 2350
    assert abs(det.rect.left - expected_left) <= 3.5
    assert abs(det.rect.top - 200) <= 3.5
    assert abs(det.rect.width - 520) <= 4.5


def test_verify_locked_board_snaps_small_shift_and_drops_when_gone(qapp):
    board_img = render_board_bgr(SAMPLE_FENS[1], board_px=512, style="cburnett")
    screen = embed_board_in_desktop(board_img, screen_w=1280, screen_h=800, board_x=220, board_y=120)
    detector = BoardDetector()
    det = detector.detect(screen)
    assert det is not None

    # Crop with 12px padding around a shifted (by 3px) board
    pad = 12
    shifted = embed_board_in_desktop(board_img, screen_w=1280, screen_h=800, board_x=223, board_y=118)
    x0, y0, w, h = det.rect.int_bounds()
    crop = shifted[y0 - pad : y0 + h + pad, x0 - pad : x0 + w + pad]
    verified = detector.verify_locked_board(crop, det.rect, pad_x=pad, pad_y=pad)
    assert verified is not None
    assert abs(verified.rect.left - 223) <= 2.5
    assert abs(verified.rect.top - 118) <= 2.5

    # Now replace board area with solid desktop -> must drop lock!
    blank = np.full_like(crop, 32)
    assert detector.verify_locked_board(blank, det.rect, pad_x=pad, pad_y=pad) is None


def test_manual_region_auto_snaps_to_exact_grid(qapp):
    board_img = render_board_bgr(SAMPLE_FENS[2], board_px=480, style="kosal")
    screen = embed_board_in_desktop(board_img, screen_w=1280, screen_h=800, board_x=300, board_y=140)
    # User drags a sloppy box with 25-35px extra margin around the board
    rl, rt, rw, rh = 270, 115, 545, 535
    region = screen[rt : rt + rh, rl : rl + rw]
    det = BoardDetector().detect_in_manual_region(region, region_left=rl, region_top=rt)
    assert det.source == "manual"
    assert abs(det.rect.left - 300) <= 3.5
    assert abs(det.rect.top - 140) <= 3.5
    assert abs(det.rect.width - 480) <= 4.5


def test_detect_highlighted_squares_finds_last_move(qapp):
    board_img = render_board_bgr(
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        board_px=512,
        light_rgb=(238, 238, 210),
        dark_rgb=(118, 150, 86),
        highlights=[(6, 4), (4, 4)],  # e2 and e4
    )
    hls = detect_highlighted_squares(board_img, (238, 238, 210), (118, 150, 86))
    assert set(hls[:2]) == {(6, 4), (4, 4)}


def test_negative_screens_produce_zero_false_positives():
    detector = BoardDetector()

    # 1. Plain dark IDE / empty screen
    dark = np.full((1080, 1920, 3), 28, dtype=np.uint8)
    assert detector.detect(dark) is None

    # 2. Excel-like uniform 10x10 white spreadsheet grid (NO checkerboard alternation!)
    sheet = np.full((1080, 1920, 3), 245, dtype=np.uint8)
    for i in range(12):
        cv2.line(sheet, (200 + i * 64, 150), (200 + i * 64, 150 + 11 * 64), (195, 195, 195), 1)
        cv2.line(sheet, (200, 150 + i * 64), (200 + 11 * 64, 150 + i * 64), (195, 195, 195), 1)
    assert detector.detect(sheet) is None

    # 3. Random noise
    rng = np.random.default_rng(123)
    noise = rng.integers(0, 256, size=(720, 1280, 3), dtype=np.uint8)
    assert detector.detect(noise) is None
