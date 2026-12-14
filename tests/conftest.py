"""Shared fixtures and realistic synthetic chessboard/desktop renderers for tests."""

from __future__ import annotations

import os
import re
from pathlib import Path
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if os.name == "nt" and "WINDIR" in os.environ:
    # Qt's offscreen plugin otherwise renders placeholders for every glyph.
    os.environ.setdefault("QT_QPA_FONTDIR", str(Path(os.environ["WINDIR"]) / "Fonts"))

import chess
import cv2
import numpy as np
import pytest
from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QApplication

PROJ_ROOT = Path(__file__).resolve().parent.parent
TRAINING_SETS_DIR = PROJ_ROOT / "assets" / "training_sets"
MODEL_PATH = PROJ_ROOT / "assets" / "models" / "piece_classifier.onnx"
STOCKFISH_PATH = PROJ_ROOT / "assets" / "engine" / "stockfish.exe"

PIECE_TO_SVG = {
    "P": "wP", "N": "wN", "B": "wB", "R": "wR", "Q": "wQ", "K": "wK",
    "p": "bP", "n": "bN", "b": "bB", "r": "bR", "q": "bQ", "k": "bK",
}

_SVG_CACHE: dict[tuple[str, str, int], np.ndarray] = {}


@pytest.fixture(autouse=True)
def isolate_shortcuts(monkeypatch):
    """Never claim desktop shortcuts, even in tests of the Qt hotkey sink."""
    from chess_overlay.ui import hotkeys

    monkeypatch.setattr(hotkeys, "_USER32", Mock())


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


_HEX8_STOP_RE = re.compile(r'stop-color="#([0-9a-fA-F]{6})([0-9a-fA-F]{2})"')
_HEX8_ATTR_RE = re.compile(r'(fill|stroke)="#([0-9a-fA-F]{6})([0-9a-fA-F]{2})"')
_HREF_RE = re.compile(r'(?<!xlink:)href="#')


def _preprocess_svg_bytes(svg_bytes: bytes) -> bytes:
    text = svg_bytes.decode("utf-8", errors="ignore")
    if 'href="#' in text and 'xlink:href' not in text:
        if 'xmlns:xlink' not in text:
            text = text.replace("<svg ", '<svg xmlns:xlink="http://www.w3.org/1999/xlink" ', 1)
        text = _HREF_RE.sub('xlink:href="#', text)
    text = _HEX8_STOP_RE.sub(
        lambda m: f'stop-color="#{m.group(1)}" stop-opacity="{int(m.group(2), 16) / 255.0:.4f}"', text
    )
    text = _HEX8_ATTR_RE.sub(
        lambda m: f'{m.group(1)}="#{m.group(2)}" {m.group(1)}-opacity="{int(m.group(3), 16) / 255.0:.4f}"', text
    )
    return text.encode("utf-8")


def _render_svg_rgba(svg_path: Path, size: int) -> np.ndarray:
    key = (str(svg_path), svg_path.name, size)
    if key in _SVG_CACHE:
        return _SVG_CACHE[key]
    raw = _preprocess_svg_bytes(svg_path.read_bytes())
    renderer = QSvgRenderer(QByteArray(raw))
    assert renderer.isValid(), f"Invalid SVG: {svg_path}"
    img = QImage(size, size, QImage.Format.Format_RGBA8888)
    img.fill(Qt.GlobalColor.transparent)
    painter = QPainter(img)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    vb = renderer.viewBoxF()
    if vb.width() > 0 and vb.height() > 0:
        scale = min(size / vb.width(), size / vb.height())
        w, h = vb.width() * scale, vb.height() * scale
        rect = QRectF((size - w) / 2.0, (size - h) / 2.0, w, h)
    else:
        rect = QRectF(0, 0, size, size)
    renderer.render(painter, rect)
    painter.end()
    arr = np.frombuffer(img.constBits(), dtype=np.uint8).reshape((size, size, 4)).copy()
    _SVG_CACHE[key] = arr
    return arr


def render_board_bgr(
    fen: str,
    board_px: int = 512,
    style: str = "cburnett",
    split: str = "train",
    light_rgb: tuple[int, int, int] = (238, 238, 210),
    dark_rgb: tuple[int, int, int] = (118, 150, 86),
    white_at_bottom: bool = True,
    highlights: list[tuple[int, int]] | None = None,
    highlight_rgb: tuple[int, int, int] = (246, 246, 105),
    check_rc: tuple[int, int] | None = None,
    legal_dots: list[tuple[int, int]] | None = None,
    draw_coords: bool = True,
    wood_texture: bool = False,
    jpeg_quality: int | None = None,
) -> np.ndarray:
    """Render a realistic 8x8 chessboard BGR image from any FEN and real SVG piece set."""
    _ = QApplication.instance() or QApplication([])
    board = chess.Board(fen)
    style_dir = TRAINING_SETS_DIR / split / style
    assert style_dir.exists(), f"Missing style dir: {style_dir}"

    canvas = np.zeros((board_px, board_px, 3), dtype=np.float32)
    sq_f = board_px / 8.0
    hl_set = set(highlights or [])
    dot_set = set(legal_dots or [])

    files = "abcdefgh" if white_at_bottom else "hgfedcba"
    ranks = "87654321" if white_at_bottom else "12345678"

    for r in range(8):
        y0 = int(round(r * sq_f))
        y1 = int(round((r + 1) * sq_f))
        for c in range(8):
            x0 = int(round(c * sq_f))
            x1 = int(round((c + 1) * sq_f))
            ch_h, ch_w = y1 - y0, x1 - x0
            base = np.array(light_rgb if (r + c) % 2 == 0 else dark_rgb, dtype=np.float32)
            tile = np.broadcast_to(base.reshape(1, 1, 3), (ch_h, ch_w, 3)).copy()

            if wood_texture:
                ys = np.arange(ch_h, dtype=np.float32)
                grain = np.sin(ys * 0.25 + (r + c) * 0.7) * 6.0
                tile += grain.reshape(ch_h, 1, 1)

            if (r, c) in hl_set:
                hl = np.array(highlight_rgb, dtype=np.float32).reshape(1, 1, 3)
                tile = tile * 0.50 + hl * 0.50

            if check_rc == (r, c):
                yy, xx = np.mgrid[0:ch_h, 0:ch_w].astype(np.float32)
                dist = np.sqrt((xx - ch_w / 2.0) ** 2 + (yy - ch_h / 2.0) ** 2) / (ch_w * 0.55)
                alpha = np.clip(1.0 - dist, 0.0, 1.0) ** 1.4 * 0.8
                red = np.array([235.0, 35.0, 35.0], dtype=np.float32).reshape(1, 1, 3)
                tile = tile * (1.0 - alpha[:, :, None]) + red * alpha[:, :, None]

            if draw_coords and (c == 0 or r == 7):
                tile_u8 = np.clip(tile, 0, 255).astype(np.uint8)
                txt_col = dark_rgb if (r + c) % 2 == 0 else light_rgb
                if c == 0:
                    cv2.putText(tile_u8, ranks[r], (3, max(11, int(ch_h * 0.22))), cv2.FONT_HERSHEY_SIMPLEX, max(0.28, ch_h / 180.0), txt_col, 1, cv2.LINE_AA)
                if r == 7:
                    cv2.putText(tile_u8, files[c], (max(2, ch_w - int(ch_w * 0.22)), ch_h - 4), cv2.FONT_HERSHEY_SIMPLEX, max(0.28, ch_h / 180.0), txt_col, 1, cv2.LINE_AA)
                tile = tile_u8.astype(np.float32)

            if (r, c) in dot_set:
                ov = tile.copy()
                cv2.circle(ov, (ch_w // 2, ch_h // 2), max(4, int(min(ch_w, ch_h) * 0.16)), (20, 20, 20), -1, cv2.LINE_AA)
                tile = tile * 0.78 + ov * 0.22

            # Piece placement
            file_idx = c if white_at_bottom else 7 - c
            rank_idx = (7 - r) if white_at_bottom else r
            piece = board.piece_at(chess.square(file_idx, rank_idx))
            if piece is not None:
                sym = piece.symbol()
                psz = max(16, int(round(min(ch_w, ch_h) * 0.90)))
                rgba = _render_svg_rgba(style_dir / f"{PIECE_TO_SVG[sym]}.svg", psz)
                px0 = (ch_w - psz) // 2
                py0 = (ch_h - psz) // 2
                a = rgba[:, :, 3:4].astype(np.float32) / 255.0
                rgb = rgba[:, :, :3].astype(np.float32)
                tile[py0 : py0 + psz, px0 : px0 + psz] = (
                    tile[py0 : py0 + psz, px0 : px0 + psz] * (1.0 - a) + rgb * a
                )

            canvas[y0:y1, x0:x1] = tile

    rgb_u8 = np.clip(canvas, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
    if jpeg_quality is not None:
        ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
        if ok:
            bgr = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return bgr


def embed_board_in_desktop(
    board_bgr: np.ndarray,
    screen_w: int = 1920,
    screen_h: int = 1080,
    board_x: int = 380,
    board_y: int = 160,
    dark_ui: bool = True,
) -> np.ndarray:
    """Place a rendered chessboard inside a cluttered synthetic browser/desktop screenshot."""
    bg_col = (34, 30, 26) if dark_ui else (244, 244, 246)
    screen = np.full((screen_h, screen_w, 3), bg_col, dtype=np.uint8)

    # Browser tab bar + address bar at top
    bar_col = (48, 44, 40) if dark_ui else (225, 228, 234)
    cv2.rectangle(screen, (0, 0), (screen_w, 84), bar_col, -1)
    cv2.line(screen, (0, 84), (screen_w, 84), (72, 68, 64), 1)
    for i in range(6):
        cv2.rectangle(screen, (14 + i * 180, 10), (180 + i * 180, 38), (64, 58, 52), -1)

    # Left navigation sidebar
    cv2.rectangle(screen, (0, 85), (210, screen_h - 44), (26, 23, 20) if dark_ui else (235, 237, 242), -1)
    for y in range(120, screen_h - 100, 48):
        cv2.rectangle(screen, (20, y), (185, y + 26), (52, 48, 44) if dark_ui else (210, 214, 222), -1)

    # Right move-list & chat panel
    rx0 = max(board_x + board_bgr.shape[1] + 36, screen_w - 420)
    if rx0 < screen_w - 60:
        cv2.rectangle(screen, (rx0, 110), (screen_w - 24, screen_h - 70), (42, 38, 34) if dark_ui else (232, 235, 240), -1)
        for idx, y in enumerate(range(140, screen_h - 110, 28)):
            txt = f"{idx + 1}. e4 e5  Nf3 Nc6"
            cv2.putText(screen, txt, (rx0 + 16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (190, 195, 205), 1, cv2.LINE_AA)

    # Windows taskbar at bottom
    cv2.rectangle(screen, (0, screen_h - 42), (screen_w, screen_h), (22, 20, 18), -1)

    # Subtle outer board frame/border (1px) like Chess.com / Lichess
    bh, bw = board_bgr.shape[:2]
    cv2.rectangle(screen, (board_x - 2, board_y - 2), (board_x + bw + 1, board_y + bh + 1), (18, 18, 18), 2)
    screen[board_y : board_y + bh, board_x : board_x + bw] = board_bgr
    return screen
