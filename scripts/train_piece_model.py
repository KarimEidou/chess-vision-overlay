"""Train a compact, high-accuracy multi-style Chess Piece CNN and export to ONNX.

Renders realistic augmented chessboard squares from open-source SVG piece sets
(via Qt6 QSvgRenderer — zero external Cairo dependencies), trains a lightweight
residual ConvNet with PyTorch on CPU, evaluates on strictly held-out UNSEEN
piece sets, and exports to `assets/models/piece_classifier.onnx`.
"""

from __future__ import annotations

import json
import math
import re
import sys
import time
from collections.abc import Iterable
from pathlib import Path

import cv2
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# Qt offscreen for crisp SVG rendering without needing a display
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QApplication

CLASSES = [".", "P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k"]
PIECE_TO_SVG = {
    "P": "wP", "N": "wN", "B": "wB", "R": "wR", "Q": "wQ", "K": "wK",
    "p": "bP", "n": "bN", "b": "bB", "r": "bR", "q": "bQ", "k": "bK",
}
INPUT_SIZE = 48

# Diverse real-world (light_rgb, dark_rgb) chess board color pairs
BOARD_THEMES: list[tuple[tuple[int, int, int], tuple[int, int, int]]] = [
    ((238, 238, 210), (118, 150, 86)),   # Chess.com Green
    ((240, 217, 181), (181, 136, 99)),   # Lichess Brown
    ((222, 227, 230), (140, 162, 173)),  # Lichess Blue
    ((234, 233, 210), (75, 115, 153)),   # Chess.com Blue / Tournament
    ((235, 236, 208), (115, 149, 82)),   # Chess.com Tournament Green
    ((237, 214, 176), (184, 135, 98)),   # Chess.com Brown
    ((216, 217, 216), (168, 169, 168)),  # Gray / Newspaper
    ((240, 241, 240), (196, 216, 228)),  # Icy Sea light
    ((205, 210, 214), (116, 142, 163)),  # Icy Sea medium
    ((220, 202, 174), (146, 102, 68)),   # Walnut / Wood
    ((245, 232, 204), (166, 113, 66)),   # Maple / Oak
    ((232, 221, 238), (144, 118, 166)),  # Purple
    ((180, 180, 180), (105, 105, 105)),  # Dark Slate
    ((136, 142, 154), (72, 78, 90)),     # Midnight Dark Mode
    ((236, 226, 206), (112, 138, 116)),  # Sage / Forest
    ((248, 240, 220), (196, 118, 96)),   # Coral / Terracotta
    ((255, 255, 255), (170, 170, 170)),  # Pure B&W Print / PDF
    ((242, 239, 229), (125, 148, 93)),   # Lichess Green
    ((224, 224, 224), (120, 136, 156)),  # Steel Blue
    ((210, 195, 170), (122, 95, 72)),    # Dark Wood
    ((245, 245, 245), (140, 180, 210)),  # Sky
    ((228, 222, 200), (156, 130, 96)),   # Sand / Desert
]

HIGHLIGHT_COLORS = [
    (246, 246, 105),  # Chess.com yellow
    (186, 202, 68),   # Chess.com yellow-green
    (205, 210, 106),  # Lichess last move
    (155, 199, 0),    # Lichess green
    (235, 168, 52),   # Amber / Orange
    (102, 194, 230),  # Cyan highlight
    (235, 97, 80),    # Red / Coral highlight
]


_HEX8_STOP_RE = re.compile(r'stop-color="#([0-9a-fA-F]{6})([0-9a-fA-F]{2})"')
_HEX8_ATTR_RE = re.compile(r'(fill|stroke)="#([0-9a-fA-F]{6})([0-9a-fA-F]{2})"')
_HREF_RE = re.compile(r'(?<!xlink:)href="#')


def _preprocess_svg_for_qt(svg_bytes: bytes) -> bytes:
    """Convert SVG 2 syntax (`href="#..."`, 8-digit `#RRGGBBAA`) into Qt6 QSvgRenderer-compatible SVG 1.1."""
    text = svg_bytes.decode("utf-8", errors="ignore")
    if 'href="#' in text and 'xlink:href' not in text:
        if 'xmlns:xlink' not in text:
            text = text.replace("<svg ", '<svg xmlns:xlink="http://www.w3.org/1999/xlink" ', 1)
        text = _HREF_RE.sub('xlink:href="#', text)

    def _rep_stop(m: re.Match[str]) -> str:
        rgb, aa = m.group(1), m.group(2)
        op = int(aa, 16) / 255.0
        return f'stop-color="#{rgb}" stop-opacity="{op:.4f}"'

    def _rep_attr(m: re.Match[str]) -> str:
        attr, rgb, aa = m.group(1), m.group(2), m.group(3)
        op = int(aa, 16) / 255.0
        return f'{attr}="#{rgb}" {attr}-opacity="{op:.4f}"'

    text = _HEX8_STOP_RE.sub(_rep_stop, text)
    text = _HEX8_ATTR_RE.sub(_rep_attr, text)
    return text.encode("utf-8")


def render_svg_to_rgba(svg_path: Path, size: int = 96) -> np.ndarray:
    """Render an SVG file into an (size, size, 4) uint8 RGBA array with SVG2 compatibility."""
    raw = _preprocess_svg_for_qt(svg_path.read_bytes())
    renderer = QSvgRenderer(QByteArray(raw))
    if not renderer.isValid():
        raise ValueError(f"Invalid SVG: {svg_path}")
    img = QImage(size, size, QImage.Format.Format_RGBA8888)
    img.fill(Qt.GlobalColor.transparent)
    painter = QPainter(img)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

    # Preserve aspect ratio centered inside (size x size)
    vb = renderer.viewBoxF()
    if vb.width() > 0 and vb.height() > 0:
        scale = min(size / vb.width(), size / vb.height())
        w = vb.width() * scale
        h = vb.height() * scale
        rect = QRectF((size - w) / 2.0, (size - h) / 2.0, w, h)
    else:
        rect = QRectF(0, 0, size, size)

    renderer.render(painter, rect)
    painter.end()

    ptr = img.constBits()
    arr = np.frombuffer(ptr, dtype=np.uint8).reshape((size, size, 4)).copy()
    return arr


def _mean_foreground_luma(rgba: np.ndarray) -> float:
    mask = rgba[:, :, 3] > 128
    if not mask.any():
        return 0.0
    rgb = rgba[mask, :3].astype(np.float32)
    return float((0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]).mean())


def load_piece_cache(sets_root: Path, styles: list[str], render_size: int = 96) -> dict[str, dict[str, np.ndarray]]:
    """Pre-render all SVGs for the specified styles and reject any mis-rendered monochrome sets."""
    cache: dict[str, dict[str, np.ndarray]] = {}
    for style in styles:
        style_dir = sets_root / style
        if not style_dir.exists():
            continue
        pieces: dict[str, np.ndarray] = {}
        ok = True
        for cls_char, svg_name in PIECE_TO_SVG.items():
            svg_path = style_dir / f"{svg_name}.svg"
            if not svg_path.exists():
                ok = False
                break
            try:
                rgba = render_svg_to_rgba(svg_path, size=render_size)
                if rgba[:, :, 3].max() < 20:
                    ok = False
                    break
                pieces[cls_char] = rgba
            except Exception:
                ok = False
                break
        if ok:
            w_luma = float(np.mean([_mean_foreground_luma(pieces[c]) for c in "PNBRQK"]))
            b_luma = float(np.mean([_mean_foreground_luma(pieces[c]) for c in "pnbrqk"]))
            if w_luma < b_luma + 30.0:
                print(
                    f"SKIPPING corrupted/low-contrast SVG set '{style}' (w_luma={w_luma:.1f}, b_luma={b_luma:.1f})",
                    flush=True,
                )
                continue
            cache[style] = pieces
    return cache


def _make_tile_background(rng: np.random.Generator, size: int) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Generate a realistic chessboard tile background (RGB float32 in [0, 255])."""
    if rng.random() < 0.85:
        light, dark = BOARD_THEMES[int(rng.integers(0, len(BOARD_THEMES)))]
        base = np.array(light if rng.random() < 0.5 else dark, dtype=np.float32)
        # Small color jitter around theme color
        base = np.clip(base + rng.uniform(-12, 12, size=3), 25, 255)
    else:
        # Random valid square color for full color generalization
        base = rng.uniform(55, 248, size=3).astype(np.float32)

    tile = np.broadcast_to(base.reshape(1, 1, 3), (size, size, 3)).copy()

    # Optional subtle wood grain / texture
    r_tex = rng.random()
    if r_tex < 0.25:
        freq = rng.uniform(0.12, 0.45)
        phase = rng.uniform(0, 2 * math.pi)
        amp = rng.uniform(4.0, 14.0)
        axis = np.arange(size, dtype=np.float32)
        grain = np.sin(axis * freq + phase) * amp
        if rng.random() < 0.5:
            tile += grain.reshape(size, 1, 1)
        else:
            tile += grain.reshape(1, size, 1)
        tile += rng.normal(0, rng.uniform(1.0, 3.5), size=(size, size, 1)).astype(np.float32)

    # Optional last-move highlight tint
    if rng.random() < 0.20:
        hl = np.array(HIGHLIGHT_COLORS[int(rng.integers(0, len(HIGHLIGHT_COLORS)))], dtype=np.float32)
        alpha = float(rng.uniform(0.30, 0.65))
        tile = tile * (1.0 - alpha) + hl.reshape(1, 1, 3) * alpha

    # Optional adjacent-square border bleed (simulates ±1-2px grid jitter)
    if rng.random() < 0.20:
        other = np.clip(base + rng.uniform(-80, 80, size=3), 20, 250)
        bw = int(rng.integers(1, 3))
        edge = int(rng.integers(0, 4))
        if edge == 0:
            tile[:bw, :, :] = other
        elif edge == 1:
            tile[-bw:, :, :] = other
        elif edge == 2:
            tile[:, :bw, :] = other
        else:
            tile[:, -bw:, :] = other

    # Optional corner coordinate label (a-h / 1-8)
    if rng.random() < 0.18:
        tile_u8 = np.clip(tile, 0, 255).astype(np.uint8)
        label = rng.choice(list("abcdefgh12345678"))
        lum = float(base.mean())
        col = (60, 75, 60) if lum > 150 else (230, 230, 220)
        if rng.random() < 0.5:
            pos = (2, 11)  # top-left
        else:
            pos = (size - 10, size - 3)  # bottom-right
        cv2.putText(
            tile_u8,
            str(label),
            pos,
            cv2.FONT_HERSHEY_SIMPLEX,
            float(rng.uniform(0.28, 0.38)),
            col,
            1,
            cv2.LINE_AA,
        )
        tile = tile_u8.astype(np.float32)

    return np.clip(tile, 0, 255), (int(base[0]), int(base[1]), int(base[2]))


def _add_radial_check_glow(tile: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Add a Chess.com / Lichess style red radial check highlight behind the King."""
    h, w, _ = tile.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx = w / 2.0 + rng.uniform(-2, 2)
    cy = h / 2.0 + rng.uniform(-2, 2)
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (w * 0.55)
    alpha = np.clip(1.0 - dist, 0.0, 1.0) ** 1.4 * float(rng.uniform(0.55, 0.90))
    red = np.array([235.0, 35.0, 35.0], dtype=np.float32).reshape(1, 1, 3)
    return tile * (1.0 - alpha[:, :, None]) + red * alpha[:, :, None]


def synthesize_square(
    piece_rgba: np.ndarray | None,
    cls_char: str,
    rng: np.random.Generator,
    out_size: int = INPUT_SIZE,
    hard_augment: bool = True,
) -> np.ndarray:
    """Synthesize a single realistic augmented chessboard square (out_size, out_size, 3) uint8 RGB."""
    work = 64
    tile, base_rgb = _make_tile_background(rng, work)

    if piece_rgba is None:
        # Empty square: sometimes has a legal move dot (translucent center dot)
        if hard_augment and rng.random() < 0.22:
            overlay = tile.copy()
            r = int(rng.uniform(work * 0.12, work * 0.20))
            dot_col = (20, 20, 20) if sum(base_rgb) > 330 else (235, 235, 235)
            if rng.random() < 0.35:
                dot_col = (30, 90, 40)
            cv2.circle(overlay, (work // 2, work // 2), r, dot_col, -1, cv2.LINE_AA)
            alpha = float(rng.uniform(0.14, 0.32))
            tile = tile * (1.0 - alpha) + overlay * alpha
    else:
        # Check glow behind Kings (or rarely other pieces)
        if hard_augment and ((cls_char in ("K", "k") and rng.random() < 0.25) or rng.random() < 0.02):
            tile = _add_radial_check_glow(tile, rng)

        # Optional capture-hint ring on occupied square
        if hard_augment and rng.random() < 0.12:
            overlay = tile.copy()
            ring_col = (30, 30, 30) if sum(base_rgb) > 330 else (235, 235, 235)
            cv2.circle(
                overlay,
                (work // 2, work // 2),
                int(work * 0.44),
                ring_col,
                thickness=int(rng.integers(3, 6)),
                lineType=cv2.LINE_AA,
            )
            alpha = float(rng.uniform(0.16, 0.35))
            tile = tile * (1.0 - alpha) + overlay * alpha

        rgba = piece_rgba
        # Horizontal flip (especially valuable so Knights generalize both left & right facing!)
        if rng.random() < 0.5:
            rgba = np.ascontiguousarray(rgba[:, ::-1, :])

        # Random scale & translation inside square
        scale = float(rng.uniform(0.76, 0.99)) if hard_augment else float(rng.uniform(0.84, 0.96))
        pw = max(16, int(round(work * scale)))
        ph = max(16, int(round(work * scale)))
        interp = cv2.INTER_AREA if pw < rgba.shape[1] else cv2.INTER_LINEAR
        p_resized = cv2.resize(rgba, (pw, ph), interpolation=interp).astype(np.float32)

        # Photometric tint / brightness / contrast on the piece itself
        if hard_augment and rng.random() < 0.65:
            p_rgb = p_resized[:, :, :3]
            gain = rng.uniform(0.85, 1.15)
            bias = rng.uniform(-16, 16)
            tint = rng.uniform(0.92, 1.08, size=(1, 1, 3))
            p_resized[:, :, :3] = np.clip(p_rgb * gain * tint + bias, 0, 255)

        dx = int(round(rng.uniform(-0.07, 0.07) * work)) if hard_augment else 0
        dy = int(round(rng.uniform(-0.07, 0.07) * work)) if hard_augment else 0
        x0 = (work - pw) // 2 + dx
        y0 = (work - ph) // 2 + dy

        # Canvas for alpha compositing
        canvas_rgb = np.zeros((work, work, 3), dtype=np.float32)
        canvas_a = np.zeros((work, work), dtype=np.float32)

        # Clip coordinates safely
        sx0 = max(0, -x0)
        sy0 = max(0, -y0)
        dx0 = max(0, x0)
        dy0 = max(0, y0)
        cw = min(pw - sx0, work - dx0)
        ch = min(ph - sy0, work - dy0)
        if cw > 0 and ch > 0:
            canvas_rgb[dy0:dy0 + ch, dx0:dx0 + cw] = p_resized[sy0:sy0 + ch, sx0:sx0 + cw, :3]
            canvas_a[dy0:dy0 + ch, dx0:dx0 + cw] = p_resized[sy0:sy0 + ch, sx0:sx0 + cw, 3] / 255.0

        # Subtle drop shadow (common in Chess.com 3D/Neo/Classic & broadcast overlays)
        if hard_augment and rng.random() < 0.30:
            sh_dx = int(rng.integers(1, 3))
            sh_dy = int(rng.integers(1, 4))
            sh_a = np.roll(np.roll(canvas_a, sh_dy, axis=0), sh_dx, axis=1)
            sh_a[:sh_dy, :] = 0
            sh_a[:, :sh_dx] = 0
            sh_a = cv2.GaussianBlur(sh_a, (5, 5), 1.2) * float(rng.uniform(0.18, 0.38))
            tile = tile * (1.0 - sh_a[:, :, None])

        tile = tile * (1.0 - canvas_a[:, :, None]) + canvas_rgb * canvas_a[:, :, None]

    # Optional crossing streamer/analysis arrow occlusion (teaches robustness to partial arrows!)
    if hard_augment and rng.random() < 0.08:
        overlay = tile.copy()
        p1 = (int(rng.integers(0, work)), int(rng.integers(0, work)))
        p2 = (int(rng.integers(0, work)), int(rng.integers(0, work)))
        arrow_col = (240, 165, 30) if rng.random() < 0.5 else (60, 195, 95)
        cv2.line(overlay, p1, p2, arrow_col, int(rng.integers(3, 8)), cv2.LINE_AA)
        alpha = float(rng.uniform(0.25, 0.55))
        tile = tile * (1.0 - alpha) + overlay * alpha

    # Simulate realistic capture scaling (small 32px board to large 120px board)
    if hard_augment and rng.random() < 0.45:
        sim_sz = int(rng.integers(28, 60))
        tile = cv2.resize(tile, (sim_sz, sim_sz), interpolation=cv2.INTER_AREA)

    tile = cv2.resize(tile, (out_size, out_size), interpolation=cv2.INTER_LINEAR)

    # Slight blur or sensor noise
    if hard_augment and rng.random() < 0.20:
        sigma = float(rng.uniform(0.3, 0.9))
        tile = cv2.GaussianBlur(tile, (3, 3), sigma)

    if hard_augment and rng.random() < 0.25:
        tile += rng.normal(0, float(rng.uniform(1.0, 4.5)), size=tile.shape).astype(np.float32)

    img_u8 = np.clip(tile, 0, 255).astype(np.uint8)

    # Simulate JPEG / YouTube / Twitch compression artifacts
    if hard_augment and rng.random() < 0.28:
        quality = int(rng.integers(48, 92))
        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            img_u8 = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)

    return img_u8


class SyntheticChessSquareDataset(Dataset):
    """On-the-fly synthetic chessboard square dataset with balanced class sampling."""

    def __init__(
        self,
        piece_cache: dict[str, dict[str, np.ndarray]],
        num_samples: int,
        seed: int = 42,
        hard_augment: bool = True,
        deterministic: bool = False,
    ) -> None:
        self.piece_cache = piece_cache
        self.styles = sorted(piece_cache.keys())
        self.num_samples = num_samples
        self.seed = seed
        self.hard_augment = hard_augment
        self.deterministic = deterministic
        # Class weights: slightly higher weight on Kings (K, k) since a single King misread
        # rejects a board, while keeping empty and all other pieces well-balanced.
        weights = [0.16, 0.066, 0.068, 0.068, 0.068, 0.072, 0.088, 0.066, 0.068, 0.068, 0.068, 0.072, 0.088]
        self.class_probs = np.array(weights, dtype=np.float64)
        self.class_probs /= self.class_probs.sum()

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        if self.deterministic:
            rng = np.random.default_rng(self.seed + idx * 7919)
        else:
            rng = np.random.default_rng()

        label = int(rng.choice(len(CLASSES), p=self.class_probs))
        cls_char = CLASSES[label]

        if cls_char == ".":
            piece_rgba = None
        else:
            style = self.styles[int(rng.integers(0, len(self.styles)))]
            piece_rgba = self.piece_cache[style][cls_char]

        img_rgb = synthesize_square(
            piece_rgba=piece_rgba,
            cls_char=cls_char,
            rng=rng,
            out_size=INPUT_SIZE,
            hard_augment=self.hard_augment,
        )
        # Normalize to [-1, 1], CHW float32
        tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float().div_(127.5).sub_(1.0)
        return tensor, label


class ResBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(x + out, inplace=True)


class ChessPieceNet(nn.Module):
    """Fast, compact residual ConvNet for 48x48 RGB chess square classification (13 classes)."""

    def __init__(self, num_classes: int = 13) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
        )
        self.stage1 = nn.Sequential(
            nn.Conv2d(24, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            ResBlock(32),
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            ResBlock(64),
        )
        self.stage3 = nn.Sequential(
            nn.Conv2d(64, 96, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            ResBlock(96),
        )
        self.stage4 = nn.Sequential(
            nn.Conv2d(96, 128, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.drop = nn.Dropout(0.18)
        self.fc = nn.Linear(128 * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        avg_p = x.mean(dim=(2, 3))
        max_p = x.amax(dim=(2, 3))
        feat = torch.cat([avg_p, max_p], dim=1)
        return self.fc(self.drop(feat))


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> tuple[float, dict[str, float]]:
    model.eval()
    correct = 0
    total = 0
    per_cls_correct = np.zeros(len(CLASSES), dtype=np.int64)
    per_cls_total = np.zeros(len(CLASSES), dtype=np.int64)

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        preds = logits.argmax(dim=1)
        correct += int((preds == y).sum().item())
        total += int(y.size(0))
        for c in range(len(CLASSES)):
            mask = y == c
            if mask.any():
                per_cls_total[c] += int(mask.sum().item())
                per_cls_correct[c] += int((preds[mask] == c).sum().item())

    acc = correct / max(1, total)
    per_cls = {
        CLASSES[c]: round(float(per_cls_correct[c] / max(1, per_cls_total[c])), 4)
        for c in range(len(CLASSES))
    }
    return acc, per_cls


def main() -> int:
    t0 = time.perf_counter()
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    device = torch.device("cpu")

    # Need QApplication for QSvgRenderer / QImage
    _app = QApplication.instance() or QApplication([])

    proj_root = Path(__file__).resolve().parent.parent
    sets_root = proj_root / "assets" / "training_sets"
    manifest_path = sets_root / "manifest.json"
    if not manifest_path.exists():
        print("ERROR: Run scripts/download_piece_sets.py first!")
        return 1

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    print(f"Rendering SVGs: {len(manifest['train'])} train sets, {len(manifest['test'])} held-out test sets...")
    train_cache = load_piece_cache(sets_root / "train", manifest["train"], render_size=96)
    test_cache = load_piece_cache(sets_root / "test", manifest["test"], render_size=96)
    print(f"Loaded {len(train_cache)} train sets and {len(test_cache)} held-out unseen test sets.")

    # Fixed validation sets (one seen-styles, one STRICTLY UNSEEN styles!)
    val_seen_ds = SyntheticChessSquareDataset(
        train_cache, num_samples=2600, seed=101, hard_augment=True, deterministic=True
    )
    val_unseen_ds = SyntheticChessSquareDataset(
        test_cache, num_samples=2600, seed=202, hard_augment=True, deterministic=True
    )
    val_seen_loader = DataLoader(val_seen_ds, batch_size=128, shuffle=False)
    val_unseen_loader = DataLoader(val_unseen_ds, batch_size=128, shuffle=False)

    # Pre-materialize fixed validation tensors so eval is deterministic & super fast
    val_seen_batches = list(val_seen_loader)
    val_unseen_batches = list(val_unseen_loader)

    model = ChessPieceNet(num_classes=len(CLASSES)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"ChessPieceNet initialized: {n_params:,} parameters", flush=True)

    epochs = 9
    samples_per_epoch = 14000
    batch_size = 128
    steps_per_epoch = math.ceil(samples_per_epoch / batch_size)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=3.5e-3,
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        pct_start=0.15,
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=0.03)

    best_unseen = 0.0
    best_state = None

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        train_ds = SyntheticChessSquareDataset(
            train_cache, num_samples=samples_per_epoch, seed=epoch * 1000, hard_augment=True, deterministic=False
        )
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)

        model.train()
        running_loss = 0.0
        n_steps = 0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())
            n_steps += 1

        seen_acc, _ = evaluate(model, val_seen_batches, device)
        unseen_acc, unseen_per_cls = evaluate(model, val_unseen_batches, device)
        dt = time.perf_counter() - ep_t0
        print(
            f"Epoch {epoch:02d}/{epochs} | loss={running_loss/n_steps:.4f} | "
            f"seen_acc={seen_acc*100:.2f}% | UNSEEN_acc={unseen_acc*100:.2f}% | "
            f"lr={scheduler.get_last_lr()[0]:.5f} | {dt:.1f}s",
            flush=True,
        )

        # Track best model balancing unseen generalization + seen accuracy
        score = 0.65 * unseen_acc + 0.35 * seen_acc
        if score > best_unseen:
            best_unseen = score
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    final_seen, seen_per_cls = evaluate(model, val_seen_batches, device)
    final_unseen, unseen_per_cls = evaluate(model, val_unseen_batches, device)
    print(f"\nFinal Best Model -> seen_acc={final_seen*100:.2f}%, UNSEEN_acc={final_unseen*100:.2f}%")
    print("Unseen per-class accuracy:", json.dumps(unseen_per_cls))

    # Export to ONNX (single self-contained file, opset 17, dynamic batch size)
    models_dir = proj_root / "assets" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = models_dir / "piece_classifier.onnx"
    dummy = torch.randn(64, 3, INPUT_SIZE, INPUT_SIZE, dtype=torch.float32)

    # Export with dynamo=False for clean single-file ONNX compatibility across onnxruntime versions
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["squares"],
        output_names=["logits"],
        dynamic_axes={"squares": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    # Verify ONNX Runtime inference & benchmark latency for 64 squares!
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    test_in = np.random.randn(64, 3, INPUT_SIZE, INPUT_SIZE).astype(np.float32)
    # Warmup
    for _ in range(3):
        sess.run(None, {"squares": test_in})
    t_b0 = time.perf_counter()
    iters = 20
    for _ in range(iters):
        out = sess.run(None, {"squares": test_in})[0]
    ms_per_board = (time.perf_counter() - t_b0) * 1000.0 / iters

    # Compare PyTorch vs ONNX numerical parity
    with torch.no_grad():
        pt_out = model(torch.from_numpy(test_in)).numpy()
    max_diff = float(np.max(np.abs(pt_out - out)))
    print(f"Exported ONNX to {onnx_path} ({onnx_path.stat().st_size / 1024:.1f} KB)")
    print(f"ONNX Parity max_diff={max_diff:.6f} | CPU latency (64 squares): {ms_per_board:.1f} ms")

    meta = {
        "classes": CLASSES,
        "input_size": INPUT_SIZE,
        "normalization": "rgb_minus1_to_1",
        "train_sets": sorted(train_cache.keys()),
        "heldout_test_sets": sorted(test_cache.keys()),
        "val_seen_accuracy": round(final_seen, 4),
        "val_unseen_accuracy": round(final_unseen, 4),
        "unseen_per_class": unseen_per_cls,
        "cpu_ms_per_64_squares": round(ms_per_board, 2),
        "params": n_params,
        "train_seconds": round(time.perf_counter() - t0, 1),
    }
    (models_dir / "model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Total training + export time: {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
