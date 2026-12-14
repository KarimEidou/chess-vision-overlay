"""High-speed, bullet/blitz-ready capture -> vision -> state tracker -> Stockfish orchestrator.

Key properties:
  - Incremental dirty-square CNN (~5-10ms for 2 squares vs ~90-150ms full board) with full-64
    safety fallback whenever validation OR legal-continuation checks detect a non-legal jump.
  - True 2-frame pixel-level animation settling (~20ms) with bounded timeout (never commits
    mid-slide phantom moves or stalls indefinitely on hover jitter).
  - Zero-strobe anti-feedback cycle: never diffs composited overlay pixels against clean pixels
    on overlay-touched squares, snapshots composite_ref before diffing after settle/settings,
    and releases locks before emitting Qt signals.
"""

from __future__ import annotations

import ctypes
import logging
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from copy import deepcopy
from typing import Literal

import cv2
import mss.exception
import numpy as np
from PySide6.QtCore import QObject, Signal, Slot

from ..autoplay import Autoplay, NeedAlternatives, PositionMismatch, WindowsMouse
from ..capture.screen_capture import ScreenCapturer
from ..config import AppConfig, OverlayConfig, get_default_calibration_path
from ..engine.stockfish_engine import StockfishEngine
from ..models import (
    AnalysisResult,
    BoardDetection,
    BoardRect,
    PieceClassification,
    PipelineTelemetry,
    RecognizedState,
    uci_to_grid_coords,
)
from ..vision.board_detector import BoardDetector, detect_highlight_layers
from ..vision.piece_classifier import PieceClassifier
from ..vision.state_tracker import StateTracker, repair_king_anomalies, validate_raw_grid

logger = logging.getLogger(__name__)

PipelineMode = Literal["SEARCHING", "SCANNING_CLEAN", "WATCHING_LOCKED"]
ExcludedRectsProvider = Callable[[], Sequence[tuple[float, float, float, float]]]

# Windows high-resolution timer (1ms) so 60Hz (16.6ms) pacing isn't quantized to 15.6ms/31.2ms!
_WINMM = None
if sys.platform == "win32":
    try:
        _WINMM = ctypes.WinDLL("winmm")
        _WINMM.timeBeginPeriod.argtypes = [ctypes.c_uint]
        _WINMM.timeBeginPeriod.restype = ctypes.c_uint
        _WINMM.timeEndPeriod.argtypes = [ctypes.c_uint]
        _WINMM.timeEndPeriod.restype = ctypes.c_uint
    except Exception:
        _WINMM = None


def _to_thumb_128(bgr: np.ndarray) -> np.ndarray:
    """Fast 128x128 uint8 BGR thumbnail matching ScreenCapturer.capture_region_thumb()."""
    if bgr.shape[0] == 128 and bgr.shape[1] == 128:
        return bgr
    return cv2.resize(bgr, (128, 128), interpolation=cv2.INTER_LINEAR)


def compute_square_change_fractions(cur_bgr: np.ndarray, ref_bgr: np.ndarray, pixel_thr: int = 16) -> np.ndarray:
    """Return an (8, 8) float32 grid of per-square fraction of pixels differing by > pixel_thr.

    Accepts either full-resolution crops or pre-downsampled (128, 128, 3) thumbnails and
    uses an exact max-difference fast path for unchanged frames.
    """
    cur_s = _to_thumb_128(cur_bgr)
    ref_s = _to_thumb_128(ref_bgr)
    if cv2.norm(cur_s, ref_s, cv2.NORM_INF) <= pixel_thr:
        return np.zeros((8, 8), dtype=np.float32)
    if pixel_thr < 0:
        return np.ones((8, 8), dtype=np.float32)
    d = cv2.absdiff(cur_s, ref_s)
    stable = cv2.inRange(d, (0, 0, 0), (int(pixel_thr),) * 3)
    # Integral image at tile boundaries gives exact 16x16 counts.
    sums = cv2.integral(stable)[::16, ::16]
    strips = sums[1:] - sums[:-1]
    counts = strips[:, 1:] - strips[:, :-1]
    return 1.0 - counts.astype(np.float32) / (255 * 256)


def _has_valid_king_counts(grid: Sequence[Sequence[str]]) -> bool:
    """Fast check that a raw 8x8 grid has exactly one White King and one Black King."""
    wk = 0
    bk = 0
    for row in grid:
        for ch in row:
            if ch == "K":
                wk += 1
            elif ch == "k":
                bk += 1
    return wk == 1 and bk == 1


def _expand_king_dirty_indices(
    dirty_indices: list[int],
    prev_grid: Sequence[Sequence[str]] | None,
    exclude_mask: np.ndarray | None = None,
) -> list[int]:
    """Ensure both source and destination squares of any King move (or castling) are always
    classified together in the same incremental CNN batch, even if one square is a low-contrast
    White King on a light corner square under an overlay arrow."""
    if not dirty_indices or prev_grid is None or len(dirty_indices) > 10:
        return dirty_indices
    dirty_set = set(dirty_indices)
    extra: set[int] = set()
    for kr in range(8):
        for kc in range(8):
            if prev_grid[kr][kc] not in ("K", "k"):
                continue
            k_idx = kr * 8 + kc
            king_dirty = k_idx in dirty_set
            nbrs: list[tuple[int, int]] = []
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = kr + dr, kc + dc
                    if 0 <= nr < 8 and 0 <= nc < 8:
                        nbrs.append((nr, nc))
            if kr in (0, 7):
                for nc in (kc - 2, kc + 2, 0, 7):
                    if 0 <= nc < 8 and nc != kc and (kr, nc) not in nbrs:
                        nbrs.append((kr, nc))
            if king_dirty:
                for nr, nc in nbrs:
                    if exclude_mask is None or not bool(exclude_mask[nr, nc]):
                        extra.add(nr * 8 + nc)
            elif any((nr * 8 + nc) in dirty_set for nr, nc in nbrs):
                if exclude_mask is None or not bool(exclude_mask[kr, kc]):
                    extra.add(k_idx)
    if not extra:
        return dirty_indices
    merged = sorted(dirty_set | extra)
    return merged if len(merged) <= 14 else dirty_indices


def _is_global_brightness_shift(
    cur_thumb: np.ndarray,
    ref_thumb: np.ndarray,
    exclude_mask: np.ndarray | None = None,
    allow_unchanged_overlay: bool = False,
) -> bool:
    """Return True if a full-board change is purely a uniform brightness/gamma/MPO color shift
    (e.g. DWM composition vs Direct3D Flip-Model MPO toggle) with zero pieces actually moved.

    When `allow_unchanged_overlay=True` (steady WATCHING_LOCKED where both frames include our
    overlay), computes stats on `~exclude_mask` and takes `min(raw_diff, affine_matched_diff)`
    per pixel across all 64 squares — so an unchanged arrow over a dimmed board yields ~0 diff,
    while a real move played under the arrow STILL triggers even during a simultaneous MPO shift!
    """
    cur_u8 = _to_thumb_128(cur_thumb)
    ref_u8 = _to_thumb_128(ref_thumb)
    cur_s = cur_u8.astype(np.float32)
    ref_s = ref_u8.astype(np.float32)
    if exclude_mask is not None and bool(exclude_mask.any()):
        keep_sq = ~exclude_mask
        if not bool(keep_sq.any()):
            return False
        keep_px = np.repeat(np.repeat(keep_sq, 16, axis=0), 16, axis=1)
        cur_pts = cur_s[keep_px]
        ref_pts = ref_s[keep_px]
    else:
        cur_pts = cur_s.reshape(-1, 3)
        ref_pts = ref_s.reshape(-1, 3)

    cur_std = cur_pts.std(axis=0)
    ref_std = ref_pts.std(axis=0)
    if float(cur_std.mean()) < 6.0 or float(ref_std.mean()) < 6.0:
        return False

    cur_mean = cur_pts.mean(axis=0)
    ref_mean = ref_pts.mean(axis=0)
    scale = np.clip(ref_std / np.maximum(cur_std, 1.0), 0.4, 2.5)
    matched = np.clip((cur_s - cur_mean) * scale + ref_mean, 0.0, 255.0).astype(np.uint8)

    d_norm = cv2.absdiff(matched, ref_u8)
    diff_norm = cv2.max(cv2.max(d_norm[:, :, 0], d_norm[:, :, 1]), d_norm[:, :, 2])
    if allow_unchanged_overlay:
        d_raw = cv2.absdiff(cur_u8, ref_u8)
        diff_raw = cv2.max(cv2.max(d_raw[:, :, 0], d_raw[:, :, 1]), d_raw[:, :, 2])
        eff_diff = cv2.min(diff_raw, diff_norm)
        frac_norm = (eff_diff > 16).astype(np.float32).reshape(8, 16, 8, 16).mean(axis=(1, 3))
    else:
        frac_norm = (diff_norm > 16).astype(np.float32).reshape(8, 16, 8, 16).mean(axis=(1, 3))
        if exclude_mask is not None and bool(exclude_mask.any()):
            frac_norm = np.where(~exclude_mask, frac_norm, 0.0)
    return int((frac_norm > 0.14).sum()) < 2 and float(frac_norm.max()) < 0.35


def extract_board_crop_from_padded(
    padded_bgr: np.ndarray,
    pad_x: int,
    pad_y: int,
    rect: BoardRect,
) -> np.ndarray:
    """Slice exact board pixels matching `rect.int_bounds()` dimensions `(w, h)` cleanly."""
    h, w = padded_bgr.shape[:2]
    _, _, bw, bh = rect.int_bounds()
    x0 = max(0, min(w - 8, int(round(pad_x))))
    y0 = max(0, min(h - 8, int(round(pad_y))))
    x1 = max(x0 + 8, min(w, x0 + bw))
    y1 = max(y0 + 8, min(h, y0 + bh))
    return np.ascontiguousarray(padded_bgr[y0:y1, x0:x1])


def _fit_brightness_affine(
    cur_u8: np.ndarray,
    ref_u8: np.ndarray,
    exclude_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Fit per-channel (ref_mean, cur_mean, ref_to_cur_scale) mapping ref_u8 brightness -> cur_u8."""
    cur_s = _to_thumb_128(cur_u8).astype(np.float32)
    ref_s = _to_thumb_128(ref_u8).astype(np.float32)
    if exclude_mask is not None and bool(exclude_mask.any()):
        keep_sq = ~exclude_mask
        if not bool(keep_sq.any()):
            return None
        keep_px = np.repeat(np.repeat(keep_sq, 16, axis=0), 16, axis=1)
        cur_pts = cur_s[keep_px]
        ref_pts = ref_s[keep_px]
    else:
        cur_pts = cur_s.reshape(-1, 3)
        ref_pts = ref_s.reshape(-1, 3)
    cur_std = cur_pts.std(axis=0)
    ref_std = ref_pts.std(axis=0)
    if float(cur_std.mean()) < 6.0 or float(ref_std.mean()) < 6.0:
        return None
    ref_mean = ref_pts.mean(axis=0)
    cur_mean = cur_pts.mean(axis=0)
    scale = np.clip(cur_std / np.maximum(ref_std, 1.0), 0.4, 2.5)
    return ref_mean, cur_mean, scale


def _apply_brightness_affine(
    bgr: np.ndarray,
    ref_mean: np.ndarray,
    cur_mean: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    """Apply affine brightness transform fitted by `_fit_brightness_affine` to a BGR image."""
    shifted = (bgr.astype(np.float32) - ref_mean.reshape(1, 1, 3)) * scale.reshape(1, 1, 3) + cur_mean.reshape(1, 1, 3)
    return np.clip(np.round(shifted), 0.0, 255.0).astype(np.uint8)


def _compute_overlay_touch_mask(
    analysis: AnalysisResult | None,
    overlay_cfg: OverlayConfig,
    selected_rank: int = 1,
) -> np.ndarray:
    """Compute an (8, 8) bool mask of squares visually overlapped by our active overlay drawings,
    including diagonal shaft/arrowhead corner spillover."""
    mask = np.zeros((8, 8), dtype=bool)
    if not overlay_cfg.enabled or analysis is None or not analysis.lines:
        return mask

    wb = analysis.white_at_bottom
    primary = next((ln for ln in analysis.lines if ln.rank == selected_rank), analysis.lines[0])
    drawn_lines = [primary]
    for ln in analysis.lines:
        if ln.rank != primary.rank and len(drawn_lines) < overlay_cfg.num_arrows:
            drawn_lines.append(ln)

    ucis: list[str] = [ln.best_uci for ln in drawn_lines if ln.best_uci]
    if overlay_cfg.show_threat_arrow and primary.ponder_uci:
        ucis.append(primary.ponder_uci)

    for uci in ucis:
        try:
            (fr, fc), (tr, tc) = uci_to_grid_coords(uci, wb)
        except ValueError:
            continue
        r0, r1 = min(fr, tr), max(fr, tr)
        c0, c1 = min(fc, tc), max(fc, tc)
        dr = tr - fr
        dc = tc - fc
        if (abs(dr) == 2 and abs(dc) == 1) or (abs(dr) == 1 and abs(dc) == 2):
            mask[r0 : r1 + 1, c0 : c1 + 1] = True
        else:
            steps = max(abs(dr), abs(dc), 1)
            is_diag = (dr != 0 and dc != 0)
            for s in range(steps + 1):
                rr = int(round(fr + dr * s / steps))
                cc = int(round(fc + dc * s / steps))
                if 0 <= rr < 8 and 0 <= cc < 8:
                    mask[rr, cc] = True
                # Diagonal shafts and wide arrowheads clip neighboring corner squares
                if is_diag and s < steps:
                    nr = int(round(fr + dr * (s + 1) / steps))
                    nc = int(round(fc + dc * (s + 1) / steps))
                    if 0 <= rr < 8 and 0 <= nc < 8:
                        mask[rr, nc] = True
                    if 0 <= nr < 8 and 0 <= cc < 8:
                        mask[nr, cc] = True
    return mask


def _estimate_overlay_alpha_and_mask_cv2(
    analysis: AnalysisResult | None,
    overlay_cfg: OverlayConfig,
    selected_rank: int = 1,
    size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Thread-safe pure-OpenCV estimate of board-interior overlay alpha (size x size uint8)
    and exact (8, 8) touch mask matching OverlayWindow geometry (fallback when Qt snapshot is absent)."""
    sz = max(64, (int(size) // 8) * 8)
    alpha_f = np.zeros((sz, sz), dtype=np.float32)
    if not overlay_cfg.enabled or analysis is None or not analysis.lines:
        return np.zeros((sz, sz), dtype=np.uint8), np.zeros((8, 8), dtype=bool)

    sw = sz / 8.0
    wb = analysis.white_at_bottom
    primary = next((ln for ln in analysis.lines if ln.rank == selected_rank), analysis.lines[0])
    drawn_lines = [primary]
    for ln in analysis.lines:
        if ln.rank != primary.rank and len(drawn_lines) < overlay_cfg.num_arrows:
            drawn_lines.append(ln)

    def _over(layer_mask: np.ndarray, a_val: float) -> None:
        if a_val <= 0.0:
            return
        la = (layer_mask.astype(np.float32) / 255.0) * float(a_val)
        np.copyto(alpha_f, 1.0 - (1.0 - alpha_f) * (1.0 - la))

    if overlay_cfg.show_square_highlights and primary.best_uci:
        try:
            (fr, fc), (tr, tc) = uci_to_grid_coords(primary.best_uci, wb)
            for (r, c, is_dest) in ((fr, fc, False), (tr, tc, True)):
                inset = max(1, int(round(sw * 0.045)))
                x0, y0 = int(round(c * sw)) + inset, int(round(r * sw)) + inset
                x1, y1 = int(round((c + 1) * sw)) - inset, int(round((r + 1) * sw)) - inset
                m_fill = np.zeros((sz, sz), dtype=np.uint8)
                cv2.rectangle(m_fill, (x0, y0), (x1, y1), 255, -1)
                _over(m_fill, (42.0 if is_dest else 28.0) / 255.0)
                if overlay_cfg.arrow_style == "glow":
                    m_gl = np.zeros((sz, sz), dtype=np.uint8)
                    cv2.rectangle(m_gl, (x0, y0), (x1, y1), 255, max(2, int(round(5.5 * sz / 512.0))))
                    _over(m_gl, 70.0 / 255.0)
                m_bd = np.zeros((sz, sz), dtype=np.uint8)
                cv2.rectangle(m_bd, (x0, y0), (x1, y1), 255, max(1, int(round((3.0 if is_dest else 2.2) * sz / 512.0))))
                _over(m_bd, (235.0 if is_dest else 185.0) / 255.0)
        except ValueError:
            pass

    def _draw_arrow_alpha(
        from_rc: tuple[int, int],
        to_rc: tuple[int, int],
        thickness: float,
        alpha_scale: float,
        dashed: bool,
        with_glow: bool,
        classic_style: bool,
    ) -> None:
        fr, fc = from_rc
        tr, tc = to_rc
        sx, sy = (fc + 0.5) * sw, (fr + 0.5) * sw
        ex, ey = (tc + 0.5) * sw, (tr + 0.5) * sw
        tail_inset = sw * 0.16
        dr, dc = tr - fr, tc - fc
        is_knight = (abs(dr) == 2 and abs(dc) == 1) or (abs(dr) == 1 and abs(dc) == 2)
        a_main = min(194.0, (178.0 if classic_style else 198.0) * alpha_scale) / 255.0
        a_head = min(200.0, a_main * 255.0 * 1.03) / 255.0
        th_i = max(2, int(round(thickness)))

        if is_knight and overlay_cfg.knight_l_arrows:
            elx, ely = (sx, ey) if abs(dr) == 2 else (ex, sy)
            d1 = float(np.hypot(elx - sx, ely - sy))
            p0x, p0y = (sx + (elx - sx) / d1 * tail_inset, sy + (ely - sy) / d1 * tail_inset) if d1 > tail_inset + 2 else (sx, sy)
            d2 = float(np.hypot(ex - elx, ey - ely))
            if d2 < 2.0:
                return
            ux, uy = (ex - elx) / d2, (ey - ely) / d2
            px, py = -uy, ux
            head_len = max(thickness * 2.0, min(d2 * 0.55, thickness * 2.45))
            head_hw = thickness * 1.38
            sh_ex, sh_ey = ex - ux * head_len * 0.78, ey - uy * head_len * 0.78
            pts = np.array([[int(round(p0x)), int(round(p0y))], [int(round(elx)), int(round(ely))], [int(round(sh_ex)), int(round(sh_ey))]], dtype=np.int32)
            if not classic_style:
                m_sh = np.zeros((sz, sz), dtype=np.uint8)
                cv2.polylines(m_sh, [pts], False, 255, th_i + 2, cv2.LINE_AA)
                _over(m_sh, (84.0 * alpha_scale) / 255.0)
            if with_glow and not dashed:
                m_gl = np.zeros((sz, sz), dtype=np.uint8)
                cv2.polylines(m_gl, [pts], False, 255, th_i + 4, cv2.LINE_AA)
                _over(m_gl, (52.0 * alpha_scale) / 255.0)
            m_ln = np.zeros((sz, sz), dtype=np.uint8)
            cv2.polylines(m_ln, [pts], False, 255, th_i, cv2.LINE_AA)
            _over(m_ln, a_main)
        else:
            dist = float(np.hypot(ex - sx, ey - sy))
            if dist < 2.0:
                return
            ux, uy = (ex - sx) / dist, (ey - sy) / dist
            px, py = -uy, ux
            p0x, p0y = sx + ux * tail_inset, sy + uy * tail_inset
            head_len = max(thickness * 2.1, min(dist * 0.36, thickness * 2.6))
            head_hw = thickness * 1.38
            sh_ex, sh_ey = ex - ux * head_len * 0.80, ey - uy * head_len * 0.80
            p0i = (int(round(p0x)), int(round(p0y)))
            p1i = (int(round(sh_ex)), int(round(sh_ey)))
            if not classic_style:
                m_sh = np.zeros((sz, sz), dtype=np.uint8)
                cv2.line(m_sh, p0i, p1i, 255, th_i + 2, cv2.LINE_AA)
                _over(m_sh, (84.0 * alpha_scale) / 255.0)
            if with_glow and not dashed:
                m_gl = np.zeros((sz, sz), dtype=np.uint8)
                cv2.line(m_gl, p0i, p1i, 255, th_i + 4, cv2.LINE_AA)
                _over(m_gl, (52.0 * alpha_scale) / 255.0)
            m_ln = np.zeros((sz, sz), dtype=np.uint8)
            cv2.line(m_ln, p0i, p1i, 255, th_i, cv2.LINE_AA)
            _over(m_ln, a_main)

        poly = np.array(
            [
                [int(round(ex)), int(round(ey))],
                [int(round(ex - ux * head_len + px * head_hw)), int(round(ey - uy * head_len + py * head_hw))],
                [int(round(ex - ux * head_len * 0.78)), int(round(ey - uy * head_len * 0.78))],
                [int(round(ex - ux * head_len - px * head_hw)), int(round(ey - uy * head_len - py * head_hw))],
            ],
            dtype=np.int32,
        )
        if with_glow:
            m_hg = np.zeros((sz, sz), dtype=np.uint8)
            cv2.polylines(m_hg, [poly], True, 255, 3, cv2.LINE_AA)
            _over(m_hg, (54.0 * alpha_scale) / 255.0)
        m_hd = np.zeros((sz, sz), dtype=np.uint8)
        cv2.fillConvexPoly(m_hd, poly, 255, cv2.LINE_AA)
        _over(m_hd, a_head)

    if overlay_cfg.show_threat_arrow and primary.ponder_uci:
        try:
            frc, trc = uci_to_grid_coords(primary.ponder_uci, wb)
            _draw_arrow_alpha(frc, trc, sw * 0.12, 0.72, False, False, overlay_cfg.arrow_style == "classic")
        except ValueError:
            pass

    for line in sorted(drawn_lines, key=lambda ln: (ln.rank == primary.rank, -ln.rank)):
        if not line.best_uci:
            continue
        try:
            frc, trc = uci_to_grid_coords(line.best_uci, wb)
        except ValueError:
            continue
        is_top = line.rank == primary.rank
        _draw_arrow_alpha(
            frc,
            trc,
            sw * (0.18 if is_top else 0.125),
            0.94 if is_top else 0.62,
            False,
            overlay_cfg.arrow_style == "glow" and is_top,
            overlay_cfg.arrow_style == "classic",
        )

    alpha_u8 = np.clip(np.round(alpha_f * float(overlay_cfg.opacity) * 0.80 * 255.0), 0.0, 255.0).astype(np.uint8)
    kernel = np.ones((5, 5), dtype=np.uint8)
    dilated = cv2.dilate((alpha_u8 > 5).astype(np.uint8), kernel, iterations=1)
    cell = sz // 8
    touch_mask = (dilated.reshape(8, cell, 8, cell).mean(axis=(1, 3)) >= 0.004)
    # Union with geometric mask so even tiny arrows are never missed
    touch_mask |= _compute_overlay_touch_mask(analysis, overlay_cfg, selected_rank)
    return alpha_u8, touch_mask


def _unblend_live_board(
    live_bgr: np.ndarray,
    clean_ref_bgr: np.ndarray | None,
    comp_ref_bgr: np.ndarray | None,
    alpha_u8: np.ndarray | None,
) -> np.ndarray:
    """Recover the unobstructed board `B1` from live composited capture `C1` without blanking the overlay.

    Uses exact differential alpha inversion `B1 = B0 + (C1 - C0) / (1 - alpha)`:
      - Static overlay color `O` cancels completely (zero ghost edges even under 1-2px DPR shift!).
      - Untouched pixels (`alpha <= 4`, ~93% of board) stay 100% raw exact `live_bgr`.
    """
    if (
        alpha_u8 is None
        or not bool(alpha_u8.any())
        or clean_ref_bgr is None
        or comp_ref_bgr is None
        or clean_ref_bgr.shape != live_bgr.shape
        or comp_ref_bgr.shape != live_bgr.shape
    ):
        return live_bgr
    a_full = (
        alpha_u8
        if alpha_u8.shape[:2] == live_bgr.shape[:2]
        else cv2.resize(alpha_u8, (live_bgr.shape[1], live_bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
    )
    has_ov = a_full > 4
    if not bool(has_ov.any()):
        return live_bgr
    out = live_bgr.copy()
    a_f = a_full[has_ov].astype(np.float32)[:, None] / 255.0
    denom = np.maximum(1.0 - a_f, 0.14)
    b0_px = clean_ref_bgr[has_ov].astype(np.float32)
    c0_px = comp_ref_bgr[has_ov].astype(np.float32)
    c1_px = live_bgr[has_ov].astype(np.float32)
    b1_px = np.clip(np.round(b0_px + (c1_px - c0_px) / denom), 0.0, 255.0).astype(np.uint8)
    out[has_ov] = b1_px
    return out


def _resize_overlay_layers(
    alpha_u8: np.ndarray,
    ov_bgr_u8: np.ndarray,
    target_h: int,
    target_w: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Resize overlay `(alpha_u8, ov_bgr_u8)` in premultiplied space to `(target_h, target_w)`."""
    if alpha_u8.shape[:2] == (target_h, target_w) and ov_bgr_u8.shape[:2] == (target_h, target_w):
        return alpha_u8, ov_bgr_u8
    a_f0 = alpha_u8.astype(np.float32) / 255.0
    pm_o0 = ov_bgr_u8.astype(np.float32) * a_f0[:, :, None]
    interp = cv2.INTER_AREA if alpha_u8.shape[0] > target_h else cv2.INTER_LINEAR
    a_res_f = cv2.resize(a_f0, (target_w, target_h), interpolation=interp)
    pm_res = cv2.resize(pm_o0, (target_w, target_h), interpolation=interp)
    a_res = np.clip(np.round(a_res_f * 255.0), 0.0, 255.0).astype(np.uint8)
    safe_a = np.maximum(a_res_f[:, :, None], 1e-4)
    ov_res = np.where(a_res_f[:, :, None] > 1e-4, np.clip(np.round(pm_res / safe_a), 0.0, 255.0), 0.0).astype(np.uint8)
    return a_res, ov_res


def _shift_overlay_layer(arr: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Shift an `(H, W)` or `(H, W, C)` overlay layer by `(dx, dy)` pixels with zero padding."""
    if dx == 0 and dy == 0:
        return arr
    h, w = arr.shape[:2]
    if abs(dx) >= w or abs(dy) >= h:
        return np.zeros_like(arr)
    out = np.zeros_like(arr)
    sy0, sy1 = max(0, -dy), h - max(0, dy)
    sx0, sx1 = max(0, -dx), w - max(0, dx)
    dy0, dy1 = max(0, dy), h - max(0, -dy)
    dx0, dx1 = max(0, dx), w - max(0, -dx)
    out[dy0:dy1, dx0:dx1] = arr[sy0:sy1, sx0:sx1]
    return out


def _estimate_overlay_shift(
    comp_full: np.ndarray,
    b0_full: np.ndarray,
    alpha_u8: np.ndarray | None,
    ov_bgr_u8: np.ndarray | None,
    max_r: int = 3,
    hint_xy: tuple[int, int] = (0, 0),
) -> tuple[int, int, float]:
    """Estimate sub-board integer pixel shift `(dx, dy)` between Qt's overlay buffer and the
    captured DWM/DXGI board crop (common under 125%/150% Windows HiDPI rounding).

    Samples high-gradient overlay edges (`<= 1,800` pixels) and minimizes the 75% trimmed mean
    compositing error so a piece moving under 1 of 3 arrows cannot bias the estimated shift.
    Returns `(dx, dy, best_err_rgb)`.
    """
    if (
        alpha_u8 is None
        or ov_bgr_u8 is None
        or comp_full.shape != b0_full.shape
        or comp_full.ndim != 3
        or not bool(alpha_u8.any())
    ):
        return 0, 0, 999.0
    h, w = comp_full.shape[:2]
    if h <= 2 * max_r + 8 or w <= 2 * max_r + 8:
        return 0, 0, 999.0

    a_full, ov_full = _resize_overlay_layers(alpha_u8, ov_bgr_u8, h, w)

    # Sample high-gradient overlay boundary pixels so uniform square-highlight interiors don't dilute shift error
    gx = cv2.absdiff(a_full[:, 1:], a_full[:, :-1])
    gy = cv2.absdiff(a_full[1:, :], a_full[:-1, :])
    grad = np.zeros_like(a_full)
    grad[:, 1:] = np.maximum(grad[:, 1:], gx)
    grad[:, :-1] = np.maximum(grad[:, :-1], gx)
    grad[1:, :] = np.maximum(grad[1:, :], gy)
    grad[:-1, :] = np.maximum(grad[:-1, :], gy)

    inner = grad[max_r : h - max_r, max_r : w - max_r] > 12
    ys_i, xs_i = np.nonzero(inner)
    if ys_i.size < 48:
        inner_fb = a_full[max_r : h - max_r, max_r : w - max_r] > 16
        ys_i, xs_i = np.nonzero(inner_fb)
        if ys_i.size < 16:
            return 0, 0, 999.0

    if ys_i.size > 1800:
        step = max(1, ys_i.size // 1800)
        ys_i = ys_i[::step]
        xs_i = xs_i[::step]
    ys = ys_i + max_r
    xs = xs_i + max_r

    a_s = a_full[ys, xs].astype(np.float32)[:, None] / 255.0
    one_minus_a = 1.0 - a_s
    pm_s = ov_full[ys, xs].astype(np.float32) * a_s
    keep_k = max(1, int(round(0.75 * ys.size)))
    cache: dict[tuple[int, int], float] = {}

    def _eval(dx: int, dy: int) -> float:
        key = (dx, dy)
        if key in cache:
            return cache[key]
        ry = ys + dy
        rx = xs + dx
        exp_c = pm_s + b0_full[ry, rx].astype(np.float32) * one_minus_a
        diff = np.abs(comp_full[ry, rx].astype(np.float32) - exp_c).mean(axis=1)
        if keep_k < diff.size:
            val = float(np.partition(diff, keep_k - 1)[:keep_k].mean())
        else:
            val = float(diff.mean())
        cache[key] = val
        return val

    err0 = _eval(0, 0)
    if err0 < 1.8:
        return 0, 0, err0

    hx, hy = int(hint_xy[0]), int(hint_xy[1])
    if (hx != 0 or hy != 0) and abs(hx) <= max_r and abs(hy) <= max_r:
        err_h = _eval(hx, hy)
        if err_h < 1.8 and err_h < err0 - 1.5:
            return hx, hy, err_h

    # Coarse 2px grid covering [-max_r..max_r], then 3x3 fine refinement around the coarse winner
    coarse_vals = tuple(v for v in (-2, 0, 2) if abs(v) <= max_r)
    best_dx, best_dy, best_err = 0, 0, err0
    for dy in coarse_vals:
        for dx in coarse_vals:
            e = _eval(dx, dy)
            if e < best_err:
                best_dx, best_dy, best_err = dx, dy, e
    if (hx != 0 or hy != 0) and abs(hx) <= max_r and abs(hy) <= max_r:
        e_h = _eval(hx, hy)
        if e_h < best_err:
            best_dx, best_dy, best_err = hx, hy, e_h

    cx, cy = best_dx, best_dy
    for dy in range(max(-max_r, cy - 1), min(max_r, cy + 1) + 1):
        for dx in range(max(-max_r, cx - 1), min(max_r, cx + 1) + 1):
            e = _eval(dx, dy)
            if e < best_err:
                best_dx, best_dy, best_err = dx, dy, e

    if (best_dx != 0 or best_dy != 0) and (best_err >= err0 - 1.5 or best_err >= 18.0):
        return 0, 0, err0
    return best_dx, best_dy, best_err


def _direct_unblend_board(
    comp_bgr: np.ndarray,
    alpha_u8: np.ndarray | None,
    ov_bgr_u8: np.ndarray | None,
) -> np.ndarray:
    """Direct algebraic unblend `(C - premul_O) / (1 - alpha)` used only to detect premoves
    that landed under the arrow during the 75ms overlay paint settle window.

    Resizes in premultiplied space `(alpha * O, alpha)` so transparent background pixels never
    bleed a dark halo into anti-aliased arrow edges!
    """
    if alpha_u8 is None or ov_bgr_u8 is None or not bool(alpha_u8.any()):
        return comp_bgr
    h, w = comp_bgr.shape[:2]
    a_f0 = alpha_u8.astype(np.float32) / 255.0
    pm_o0 = ov_bgr_u8.astype(np.float32) * a_f0[:, :, None]
    if alpha_u8.shape[:2] == (h, w):
        a_full = a_f0
        pm_full = pm_o0
    else:
        interp = cv2.INTER_AREA if alpha_u8.shape[0] > h else cv2.INTER_LINEAR
        a_full = cv2.resize(a_f0, (w, h), interpolation=interp)
        pm_full = cv2.resize(pm_o0, (w, h), interpolation=interp)
    has_ov = a_full > (4.0 / 255.0)
    if not bool(has_ov.any()):
        return comp_bgr
    out = comp_bgr.copy()
    a_f = a_full[has_ov][:, None]
    denom = np.maximum(1.0 - a_f, 0.14)
    c_px = comp_bgr[has_ov].astype(np.float32)
    out[has_ov] = np.clip(np.round((c_px - pm_full[has_ov]) / denom), 0.0, 255.0).astype(np.uint8)
    return out


def _composite_expected_board(
    clean_bgr: np.ndarray,
    alpha_u8: np.ndarray,
    ov_bgr_u8: np.ndarray,
) -> np.ndarray:
    """Compute exact expected DWM composite `ov * alpha + clean * (1 - alpha)` at `clean_bgr` size."""
    h, w = clean_bgr.shape[:2]
    a_full, ov_full = _resize_overlay_layers(alpha_u8, ov_bgr_u8, h, w)
    a_f = a_full.astype(np.float32)[:, :, None] / 255.0
    comp = ov_full.astype(np.float32) * a_f + clean_bgr.astype(np.float32) * (1.0 - a_f)
    return np.clip(np.round(comp), 0.0, 255.0).astype(np.uint8)


class PipelineController(QObject):
    """Background worker coordinating screen capture, fast incremental CV, and Stockfish analysis."""

    autoplay_changed = Signal(bool, str)
    autoplay_status = Signal(str, str)
    board_detected = Signal(object)          # BoardDetection | None
    state_updated = Signal(object, object)   # RecognizedState, BoardDetection
    analysis_updated = Signal(object)        # AnalysisResult
    _analysis_ready = Signal(object, int, int)
    telemetry_updated = Signal(object)       # PipelineTelemetry
    clear_overlay_requested = Signal()       # Blanks overlay before clean capture
    calibration_finished = Signal(bool, str)
    capture_exclusion_failed = Signal()      # Emitted if WDA_EXCLUDEFROMCAPTURE draws a black box on a driver

    def __init__(
        self,
        config: AppConfig,
        capturer: ScreenCapturer,
        detector: BoardDetector,
        classifier: PieceClassifier,
        engine: StockfishEngine,
        excluded_rects_provider: ExcludedRectsProvider | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._config = deepcopy(config)
        self._capturer = capturer
        self._detector = detector
        self._classifier = classifier
        self._engine = engine
        self._excluded_rects_provider = excluded_rects_provider

        calib_path = get_default_calibration_path()
        if self._config.vision.use_calibration:
            if self._classifier.load_calibration(calib_path):
                self._classifier.use_calibration = True
            else:
                self._config.vision.use_calibration = False
                self._classifier.use_calibration = False

        self._tracker = StateTracker(
            orientation_mode=self._config.vision.orientation_mode,
            turn_mode=self._config.vision.turn_mode,
            stability_frames=self._config.vision.stability_frames,
            min_confidence=self._config.vision.min_piece_confidence,
            ignore_mouse_cursor=self._config.vision.ignore_mouse_cursor,
        )

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._clear_ack_event = threading.Event()
        self._clear_ack_event.set()
        self._use_clear_ack: bool = False

        self._play_for_win = config.ui.play_for_win
        self._autoplay = None
        self._search_monitor_cursor = 0
        self._paused = False
        self._mode: PipelineMode = "SEARCHING"
        self._scan_epoch: int = 0
        self._locked_det: BoardDetection | None = None
        self._selected_rank: int = 1

        # Incremental CV & animation settling state
        self._last_clean_board_bgr: np.ndarray | None = None
        self._last_clean_thumb: np.ndarray | None = None
        self._last_clean_cls: PieceClassification | None = None
        self._settle_prev_bgr: np.ndarray | None = None
        self._settle_started_at: float = 0.0
        self._settle_prev_seq: int = -1
        self._settle_last_motion_at: float = 0.0
        self._clean_scan_started_at: float = 0.0
        self._clean_scan_count: int = 0
        self._empty_search_streak: int = 0
        self._last_tel_emit: float = 0.0
        self._last_tel_status: str = ""
        self._last_tel_error: str = ""

        self._composite_ref: np.ndarray | None = None
        self._comp_full_ref: np.ndarray | None = None
        self._pre_swap_thumb: np.ndarray | None = None
        self._composite_ready_at: float = 0.0
        self._overlay_painted_at: float = 0.0
        self._overlay_paint_deadline: float = 0.0
        self._overlay_pending_gen: int = 0
        self._overlay_acked_gen: int = 0
        self._overlay_state_seq: int = 0
        self._saw_overlay_pixels: bool = False
        self._settle_thumb_prev: np.ndarray | None = None
        self._suppress_settings_until: float = 0.0
        self._overlay_touch_mask: np.ndarray = np.zeros((8, 8), dtype=bool)
        self._prev_overlay_touch_mask: np.ndarray = np.zeros((8, 8), dtype=bool)
        self._overlay_alpha_u8: np.ndarray | None = None
        self._overlay_bgr_u8: np.ndarray | None = None
        self._overlay_layers_aligned: bool = False
        self._overlay_shift_xy: tuple[int, int] = (0, 0)
        self._overlay_align_err: float = 999.0
        self._state_committed_at: float = 0.0
        self._turn_hl_checked_fen: str | None = None
        self._turn_hl_last_attempt_at: float = 0.0
        self._turn_hl_attempts: int = 0
        self._last_drawn_arrows_sig: tuple[str, ...] = ()
        self._single_sq_change_streak: int = 0
        self._watch_change_streak: int = 0
        self._watch_change_thumb: np.ndarray | None = None
        self._watch_change_seq: int = -1
        self._watch_last_motion_at: float = 0.0
        self._watch_motion_started_at: float = 0.0
        self._uniform_nonblack_streak: int = 0
        self._capture_exclusion_requested: bool = False
        self._capture_exclusion_verified: bool | None = None
        self._analysis_cache: OrderedDict[tuple, AnalysisResult] = OrderedDict()
        self._analysis_request = 0
        self._consecutive_same_fen_rescans: int = 0
        self._last_rescan_reason: str = ""
        self._scan_state_none_streak: int = 0
        self._live_verify_active: bool = False
        self._live_verify_prev_bgr: np.ndarray | None = None
        self._live_verify_prev_seq: int = -1
        self._live_verify_last_motion_at: float = 0.0
        self._live_verify_started_at: float = 0.0
        self._live_verify_count: int = 0
        self._live_verify_fail_streak: int = 0
        self._live_verify_rejected_streak: int = 0
        self._last_rejected_thumb: np.ndarray | None = None
        self._rejected_since: float = 0.0
        self._rejected_vacated_touched: bool = False
        self._clean_tried_thumb: np.ndarray | None = None
        self._need_cache_invalidate: bool = False
        self._last_engine_cfg = deepcopy(config.engine)

        self._last_analyzed_fen: str | None = None
        self._last_analysis: AnalysisResult | None = None
        self._pending_force_commit: bool = False
        self._force_rescan_flag: bool = False
        self._reset_lock_flag: bool = False
        self._calibrate_flag: bool = False
        self._clear_calib_flag: bool = False
        self._pending_config: tuple[AppConfig, bool] | None = None
        self._dwm_flush_until: float = 0.0

        self._worker: threading.Thread | None = None
        self._analysis_ready.connect(self._publish_analysis)

    def set_excluded_rects_provider(self, provider: ExcludedRectsProvider | None) -> None:
        with self._lock:
            self._excluded_rects_provider = provider

    def enable_clear_ack(self, enabled: bool = True) -> None:
        """Enable synchronous UI clear-drawings ACK handshake (used when MainWindow is attached)."""
        with self._lock:
            self._use_clear_ack = enabled
            if not enabled:
                self._clear_ack_event.set()

    def notify_overlay_cleared(self) -> None:
        """Called by MainWindow immediately after OverlayWindow.clear_drawings() completes."""
        self._clear_ack_event.set()

    @property
    def is_capture_exclusion_verified(self) -> bool:
        """True once WDA_EXCLUDEFROMCAPTURE has been runtime-verified to keep captures 100% clean."""
        if not hasattr(self, "_lock"):
            return False
        with self._lock:
            return bool(self._capture_exclusion_requested and self._capture_exclusion_verified is True)

    def set_overlay_capture_excluded(self, excluded: bool) -> None:
        """Notify controller that OverlayWindow applied WDA_EXCLUDEFROMCAPTURE (runtime-probed before trust)."""
        if not hasattr(self, "_lock") or not hasattr(self, "_capturer"):
            return
        cap_supports = bool(getattr(self._capturer, "supports_capture_exclusion", False))
        want = bool(excluded and cap_supports)
        with self._lock:
            if want == self._capture_exclusion_requested:
                return
            self._capture_exclusion_requested = want
            if not want:
                self._capture_exclusion_verified = False
            elif self._capture_exclusion_verified is False:
                self._capture_exclusion_verified = None

    def _capturer_frame_meta(self) -> tuple[bool, int]:
        """Return (is_dxgi_backend, monotonic_frame_seq) for cached-frame-safe animation settling."""
        is_dxgi = getattr(self._capturer, "active_backend", "mss") == "dxgi"
        seq = int(getattr(self._capturer, "frame_seq", 0))
        return is_dxgi, seq

    def _update_overlay_touch_mask_unlocked(self, new_mask: np.ndarray) -> None:
        """Preserve disappearing overlay squares across multi-step settle updates (`_on_update` -> Qt sync)."""
        if self._composite_ref is None:
            self._prev_overlay_touch_mask = self._prev_overlay_touch_mask | self._overlay_touch_mask
        else:
            self._prev_overlay_touch_mask = self._overlay_touch_mask.copy()
        self._overlay_touch_mask = new_mask

    def _reset_turn_hl_audit_unlocked(self, checked_fen: str | None = None) -> None:
        self._turn_hl_checked_fen = checked_fen
        self._turn_hl_last_attempt_at = 0.0
        self._turn_hl_attempts = 0

    def _record_turn_heal_unlocked(
        self, previous: RecognizedState, candidate: RecognizedState | None, now: float
    ) -> RecognizedState | None:
        if candidate is None:
            return None
        if candidate.fen != previous.fen:
            self._scan_epoch += 1
            self._consecutive_same_fen_rescans = 0
            self._state_committed_at = now
        elif candidate.turn_confirmed == previous.turn_confirmed:
            return None
        # A newly confirmed guess updates the HUD without invalidating the ongoing search.
        self._reset_turn_hl_audit_unlocked(candidate.fen)
        return candidate

    def set_selected_rank(self, rank: int) -> None:
        with self._lock:
            self._selected_rank = max(1, min(3, int(rank)))
            if self._capture_exclusion_requested and self._capture_exclusion_verified is True:
                return
            if self._last_analysis is not None:
                alpha_u8, touch_mask = _estimate_overlay_alpha_and_mask_cv2(
                    self._last_analysis, self._config.overlay, self._selected_rank
                )
                self._update_overlay_touch_mask_unlocked(touch_mask)
                self._overlay_alpha_u8 = alpha_u8
                self._overlay_bgr_u8 = None
                self._overlay_layers_aligned = False
                self._overlay_align_err = 999.0
                self._overlay_state_seq += 1

    @property
    def is_paused(self) -> bool:
        with self._lock:
            return self._paused

    @property
    def locked_detection(self) -> BoardDetection | None:
        with self._lock:
            return self._locked_det

    def start(self) -> None:
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return
            if self._stop_event.is_set() and self._locked_det is not None:
                self._force_rescan_flag = True
            self._stop_event.clear()
            self._worker = threading.Thread(target=self._loop, name="VisionPipeline", daemon=True)
            self._worker.start()

    def disable_autoplay(self, reason="Stopped"):
        self._stop_session(None, reason)

    def _stop_session(self, session, reason):
        """A delayed completion or cancellation may belong to an earlier session."""
        with self._lock:
            if self._autoplay is None or (session is not None and self._autoplay is not session):
                return False
            self._autoplay = None
        self.autoplay_changed.emit(False, reason)
        return True

    def set_play_for_win(self, enabled):
        with self._lock:
            self._play_for_win = enabled
            if self._autoplay is not None:
                self._autoplay.play_for_win = enabled

    def toggle_autoplay(self):
        try:
            with self._lock:
                if self._autoplay is not None:
                    self._autoplay = None
                    message = "Stopped"
                    active = False
                else:
                    if self._paused or self._stop_event.is_set():
                        raise RuntimeError("Resume scanning first")
                    cfg = self._pending_config[0] if self._pending_config else self._config
                    if cfg.vision.turn_mode != "auto":
                        raise RuntimeError("Use automatic turn tracking")
                    # Autoplay blanks all arrows. No need to wait for phantom overlay repaints.
                    self._consecutive_same_fen_rescans = 0
                    self._autoplay = Autoplay(WindowsMouse())
                    self._autoplay.play_for_win = self._play_for_win
                    message = "Finding board"
                    active = True
        except Exception as exc:
            self.autoplay_changed.emit(False, str(exc))
            return
        self.autoplay_changed.emit(active, message)

    def _finish_visible_game(self, session):
        # A mating click alone is not evidence that the site accepted it.
        # Check the original bounds before detection can lock onto the dialog.
        final = session.finish_candidate
        if final is None or not session.pending or not session.mouse.focused([]):
            return False
        image = self._capture_fresh_region(*session.rect.int_bounds())
        view = cv2.resize(image[:, :, :3], (200, 200), interpolation=cv2.INTER_AREA)
        # RoChess result card: colored heading, dark player panel, Play Again button.
        def blue(area):
            return cv2.inRange(area, (145, 72, 20), (255, 175, 130)).mean() > 145
        heading = view[58:78, 61:139]
        message = session.result_message(final)
        if message is None:
            # Threefold repetition is claimable. Require the RoChess draw
            # card as well as two prior visits before accepting the claim.
            if not session.pending_repetition(final):
                return False
            message = "Game over - Draw by repetition"
        if message.startswith("Game over - Draw"):
            neutral = cv2.inRange(heading, (40, 40, 40), (85, 85, 85))
            if neutral.mean() < 185 or np.count_nonzero(heading.min(axis=2) > 175) < 8:
                return False
        elif not blue(heading):
            return False
        card = (np.mean(view[81:108, 60:140].max(axis=2) < 100) > .58
                and blue(view[113:123, 67:133]))
        if not card:
            return False
        grid = self._classifier.classify_board(image).grid
        # Ignore the obscured center. Require the visible pieces to agree,
        # including the destination when it is outside the result card.
        from ..models import grid_to_chess_square
        matches = 0
        for row in range(8):
            for col in range(8):
                if 2 <= row <= 5 and 2 <= col <= 5:
                    continue
                sq = grid_to_chess_square(row, col, session.white)
                piece = final.piece_at(sq)
                same = grid[row][col] == (piece.symbol() if piece else ".")
                if not same and sq in (session.pending[0].from_square, session.pending[0].to_square):
                    return False
                matches += same
        if matches < 45:
            return False
        return self._stop_session(session, message)

    def _board_interrupted(self, session):
        if self._autoplay is not session:
            return True
        if session.mouse.cancelled():
            self._stop_session(session, "Stopped")
            return True
        rect = session.rect
        points = [] if rect is None else [
            (round(rect.left + rect.width * x), round(rect.top + rect.height * y))
            for x in (0.1, 0.5, 0.9) for y in (0.1, 0.5, 0.9)
        ]
        if not session.mouse.focused(points):
            if not session.interrupted:
                session.interrupted = True
                session.status = "Waiting for board focus"
                self.autoplay_status.emit("?", session.status)
            return True
        if session.interrupted:
            session.interrupted = False
            session.retry_seen = session.engine_since = session.turn_since = None
            session.mismatch_since = session.stalled_since = None
            session.expires = 0 if rect else time.monotonic() + 10
            session.rescan_at = session.opponent_scan = 0
            if self._locked_det:
                self._last_clean_cls = self._last_clean_board_bgr = None
                self._begin_clean_scan(reason="focus_restored")
            session.status = "Rechecking board"
            session.last_status = ""
            return True
        return False

    def _scan_cancelled_unlocked(self, epoch: int | None = None) -> bool:
        return (self._paused or self._reset_lock_flag or self._force_rescan_flag
                or self._stop_event.is_set() or (epoch is not None and epoch != self._scan_epoch))

    def _autoplay_ready_unlocked(self):
        return (self._mode == "WATCHING_LOCKED" and not self._live_verify_active
                and not self._scan_cancelled_unlocked() and self._pending_config is None
                and self._config.vision.turn_mode == "auto")

    def _check_autoplay(self):
        with self._lock:
            session = self._autoplay
            if session is None:
                return
            det = self._locked_det
            state = self._tracker.current_state
            result = self._last_analysis
            ready = self._autoplay_ready_unlocked()
        try:
            self._advance_autoplay(session, det, state, result, ready)
        finally:
            if self._autoplay is session and session.last_status != session.status:
                session.last_status = session.status
                side = ("W" if session.white else "B") if session.rect else "?"
                self.autoplay_status.emit(side, session.status)

    def _advance_autoplay(self, session, det, state, result, ready):
        now = time.monotonic()
        epoch = self._scan_epoch
        if not session.mouse.focused([]):
            raise RuntimeError("Board lost focus")
        if session.rect is None:
            if now >= session.expires:
                raise RuntimeError("No board or turn confirmed")
            if not ready or not det or not state or not state.is_valid:
                return
            if not self._tracker.is_turn_confirmed:
                resolved = self._tracker.confirm_visible_turn()
                if resolved is not None:
                    self.state_updated.emit(resolved, det)
                    self._trigger_engine_for_state(resolved, force=True)
                    return
                session.status = "Waiting for turn evidence"
                if now >= session.rescan_at:
                    session.rescan_at = now + 0.5
                    self._begin_clean_scan(reason="verify_turn")
                return
            session.bind(det.rect, state)
            session.expires = 0.0
        if session.finish_candidate is not None and self._finish_visible_game(session):
            return
        if not det or not state:
            raise RuntimeError("Board lost")
        session.check_focus(det.rect)
        session.check_promotion_timeout(now)
        if not ready:
            if session.waiting_promotion:
                return
            if session.stalled_since is None:
                session.stalled_since = now
            elif now - session.stalled_since > 6:
                raise RuntimeError("Board did not stabilize")
            return
        session.stalled_since = None
        if not state.is_valid or state.white_at_bottom != session.white:
            raise RuntimeError("Board orientation or validity changed")

        # Read a fresh full board before accepting a transition or issuing input.
        changed = session.expected.board_fen() != state.fen.split()[0]
        if not changed and session.expected.is_game_over():
            self._stop_session(session, session.result_message(session.expected))
            return
        if not changed and session.pending and now < session.deadline:
            if now >= session.rescan_at:
                session.rescan_at = now + 0.4
                self._begin_clean_scan(reason="verify_move")
            return
        if not changed and not session.pending:
            if session.expected.turn != session.white:
                session.status = "Opponent's turn"
                if now >= session.opponent_scan:
                    session.opponent_scan = now + 1.5
                    self._begin_clean_scan(reason="check_opponent_reply")
                return
            if not result or not result.is_final or result.fen != state.fen:
                session.status = "Analyzing your turn"
                if session.engine_since is None:
                    session.engine_since = now
                elif now - session.engine_since > 30:
                    raise RuntimeError("Engine timed out")
                return
        session.engine_since = None
        if session.mouse.busy():
            session.retry_seen = None
            session.status = "Release mouse or keys"
            return
        bounds = det.rect.int_bounds()
        image = self._capture_fresh_region(*bounds)
        verified = self._detector.verify_locked_board(image, det.rect)
        fresh = self._classifier.classify_board(image)
        if fresh.grid != state.grid and not _has_valid_king_counts(fresh.grid):
            fresh = repair_king_anomalies(fresh)
        latest = self._capture_fresh_region(*bounds)
        if (not verified or not verified.rect.is_close_to(det.rect, 3, 3)
                or fresh.grid != state.grid
                or not max(0.45, self._config.vision.min_piece_confidence) <= fresh.min_confidence <= 1.0
                or not 0.80 <= fresh.mean_confidence <= 1.0
                or compute_square_change_fractions(latest, image).max() > 0.02):
            session.retry_seen = None
            if session.waiting_promotion:
                self._begin_clean_scan(dwm_flush_ms=150, reason="promotion_picker")
                return
            # A partial scan can keep reusing the very piece that disagrees
            # with the full read. Invalidate it before requesting a clean scan.
            if fresh.grid != state.grid:
                with self._lock:
                    self._last_clean_cls = None
            session.status = "Rechecking board"
            if not session.expires:
                session.expires = now + 4
            if now >= session.expires:
                raise RuntimeError("Cannot verify board")
            self._begin_clean_scan(reason="autoplay_recheck")
            return
        session.expires = 0.0
        had_pending = bool(session.pending)
        try:
            session.observe(state, det.rect)
        except PositionMismatch:
            # Keep the last verified board while a capture animation settles.
            # Never send input or advance turn on an unmatched placement.
            if session.waiting_promotion:
                self._begin_clean_scan(dwm_flush_ms=150, reason="promotion_transition")
                return
            if session.mismatch_since is None:
                session.mismatch_since = now
            if now - session.mismatch_since > 1.2:
                raise
            session.status = "Checking position"
            session.retry_seen = None
            self._begin_clean_scan(dwm_flush_ms=65, reason="verify_transition")
            return
        session.mismatch_since = None
        if had_pending and not session.pending:
            session.opponent_scan = now + 1.5
            logger.info("Autoplay move confirmed by board placement")
        message = session.result_message(session.expected)
        if message:
            self._stop_session(session, message)
            return
        if state.fen.split()[1] != ("w" if session.expected.turn else "b") or not self._tracker.is_turn_confirmed:
            if not changed:
                session.retry_seen = None
                if session.turn_since is None:
                    session.turn_since = now
                elif now - session.turn_since > 4:
                    raise RuntimeError("Conflicting turn evidence")
                session.status = "Checking turn"
                if now >= session.rescan_at:
                    session.rescan_at = now + 0.45
                    self._begin_clean_scan(reason="turn_mismatch")
                return
            state = self._tracker.confirm_legal_sequence(session.expected)
            self.state_updated.emit(state, det)
            self._trigger_engine_for_state(state, force=True)
            return
        session.turn_since = None
        try:
            plan = session.plan(state, result, det.rect)
        except NeedAlternatives:
            self._trigger_engine_for_state(state, force=True, widen=True)
            return
        if not plan:
            return
        if session.pending:
            # No drag until two separated observations still show the original board.
            if session.retry_seen is None:
                session.retry_seen = time.monotonic()
                self._begin_clean_scan(reason="confirm_missed_click")
                return
            if now - session.retry_seen < 0.12:
                return
            logger.info("Autoplay click unconfirmed, retrying once by drag")

        # Keep the UI free to cancel during the interval between clicks.
        def still_current():
            with self._lock:
                return (self._autoplay is session and self._autoplay_ready_unlocked()
                        and self._scan_epoch == epoch and self._last_analysis is result
                        and self._tracker.current_state is state and self._locked_det is det)

        if not self._board_interrupted(session) and still_current() and session.execute(state, plan, still_current):
            logger.info("Autoplay sent %s, attempt %d", plan[0].uci(), session.attempts)
            self._begin_clean_scan(dwm_flush_ms=65, reason="check_autoplay_result")

    def stop(self) -> None:
        with self._lock:
            self._stop_event.set()
            self._clear_ack_event.set()
            self._scan_epoch += 1
            worker = self._worker
        self.disable_autoplay()
        if hasattr(self._engine, "cancel_current"):
            self._engine.cancel_current()
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=3.0)
            # A timed-out worker still owns the shared stop event and capture state.
            with self._lock:
                if self._worker is worker and not worker.is_alive():
                    self._worker = None

    def set_paused(self, paused: bool) -> None:
        with self._lock:
            self._paused = paused
            if paused:
                self._scan_epoch += 1
                self._composite_ref = None
                self._comp_full_ref = None
                self._live_verify_active = False
            else:
                self._force_rescan_flag = True
        if paused:
            self.disable_autoplay("Paused")
            self._engine.cancel_current()

    def request_force_rescan(self) -> None:
        """Clear overlay, capture a clean full-64 frame, and immediately commit & reclassify."""
        self.disable_autoplay("Rescan")
        with self._lock:
            self._force_rescan_flag = True
            self._scan_epoch += 1
            self._last_clean_board_bgr = None
            self._last_clean_thumb = None
            self._last_clean_cls = None
            self._comp_full_ref = None
            self._live_verify_active = False
            self._last_rejected_thumb = None
            self._clean_tried_thumb = None

    def request_reset_board_lock(self) -> None:
        """Drop locked board geometry & game history and search the screen fresh."""
        self.disable_autoplay("Board reset")
        with self._lock:
            self._reset_lock_flag = True
            self._scan_epoch += 1

    def request_calibration(self) -> None:
        """Calibrate piece classifier prototypes from the currently visible starting board."""
        with self._lock:
            self._calibrate_flag = True

    def request_clear_calibration(self) -> None:
        """Clear calibrated prototypes cleanly on the worker thread and rescan."""
        with self._lock:
            self._clear_calib_flag = True

    def set_overlay_interior_snapshot(
        self,
        alpha_u8: np.ndarray | None,
        bgr_u8: np.ndarray | None,
        touch_mask: np.ndarray | None,
    ) -> None:
        """Supply exact Qt-rendered board-interior overlay alpha/color/mask from the UI thread."""
        if not hasattr(self, "_lock"):
            return
        with self._lock:
            self._overlay_alpha_u8 = alpha_u8
            self._overlay_bgr_u8 = bgr_u8
            self._overlay_layers_aligned = False
            self._overlay_align_err = 999.0
            self._overlay_state_seq += 1
            if touch_mask is not None:
                self._update_overlay_touch_mask_unlocked(touch_mask)
            elif alpha_u8 is None:
                self._update_overlay_touch_mask_unlocked(np.zeros((8, 8), dtype=bool))

    def mark_overlay_updated(
        self,
        settle_ms: float = 40.0,
        overlay_alpha_u8: np.ndarray | None = None,
        overlay_bgr_u8: np.ndarray | None = None,
        overlay_touch_mask: np.ndarray | None = None,
    ) -> None:
        """Called by MainWindow immediately AFTER OverlayWindow finishes painting new arrows/highlights."""
        now = time.perf_counter()
        with self._lock:
            if self._capture_exclusion_requested and self._capture_exclusion_verified is True:
                self._overlay_painted_at = now
                self._overlay_acked_gen = self._overlay_pending_gen
                return
            backoff_s = min(0.32, self._consecutive_same_fen_rescans * 0.10)
            eff_settle_s = max(settle_ms / 1000.0, 0.040 + backoff_s)
            if self._composite_ref is not None:
                self._pre_swap_thumb = self._composite_ref
            if overlay_alpha_u8 is not None:
                self._overlay_alpha_u8 = overlay_alpha_u8
                self._overlay_layers_aligned = False
                self._overlay_align_err = 999.0
            if overlay_bgr_u8 is not None:
                self._overlay_bgr_u8 = overlay_bgr_u8
                self._overlay_layers_aligned = False
                self._overlay_align_err = 999.0
            if overlay_touch_mask is not None:
                self._update_overlay_touch_mask_unlocked(overlay_touch_mask)
            self._overlay_state_seq += 1
            self._composite_ref = None
            self._comp_full_ref = None
            self._overlay_painted_at = now
            self._overlay_acked_gen = self._overlay_pending_gen
            self._composite_ready_at = now + eff_settle_s
            self._overlay_paint_deadline = now + max(0.30, eff_settle_s + 0.18)
            self._saw_overlay_pixels = False
            self._settle_thumb_prev = None
            self._single_sq_change_streak = 0
            self._watch_change_streak = 0
            self._live_verify_active = False
            self._live_verify_rejected_streak = 0
            self._last_rejected_thumb = None
            self._rejected_since = 0.0
            self._rejected_vacated_touched = False

    def notify_overlay_settings_changed(
        self,
        settle_ms: float = 320.0,
        overlay_alpha_u8: np.ndarray | None = None,
        overlay_bgr_u8: np.ndarray | None = None,
        overlay_touch_mask: np.ndarray | None = None,
    ) -> None:
        """Suppress self-induced change triggers while the user tweaks overlay sliders/toggles,
        and schedule composite_ref snapshot strictly AFTER suppression ends."""
        now = time.perf_counter()
        with self._lock:
            if self._capture_exclusion_requested and self._capture_exclusion_verified is True:
                self._overlay_painted_at = now
                self._overlay_acked_gen = self._overlay_pending_gen
                return
            if self._composite_ref is not None:
                self._pre_swap_thumb = self._composite_ref
            if overlay_alpha_u8 is not None:
                self._overlay_alpha_u8 = overlay_alpha_u8
                self._overlay_layers_aligned = False
                self._overlay_align_err = 999.0
            if overlay_bgr_u8 is not None:
                self._overlay_bgr_u8 = overlay_bgr_u8
                self._overlay_layers_aligned = False
                self._overlay_align_err = 999.0
            if overlay_touch_mask is not None:
                self._update_overlay_touch_mask_unlocked(overlay_touch_mask)
            self._overlay_state_seq += 1
            self._composite_ref = None
            self._comp_full_ref = None
            self._overlay_painted_at = now
            self._overlay_acked_gen = self._overlay_pending_gen
            self._composite_ready_at = now + (settle_ms / 1000.0)
            self._overlay_paint_deadline = now + max(0.32, (settle_ms / 1000.0) + 0.15)
            self._suppress_settings_until = now + (settle_ms / 1000.0)
            self._saw_overlay_pixels = False
            self._settle_thumb_prev = None
            self._single_sq_change_streak = 0
            self._watch_change_streak = 0
            self._live_verify_active = False
            self._live_verify_rejected_streak = 0
            self._last_rejected_thumb = None
            self._rejected_since = 0.0
            self._rejected_vacated_touched = False

    def set_manual_region(self, region: list[int] | None) -> None:
        self.disable_autoplay("Board region changed")
        with self._lock:
            self._config.vision.manual_region = list(region) if region is not None else None
            if self._pending_config is not None:
                self._pending_config[0].vision.manual_region = self._config.vision.manual_region
            self._reset_lock_flag = True
            self._scan_epoch += 1

    def apply_config(self, config: AppConfig, reanalyze: bool = False) -> None:
        """Queue updated AppConfig safely; only wakes Stockfish when engine settings actually changed."""
        self.disable_autoplay("Settings changed")
        cfg_copy = deepcopy(config)
        engine_changed = False
        with self._lock:
            self._play_for_win = cfg_copy.ui.play_for_win
            prev_reanalyze = self._pending_config[1] if self._pending_config is not None else False
            self._pending_config = (cfg_copy, reanalyze or prev_reanalyze)
            if cfg_copy.engine != self._last_engine_cfg:
                self._last_engine_cfg = deepcopy(cfg_copy.engine)
                self._analysis_cache.clear()
                self._analysis_request += 1
                engine_changed = True
        if engine_changed:
            self._engine.update_config(cfg_copy.engine)

    def _apply_pending_config_on_worker(self, cfg: AppConfig, reanalyze: bool) -> None:
        with self._lock:
            # Consume the latest snapshot atomically with installation. A region
            # selection or another settings change may have arrived this tick.
            if self._pending_config is not None:
                cfg, reanalyze = self._pending_config
                self._pending_config = None
            self._config = cfg
            self._classifier.use_calibration = cfg.vision.use_calibration and self._classifier.is_calibrated
            updated_state, did_change = self._tracker.configure(
                orientation_mode=cfg.vision.orientation_mode,
                turn_mode=cfg.vision.turn_mode,
                stability_frames=cfg.vision.stability_frames,
                min_confidence=cfg.vision.min_piece_confidence,
                ignore_mouse_cursor=cfg.vision.ignore_mouse_cursor,
            )
            if not cfg.overlay.enabled:
                self._update_overlay_touch_mask_unlocked(np.zeros((8, 8), dtype=bool))
                self._overlay_alpha_u8 = None
                self._overlay_bgr_u8 = None
                self._overlay_layers_aligned = False
                self._overlay_align_err = 999.0
                self._overlay_state_seq += 1
            elif self._last_analysis is not None and self._overlay_bgr_u8 is None:
                alpha_u8, touch_mask = _estimate_overlay_alpha_and_mask_cv2(
                    self._last_analysis, cfg.overlay, self._selected_rank
                )
                self._overlay_alpha_u8 = alpha_u8
                self._overlay_layers_aligned = False
                self._overlay_align_err = 999.0
                self._update_overlay_touch_mask_unlocked(touch_mask)
                self._overlay_state_seq += 1
            if did_change and updated_state is not None:
                self._scan_epoch += 1
                self._state_committed_at = time.perf_counter()
                self._reset_turn_hl_audit_unlocked(None)
            det = self._locked_det
            cur_state = self._tracker.current_state
            is_paused = self._paused
            if is_paused and (did_change or reanalyze):
                self._force_rescan_flag = True
            session = self._autoplay

        if session is not None and cfg.vision.turn_mode != "auto":
            self._stop_session(session, "Use automatic turn tracking")

        if is_paused:
            if did_change and updated_state is not None and det is not None:
                self.state_updated.emit(updated_state, det)
            return

        if did_change and updated_state is not None and det is not None:
            self.state_updated.emit(updated_state, det)
            self._trigger_engine_for_state(updated_state, force=True)
        elif reanalyze and cur_state is not None:
            self._trigger_engine_for_state(cur_state, force=True)

    @staticmethod
    def _arrows_signature(res: AnalysisResult, ov_cfg: OverlayConfig, selected_rank: int) -> tuple[str, ...]:
        if not ov_cfg.enabled or not res.lines:
            return ()
        primary = next((ln for ln in res.lines if ln.rank == selected_rank), res.lines[0])
        drawn = [primary]
        for ln in res.lines:
            if ln.rank != primary.rank and len(drawn) < ov_cfg.num_arrows:
                drawn.append(ln)
        ucis = [ln.best_uci for ln in drawn]
        if ov_cfg.show_threat_arrow and primary.ponder_uci:
            ucis.append("p:" + primary.ponder_uci)
        return tuple(ucis)

    def _analysis_cache_key_unlocked(self, fen: str, white_at_bottom: bool) -> tuple:
        e = self._config.engine
        return (fen, e.depth, e.movetime_ms, e.use_movetime, e.multipv, white_at_bottom,
                e.stockfish_path, e.threads, e.hash_mb)

    @Slot(object, int, int)
    def _publish_analysis(self, result: AnalysisResult, request: int, epoch: int) -> None:
        # Recheck on the controller's Qt thread. A clear or reset can overtake
        # an engine callback while the UI is busy processing earlier events.
        with self._lock:
            if (self._scan_cancelled_unlocked(epoch) or request != self._analysis_request
                    or self._last_analysis is not result):
                return
        self.analysis_updated.emit(result)

    def _trigger_engine_for_state(self, state: RecognizedState, force: bool = False, *, widen: bool = False) -> None:
        emit_cached: AnalysisResult | None = None
        same_fen_warn: tuple[int, str] | None = None
        now = time.perf_counter()
        with self._lock:
            if self._scan_cancelled_unlocked():
                return
            cap_excl_ok = self._autoplay is not None or (self._capture_exclusion_requested and self._capture_exclusion_verified is True)
            cache_key = self._analysis_cache_key_unlocked(state.fen, state.white_at_bottom)
            if self._autoplay is not None and self._autoplay.play_for_win and self._autoplay.widened_fen == state.fen:
                widen = True
            if widen:
                cache_key += ("alternatives",)
            self._analysis_request += 1
            request = self._analysis_request
            target_epoch = self._scan_epoch
            if force:
                self._analysis_cache.pop(cache_key, None)
            cached_lru = self._analysis_cache.get(cache_key)
            if cached_lru is not None:
                self._analysis_cache.move_to_end(cache_key)

            # Only serve cached analysis if it reached is_final=True (prevents hover rescans during
            # Deep search from freezing the UI on a stale intermediate depth-12/14 snapshot!).
            if cached_lru is not None and cached_lru.is_final:
                # The clean scan will request analysis when it commits the board.
                if self._mode == "SCANNING_CLEAN":
                    return
                cached = cached_lru
                is_same_fen = state.fen == self._last_analyzed_fen and self._last_analysis is cached
                if not is_same_fen:
                    self._consecutive_same_fen_rescans = 0
                    self._last_rescan_reason = ""
                    self._last_analyzed_fen = state.fen
                    self._last_analysis = cached
                if is_same_fen and not cap_excl_ok:
                    self._consecutive_same_fen_rescans = min(8, self._consecutive_same_fen_rescans + 1)
                    if self._consecutive_same_fen_rescans >= 2:
                        same_fen_warn = (self._consecutive_same_fen_rescans, self._last_rescan_reason)
                if cap_excl_ok:
                    self._last_drawn_arrows_sig = self._arrows_signature(
                        cached, self._config.overlay, self._selected_rank
                    )
                    emit_cached = cached
                else:
                    backoff_s = min(0.32, self._consecutive_same_fen_rescans * 0.10)
                    alpha_u8, touch_mask = _estimate_overlay_alpha_and_mask_cv2(
                        cached, self._config.overlay, self._selected_rank
                    )
                    self._update_overlay_touch_mask_unlocked(touch_mask)
                    self._overlay_alpha_u8 = alpha_u8
                    self._overlay_bgr_u8 = None
                    self._overlay_layers_aligned = False
                    self._overlay_align_err = 999.0
                    self._overlay_state_seq += 1
                    self._last_drawn_arrows_sig = self._arrows_signature(
                        cached, self._config.overlay, self._selected_rank
                    )
                    self._pre_swap_thumb = (
                        self._composite_ref if self._composite_ref is not None else self._last_clean_thumb
                    )
                    self._composite_ref = None
                    self._comp_full_ref = None
                    self._overlay_pending_gen += 1
                    self._overlay_painted_at = now
                    self._composite_ready_at = now + 0.040 + backoff_s
                    self._overlay_paint_deadline = now + max(0.30, 0.24 + backoff_s)
                    self._saw_overlay_pixels = False
                    self._settle_thumb_prev = None
                    self._single_sq_change_streak = 0
                    self._watch_change_streak = 0
                    self._watch_change_thumb = None
                    emit_cached = cached
            else:
                if state.fen != self._last_analyzed_fen:
                    self._consecutive_same_fen_rescans = 0
                    self._last_rescan_reason = ""
                self._last_analyzed_fen = state.fen
                self._last_analysis = None

        if same_fen_warn is not None:
            logger.warning(
                "Same-FEN rescan #%d (%s); expanding DWM settle backoff to prevent flicker",
                same_fen_warn[0],
                same_fen_warn[1] or "unknown",
            )
        if emit_cached is not None:
            self._analysis_ready.emit(emit_cached, request, target_epoch)
            return

        def _on_update(res: AnalysisResult) -> None:
            if self._stop_event.is_set():
                return
            should_emit = False
            now_cb = time.perf_counter()
            with self._lock:
                # A forced search of the same FEN can supersede this request without
                # changing the scan epoch. Reject it before it can poison the cache.
                if (request != self._analysis_request or self._scan_epoch != target_epoch
                        or res.fen != state.fen or res.white_at_bottom != state.white_at_bottom):
                    return
                if res.is_final and not res.error:
                    self._analysis_cache[cache_key] = res
                    self._analysis_cache.move_to_end(cache_key)
                    while len(self._analysis_cache) > 64:
                        self._analysis_cache.popitem(last=False)
                if (
                    not self._paused
                    and self._mode != "SCANNING_CLEAN"
                    and res.fen == self._last_analyzed_fen
                ):
                    self._last_analysis = res
                    cap_excl_cb = self._autoplay is not None or (self._capture_exclusion_requested and self._capture_exclusion_verified is True)
                    new_sig = self._arrows_signature(res, self._config.overlay, self._selected_rank)
                    arrows_changed = new_sig != self._last_drawn_arrows_sig
                    self._last_drawn_arrows_sig = new_sig
                    if arrows_changed and not cap_excl_cb:
                        alpha_u8, touch_mask = _estimate_overlay_alpha_and_mask_cv2(
                            res, self._config.overlay, self._selected_rank
                        )
                        self._update_overlay_touch_mask_unlocked(touch_mask)
                        self._overlay_alpha_u8 = alpha_u8
                        self._overlay_bgr_u8 = None
                        self._overlay_layers_aligned = False
                        self._overlay_align_err = 999.0
                        self._overlay_state_seq += 1
                        if self._use_clear_ack:
                            backoff_s = min(0.32, self._consecutive_same_fen_rescans * 0.10)
                            self._pre_swap_thumb = (
                                self._composite_ref if self._composite_ref is not None else self._last_clean_thumb
                            )
                            self._composite_ref = None
                            self._comp_full_ref = None
                            self._overlay_pending_gen += 1
                            self._overlay_painted_at = now_cb
                            self._composite_ready_at = now_cb + 0.040 + backoff_s
                            self._overlay_paint_deadline = now_cb + max(0.30, 0.24 + backoff_s)
                            self._saw_overlay_pixels = False
                            self._settle_thumb_prev = None
                            self._single_sq_change_streak = 0
                            self._watch_change_streak = 0
                            self._watch_change_thumb = None
                    should_emit = True
            if should_emit:
                self._analysis_ready.emit(res, request, target_epoch)

        if widen:
            self._engine.analyze_async(state.fen, state.white_at_bottom, _on_update, min_lines=3)
        else:
            self._engine.analyze_async(state.fen, state.white_at_bottom, _on_update)

    def _begin_clean_scan(
        self, dwm_flush_ms: float = 40.0, force_commit: bool = False, reason: str = ""
    ) -> None:
        """Advance scan epoch, enter SCANNING_CLEAN, and blank overlay only when capture sees it."""
        now = time.perf_counter()
        skip_blank = False
        with self._lock:
            skip_blank = self._capture_exclusion_requested and self._capture_exclusion_verified is True
            extra_ms = 0.0 if skip_blank else min(60.0, self._consecutive_same_fen_rescans * 20.0)
            self._mode = "SCANNING_CLEAN"
            self._scan_epoch += 1
            self._composite_ref = None
            self._comp_full_ref = None
            self._pre_swap_thumb = None
            self._prev_overlay_touch_mask = np.zeros((8, 8), dtype=bool)
            self._overlay_touch_mask = np.zeros((8, 8), dtype=bool)
            self._overlay_alpha_u8 = None
            self._overlay_bgr_u8 = None
            self._overlay_layers_aligned = False
            self._overlay_align_err = 999.0
            self._overlay_state_seq += 1
            self._last_drawn_arrows_sig = ()
            self._settle_prev_bgr = None
            self._settle_started_at = 0.0
            self._settle_prev_seq = -1
            self._settle_last_motion_at = 0.0
            self._clean_scan_started_at = now
            self._single_sq_change_streak = 0
            self._watch_change_streak = 0
            self._watch_change_thumb = None
            self._scan_state_none_streak = 0
            self._live_verify_active = False
            self._live_verify_prev_bgr = None
            self._live_verify_rejected_streak = 0
            self._last_rejected_thumb = None
            self._rejected_since = 0.0
            self._rejected_vacated_touched = False
            self._need_cache_invalidate = True
            self._last_rescan_reason = reason
            self._dwm_flush_until = now if skip_blank else (now + ((dwm_flush_ms + extra_ms) / 1000.0))
            if force_commit:
                self._pending_force_commit = True
            if self._use_clear_ack and not skip_blank:
                self._clear_ack_event.clear()
        if not skip_blank:
            self.clear_overlay_requested.emit()

    def _get_excluded_rects(self) -> tuple[tuple[float, float, float, float], ...]:
        with self._lock:
            provider = self._excluded_rects_provider
        if provider is None:
            return ()
        try:
            return tuple(provider())
        except Exception:
            return ()

    def _emit_telemetry(self, t: PipelineTelemetry, force: bool = False) -> None:
        """Throttle steady-state telemetry signals (~5Hz) while emitting status transitions immediately."""
        now = time.perf_counter()
        if (
            force
            or t.status != self._last_tel_status
            or t.error != self._last_tel_error
            or (now - self._last_tel_emit) >= 0.20
        ):
            self._last_tel_emit = now
            self._last_tel_status = t.status
            self._last_tel_error = t.error
            self.telemetry_updated.emit(t)

    def _loop(self) -> None:
        # Pending settings, calibration and cache invalidation also call external
        # components. A failure there must never leave autoplay armed on a dead worker.
        while not self._stop_event.is_set():
            try:
                self._run_scans()
            except Exception as exc:
                self.disable_autoplay("Scan failed")
                logger.exception("Pipeline setup error: %s", exc)
                with self._lock:
                    self._scan_epoch += 1
                    self._reset_lock_flag = True
                self.telemetry_updated.emit(PipelineTelemetry(status="Error", error=str(exc)))
                self._stop_event.wait(0.4)

    def _run_scans(self) -> None:
        fps_smooth = 0.0
        last_step_t = 0.0
        next_deadline = time.perf_counter()
        timer_boosted = False
        if _WINMM is not None:
            try:
                timer_boosted = _WINMM.timeBeginPeriod(1) == 0
            except Exception:
                timer_boosted = False

        try:
            while not self._stop_event.is_set():
                tick_start = time.perf_counter()

                with self._lock:
                    paused = self._paused
                    reset_lock = self._reset_lock_flag
                    clear_calib_req = self._clear_calib_flag
                    pending_cfg = self._pending_config
                    self._reset_lock_flag = False
                    self._clear_calib_flag = False
                    # Only consume active-scanning commands when NOT paused!
                    if not paused:
                        force_rescan = self._force_rescan_flag
                        calibrate_req = self._calibrate_flag
                        self._force_rescan_flag = False
                        self._calibrate_flag = False
                    else:
                        force_rescan = False
                        calibrate_req = self._calibrate_flag
                        self._calibrate_flag = False
                    scan_interval = self._config.vision.scan_interval_ms / 1000.0
                    locked_rect = self._locked_det.rect if self._locked_det else None

                if pending_cfg is not None:
                    self._apply_pending_config_on_worker(*pending_cfg)

                if clear_calib_req:
                    self._classifier.clear_calibration(get_default_calibration_path())
                    with self._lock:
                        self._config.vision.use_calibration = False
                        self._last_clean_board_bgr = None
                        self._last_clean_cls = None
                    if not paused:
                        force_rescan = True

                # Process reset_lock even while paused so set_manual_region / Reset Lock / Auto-Detect
                # NEVER get silently dropped!
                if reset_lock:
                    self._engine.cancel_current()
                    with self._lock:
                        self._locked_det = None
                        self._mode = "SEARCHING"
                        self._empty_search_streak = 0
                        self._scan_epoch += 1
                        self._composite_ref = None
                        self._comp_full_ref = None
                        self._pre_swap_thumb = None
                        self._prev_overlay_touch_mask = np.zeros((8, 8), dtype=bool)
                        self._overlay_touch_mask = np.zeros((8, 8), dtype=bool)
                        self._overlay_alpha_u8 = None
                        self._overlay_bgr_u8 = None
                        self._overlay_layers_aligned = False
                        self._overlay_shift_xy = (0, 0)
                        self._overlay_align_err = 999.0
                        self._overlay_state_seq += 1
                        self._state_committed_at = 0.0
                        self._reset_turn_hl_audit_unlocked(None)
                        self._last_clean_board_bgr = None
                        self._last_clean_thumb = None
                        self._last_clean_cls = None
                        self._settle_prev_bgr = None
                        self._last_analyzed_fen = None
                        self._last_analysis = None
                        self._last_drawn_arrows_sig = ()
                        self._pending_force_commit = False
                        self._consecutive_same_fen_rescans = 0
                        self._live_verify_active = False
                        self._live_verify_prev_bgr = None
                        self._live_verify_rejected_streak = 0
                        self._last_rejected_thumb = None
                        self._rejected_since = 0.0
                        self._rejected_vacated_touched = False
                        self._clean_tried_thumb = None
                        self._need_cache_invalidate = True
                        self._tracker.reset()
                        self._dwm_flush_until = time.perf_counter() + 0.045
                    self.clear_overlay_requested.emit()
                    self.board_detected.emit(None)
                    locked_rect = None

                if paused:
                    if calibrate_req:
                        self.calibration_finished.emit(False, "Resume scanning before calibrating.")
                    self._emit_telemetry(
                        PipelineTelemetry(status="Paused", board_rect=locked_rect, fps=0.0)
                    )
                    self._stop_event.wait(0.15)
                    continue

                if force_rescan and not reset_lock:
                    self._engine.cancel_current()
                    with self._lock:
                        self._last_analyzed_fen = None
                        self._last_analysis = None
                        self._analysis_cache.clear()
                        self._last_clean_board_bgr = None
                        self._last_clean_thumb = None
                        self._last_clean_cls = None
                        self._comp_full_ref = None
                        self._consecutive_same_fen_rescans = 0
                    self._begin_clean_scan(dwm_flush_ms=40.0, force_commit=True, reason="force_rescan")

                if calibrate_req:
                    self._handle_calibration()
                    continue

                # Wait for UI clear_drawings ACK (bounded) + fast DWM compositor flush (expands on false rescans)
                if not self._clear_ack_event.is_set():
                    self._clear_ack_event.wait(timeout=0.09)
                    with self._lock:
                        post_ack_s = 0.035 + min(0.060, self._consecutive_same_fen_rescans * 0.020)
                        self._dwm_flush_until = max(self._dwm_flush_until, time.perf_counter() + post_ack_s)
                    self._clear_ack_event.set()

                with self._lock:
                    flush_until = self._dwm_flush_until
                now = time.perf_counter()
                if now < flush_until:
                    self._stop_event.wait(min(0.015, flush_until - now))
                    continue

                with self._lock:
                    need_inv = self._need_cache_invalidate
                    self._need_cache_invalidate = False
                if need_inv and hasattr(self._capturer, "invalidate_cache"):
                    self._capturer.invalidate_cache()

                step_now = time.perf_counter()
                if last_step_t > 0.0:
                    dt = max(1e-4, step_now - last_step_t)
                    inst_fps = min(120.0, 1.0 / dt)
                    fps_smooth = inst_fps if fps_smooth == 0.0 else (0.85 * fps_smooth + 0.15 * inst_fps)
                last_step_t = step_now

                try:
                    session = self._autoplay
                    if session and self._board_interrupted(session):
                        self._stop_event.wait(0.05)
                        continue
                    if session and session.finish_candidate is not None:
                        if self._finish_visible_game(session):
                            continue
                        # Allow the result card to animate in before re-detection
                        # can mistake a partially covered board for a moved one.
                        if time.monotonic() < session.finish_settle_until:
                            self._stop_event.wait(0.04)
                            continue
                    self._step_once(fps_smooth)
                    if session is not None and self._autoplay is session:
                        try:
                            self._check_autoplay()
                        except Exception as exc:
                            if not self._board_interrupted(session):
                                self._stop_session(session, str(exc))
                except mss.exception.ScreenShotError:
                    self.disable_autoplay("Capture failed")
                    if self.locked_detection is not None:
                        self._drop_board_lock()
                    self.telemetry_updated.emit(
                        PipelineTelemetry(status="Waiting for Desktop", fps=0.0)
                    )
                    self._stop_event.wait(0.4)
                    continue
                except Exception as exc:
                    self.disable_autoplay("Scan failed")
                    logger.exception("Pipeline step error: %s", exc)
                    self.telemetry_updated.emit(
                        PipelineTelemetry(status="Error", error=str(exc), fps=fps_smooth)
                    )

                with self._lock:
                    cur_mode = self._mode
                    empty_streak = self._empty_search_streak
                    none_streak = self._scan_state_none_streak
                    lv_rej_streak = self._live_verify_rejected_streak
                    active_burst = (
                        cur_mode == "WATCHING_LOCKED"
                        and (
                            (self._live_verify_active and lv_rej_streak == 0)
                            or self._watch_change_streak > 0
                            or self._composite_ref is None
                        )
                    )
                    lv_waiting_effect = cur_mode == "WATCHING_LOCKED" and self._live_verify_active and lv_rej_streak > 0
                now_end = time.perf_counter()
                if cur_mode == "SEARCHING":
                    # Back off smoothly when no board is visible so idle CPU stays near 1%
                    idle_interval = min(0.75, 0.35 + empty_streak * 0.08)
                    sleep_time = max(0.05, idle_interval - (now_end - tick_start))
                    next_deadline = now_end + sleep_time
                    self._stop_event.wait(sleep_time)
                elif cur_mode == "SCANNING_CLEAN":
                    # Pace occluded/invalid retries at 35ms so full-64 ONNX never starves Stockfish/DWM
                    target_step = 0.035 if none_streak > 0 else min(scan_interval, 0.010)
                    sleep_time = target_step - (now_end - tick_start)
                    next_deadline = now_end + max(0.0, sleep_time)
                    if sleep_time > 0.001:
                        self._stop_event.wait(sleep_time)
                else:
                    # 125Hz (8ms) burst pacing while a move/premove or DWM settle is actively in flight;
                    # 30ms pacing while waiting out a transient capture effect / occlusion rejection;
                    # drift-free 60Hz (16.6ms) while steady/idle to keep background CPU near ~1%.
                    if lv_waiting_effect:
                        target_step = 0.030
                    elif active_burst and scan_interval <= 0.025:
                        target_step = 0.008
                    else:
                        target_step = (1.0 / 60.0) if scan_interval <= 0.017 else scan_interval
                    next_deadline += target_step
                    if next_deadline < now_end:
                        next_deadline = now_end
                    sleep_time = next_deadline - now_end
                    if sleep_time > 0.0005:
                        self._stop_event.wait(sleep_time)
        finally:
            if timer_boosted and _WINMM is not None:
                try:
                    _WINMM.timeEndPeriod(1)
                except Exception:
                    pass
            self._capturer.close_thread()

    def _capture_fresh_region(self, *bounds: int) -> np.ndarray:
        """Bypass cached DXGI frames for input verification and calibration."""
        if hasattr(self._capturer, "invalidate_cache"):
            self._capturer.invalidate_cache()
        image = self._capturer.capture_region(*bounds)
        if not getattr(self._capturer, "last_frame_is_new", True):
            raise RuntimeError("No fresh board capture")
        return image

    def _handle_calibration(self) -> None:
        with self._lock:
            det = self._locked_det
            ori_mode = self._config.vision.orientation_mode
        if det is None:
            self.calibration_finished.emit(False, "No board locked — detect a starting board first.")
            return

        self._engine.cancel_current()
        skip_wait = self.is_capture_exclusion_verified
        self._begin_clean_scan(dwm_flush_ms=100.0, force_commit=True, reason="calibration")
        if not skip_wait:
            self._clear_ack_event.wait(timeout=0.12)
            self._stop_event.wait(0.095)
        if self._stop_event.is_set():
            return

        try:
            x0, y0, w, h = det.rect.int_bounds()
            board_bgr = self._capture_fresh_region(x0, y0, w, h)
            white_hint: bool | None = None
            if ori_mode == "white":
                white_hint = True
            elif ori_mode == "black":
                white_hint = False

            resolved_white = self._classifier.calibrate_from_starting_board(
                board_bgr, white_at_bottom=white_hint
            )
            self._classifier.save_calibration(get_default_calibration_path())
            with self._lock:
                self._config.vision.use_calibration = True
                self._last_analyzed_fen = None
                self._last_analysis = None
                self._last_clean_board_bgr = None
                self._last_clean_thumb = None
                self._last_clean_cls = None
                self._pending_force_commit = True
            self.calibration_finished.emit(
                True,
                f"Calibrated ({'White' if resolved_white else 'Black'} bottom).",
            )
        except Exception as exc:
            logger.warning("Calibration rejected: %s", exc)
            self.calibration_finished.emit(False, f"Calibration failed: {exc}")

    def _step_once(self, fps_smooth: float) -> None:
        with self._lock:
            mode = self._mode
        if mode == "SEARCHING":
            self._step_searching(fps_smooth)
        elif mode == "SCANNING_CLEAN":
            self._step_scanning_clean(fps_smooth)
        else:
            self._step_watching_locked(fps_smooth)

    def _step_searching(self, fps_smooth: float) -> None:
        t0 = time.perf_counter()
        with self._lock:
            epoch = self._scan_epoch
            manual = list(self._config.vision.manual_region) if self._config.vision.manual_region else None
            mon_idx = self._config.vision.monitor_index

        if manual is not None:
            ml, mt, mw, mh = manual
            try:
                region_bgr, actual_l, actual_t = self._capturer.capture_region_with_origin(ml, mt, mw, mh)
            except ValueError:
                self.telemetry_updated.emit(
                    PipelineTelemetry(
                        status="Manual Region Off-Screen",
                        error="Selected region is outside current displays — click Auto-Detect or Region.",
                        fps=fps_smooth,
                    )
                )
                return
            t1 = time.perf_counter()
            det = self._detector.detect_in_manual_region(region_bgr, actual_l, actual_t, monitor_index=mon_idx)
            t2 = time.perf_counter()
        else:
            # Alternate a virtual desktop search with individual outputs after a miss.
            # A wide composite can lose grid lines when downsampled or miss a GPU
            # window in GDI. Keep full scans for boards spanning display boundaries.
            target = mon_idx
            if mon_idx == 0 and self._search_monitor_cursor % 2:
                monitors = [m.index for m in self._capturer.list_monitors() if m.index > 0]
                if len(monitors) > 1:
                    target = monitors[(self._search_monitor_cursor // 2) % len(monitors)]
            screen_bgr, mon_info = self._capturer.capture_monitor(target)
            t1 = time.perf_counter()
            excluded = self._get_excluded_rects()
            det = self._detector.detect(
                screen_bgr,
                offset_x=mon_info.left,
                offset_y=mon_info.top,
                monitor_index=mon_info.index,
                excluded_rects=excluded,
            )
            t2 = time.perf_counter()

        cap_ms = (t1 - t0) * 1000.0
        det_ms = (t2 - t1) * 1000.0

        if manual is None and mon_idx == 0 and det is None:
            self._search_monitor_cursor += 1
        else:
            self._search_monitor_cursor = 0

        if det is None:
            with self._lock:
                self._empty_search_streak = min(20, self._empty_search_streak + 1)
            self._emit_telemetry(
                PipelineTelemetry(
                    status="Scanning • No Board",
                    capture_ms=cap_ms,
                    detect_ms=det_ms,
                    fps=fps_smooth,
                )
            )
            return

        with self._lock:
            if self._scan_cancelled_unlocked(epoch):
                return
            self._empty_search_streak = 0
            self._locked_det = det
            self._mode = "SCANNING_CLEAN"
            self._scan_epoch += 1
            self._composite_ref = None
            self._last_clean_board_bgr = None
            self._last_clean_thumb = None
            self._last_clean_cls = None
            self._settle_prev_bgr = None
            self._settle_started_at = 0.0
            self._clean_scan_started_at = time.perf_counter()
        self.board_detected.emit(det)
        self._emit_telemetry(
            PipelineTelemetry(
                status="Board Found • Classifying",
                board_rect=det.rect,
                detection_confidence=det.confidence,
                capture_ms=cap_ms,
                detect_ms=det_ms,
                fps=fps_smooth,
            ),
            force=True,
        )

    def _capture_locked_padded(self, det: BoardDetection, pad: int = 12) -> tuple[np.ndarray, int, int]:
        x0, y0, w, h = det.rect.int_bounds()
        # Use capture_region so padded dimensions & board crop (w, h) match WATCHING_LOCKED 100%!
        padded = self._capturer.capture_region(x0 - pad, y0 - pad, w + 2 * pad, h + 2 * pad)
        return padded, pad, pad

    def _step_scanning_clean(self, fps_smooth: float) -> None:
        with self._lock:
            epoch = self._scan_epoch
            det = self._locked_det
            force_commit = self._pending_force_commit
            prev_clean_bgr = self._last_clean_board_bgr
            prev_clean_thumb = self._last_clean_thumb
            prev_clean_cls = self._last_clean_cls
            cur_state = self._tracker.current_state
            settle_prev = self._settle_prev_bgr
            settle_started = self._settle_started_at
            settle_prev_seq = self._settle_prev_seq
            settle_last_motion = self._settle_last_motion_at
            scan_started = self._clean_scan_started_at
            stab_frames = self._config.vision.stability_frames
        if det is None:
            with self._lock:
                self._mode = "SEARCHING"
            return

        t0 = time.perf_counter()
        try:
            padded_bgr, pad_x, pad_y = self._capture_locked_padded(det, pad=12)
        except ValueError:
            self._drop_board_lock()
            return
        t1 = time.perf_counter()
        is_dxgi_cap, cap_seq = self._capturer_frame_meta()

        board_bgr = extract_board_crop_from_padded(padded_bgr, pad_x, pad_y, det.rect)
        now = time.perf_counter()

        # 1. True 2-frame pixel-level animation settling (~16-45ms) BEFORE running CNN:
        # Runs both on live moves AND initial/post-window-switch re-locks so Alt-Tab fade-ins
        # or mid-slide opponent pieces (e.g. e7->e6 during e7->e5) are never committed mid-flight,
        # even when DXGI WAIT_TIMEOUT returns a cached duplicate frame between browser vsyncs!
        if not force_commit and (stab_frames == 1 or is_dxgi_cap):
            settle_status = "Tracking Move..." if prev_clean_bgr is not None else "Board Found • Classifying"
            if settle_prev is None:
                with self._lock:
                    self._settle_prev_bgr = board_bgr
                    self._settle_started_at = now
                    self._settle_prev_seq = cap_seq
                    self._settle_last_motion_at = now
                self.telemetry_updated.emit(
                    PipelineTelemetry(
                        status=settle_status,
                        board_rect=det.rect,
                        detection_confidence=det.confidence,
                        capture_ms=(t1 - t0) * 1000.0,
                        fps=fps_smooth,
                    )
                )
                return
            if settle_started == 0.0 or (now - settle_started) < 0.9:
                anim_frac = compute_square_change_fractions(board_bgr, settle_prev, pixel_thr=16)
                if float(anim_frac.max()) > 0.06:
                    with self._lock:
                        self._settle_prev_bgr = board_bgr
                        self._settle_prev_seq = cap_seq
                        self._settle_last_motion_at = now
                        if self._settle_started_at == 0.0:
                            self._settle_started_at = now
                    self.telemetry_updated.emit(
                        PipelineTelemetry(
                            status=settle_status,
                            board_rect=det.rect,
                            detection_confidence=det.confidence,
                            capture_ms=(t1 - t0) * 1000.0,
                            fps=fps_smooth,
                        )
                    )
                    return
                if is_dxgi_cap and cap_seq == settle_prev_seq and (now - settle_last_motion) < 0.050:
                    # Instant-landed fast path on clean board_bgr: if a brand-new exact 2-square
                    # last-move highlight matches ALL dirty squares (no extra mid-slide or capture-effect
                    # squares!), skip the remaining DXGI cached-frame quiet dwell immediately.
                    fast_landed = False
                    if (
                        prev_clean_thumb is not None
                        and prev_clean_thumb.shape == (128, 128, 3)
                        and cur_state is not None
                    ):
                        hl_f, pm_f = detect_highlight_layers(board_bgr, det.light_rgb, det.dark_rgb)
                        if not pm_f and len(hl_f) == 2:
                            prev_hl_f = (
                                frozenset(cur_state.highlighted_squares[:2])
                                if len(cur_state.highlighted_squares) == 2
                                else frozenset()
                            )
                            hl_f_set = frozenset(hl_f)
                            if hl_f_set != prev_hl_f:
                                bt_f = _to_thumb_128(board_bgr)
                                df_f = compute_square_change_fractions(bt_f, prev_clean_thumb, pixel_thr=14)
                                if (
                                    float(df_f[hl_f[0][0], hl_f[0][1]]) > 0.08
                                    and float(df_f[hl_f[1][0], hl_f[1][1]]) > 0.08
                                ):
                                    extra_dirty = [
                                        (r, c)
                                        for r in range(8)
                                        for c in range(8)
                                        if float(df_f[r, c]) > 0.08 and (r, c) not in hl_f_set
                                    ]
                                    if not extra_dirty:
                                        fast_landed = True
                    if not fast_landed:
                        return

        # Compute dirty squares relative to previous clean board (enables ~5-10ms incremental CNN!)
        dirty_indices: list[int] | None = None
        if (
            not force_commit
            and prev_clean_bgr is not None
            and prev_clean_cls is not None
            and prev_clean_bgr.shape == board_bgr.shape
        ):
            dirty_frac = compute_square_change_fractions(board_bgr, prev_clean_bgr, pixel_thr=12)
            dirty_indices = [r * 8 + c for r in range(8) for c in range(8) if dirty_frac[r, c] > 0.025]

        need_verify = (
            det.source != "manual"
            and (dirty_indices is None or len(dirty_indices) > 8 or self._clean_scan_count % 10 == 0)
        )
        if need_verify:
            verified = self._detector.verify_locked_board(
                padded_bgr, det.rect, pad_x=pad_x, pad_y=pad_y, source="locked"
            )
            if verified is None:
                self._drop_board_lock()
                return
            if not verified.rect.is_close_to(det.rect, pos_tol=1.5, size_tol=1.5):
                old_x0, old_y0, _, _ = det.rect.int_bounds()
                new_x0, new_y0, _, _ = verified.rect.int_bounds()
                pad_x = pad_x + (new_x0 - old_x0)
                pad_y = pad_y + (new_y0 - old_y0)
                det = verified
                board_bgr = extract_board_crop_from_padded(padded_bgr, pad_x, pad_y, det.rect)
                dirty_indices = None
                with self._lock:
                    if self._scan_cancelled_unlocked(epoch):
                        return
                    self._locked_det = det
                    self._last_clean_board_bgr = None
                    self._last_clean_cls = None
                self.board_detected.emit(det)
        t2 = time.perf_counter()

        # 2. Run incremental dirty-square CNN with BOTH sanity AND legal-continuation safety fallback!
        self._clean_scan_count += 1
        used_incremental = False
        if dirty_indices is not None and prev_clean_cls is not None:
            dirty_indices = _expand_king_dirty_indices(dirty_indices, prev_clean_cls.grid)
        if dirty_indices is not None and prev_clean_cls is not None and len(dirty_indices) <= 14:
            raw_inc = self._classifier.classify_dirty_squares(board_bgr, prev_clean_cls, dirty_indices)
            used_incremental = True
            if not _has_valid_king_counts(raw_inc.grid):
                # Never let incremental partial reads collapse 0 or 2 Kings before verifying full board!
                classification = self._classifier.classify_board(board_bgr)
                with self._lock:
                    classification = self._tracker.repair_classification(classification)
                used_incremental = False
            else:
                with self._lock:
                    classification = self._tracker.repair_classification(raw_inc)
                    is_expected = self._tracker.is_expected_incremental_grid(classification.grid)
                if not is_expected:
                    # Non-legal jump or invalid grid -> immediately verify via full 64-square CNN so
                    # a low-contrast missed square can NEVER corrupt _last_clean_cls!
                    classification = self._classifier.classify_board(board_bgr)
                    with self._lock:
                        classification = self._tracker.repair_classification(classification)
                    used_incremental = False
        else:
            classification = self._classifier.classify_board(board_bgr)
            with self._lock:
                classification = self._tracker.repair_classification(classification)

        highlights, premove_sqs = detect_highlight_layers(board_bgr, det.light_rgb, det.dark_rgb)

        with self._lock:
            if self._scan_cancelled_unlocked(epoch):
                return
            state = self._tracker.update(
                classification, highlights, force_commit=force_commit, premove_squares=premove_sqs
            )
            if state is not None:
                self._pending_force_commit = False
        t3 = time.perf_counter()

        cap_ms = (t1 - t0) * 1000.0
        det_ms = (t2 - t1) * 1000.0
        cls_ms = (t3 - t2) * 1000.0

        if state is None:
            with self._lock:
                self._scan_state_none_streak += 1
                self._settle_prev_bgr = board_bgr
                # Reset settle timer while occluded so returning from another window >0.9s later
                # still gets a fresh 2-frame animation settle before classification!
                self._settle_started_at = 0.0
                if used_incremental:
                    self._last_clean_board_bgr = None
                    self._last_clean_cls = None
            stuck_sec = time.perf_counter() - scan_started
            status_msg = "Board Blocked / Occluded" if stuck_sec > 1.4 else "Stabilizing Position..."
            self.telemetry_updated.emit(
                PipelineTelemetry(
                    status=status_msg,
                    board_rect=det.rect,
                    detection_confidence=det.confidence,
                    recognition_confidence=classification.mean_confidence,
                    capture_ms=cap_ms,
                    detect_ms=det_ms,
                    classify_ms=cls_ms,
                    fps=fps_smooth,
                )
            )
            return

        # Position committed! Save clean board baseline + 128x128 watch thumb and enter 60Hz WATCHING_LOCKED
        clean_thumb = _to_thumb_128(board_bgr)
        state_changed = True
        with self._lock:
            if self._scan_cancelled_unlocked(epoch):
                return
            prev_cls = self._last_clean_cls
            prev_bgr = self._last_clean_board_bgr
            held_premove = bool(premove_sqs) and (state.grid != classification.grid)
            state_changed = (
                self._last_analyzed_fen is None or state.fen != self._last_analyzed_fen or not held_premove
            )
            self._scan_state_none_streak = 0
            if not held_premove:
                self._last_clean_board_bgr = board_bgr
                self._last_clean_thumb = clean_thumb
                self._last_clean_cls = classification
            elif prev_bgr is None or prev_cls is None:
                self._last_clean_board_bgr = board_bgr
                self._last_clean_thumb = clean_thumb
                self._last_clean_cls = PieceClassification(
                    grid=state.grid,
                    confidences=state.confidences,
                    mean_confidence=state.mean_confidence,
                    min_confidence=state.min_confidence,
                    inference_ms=classification.inference_ms,
                    class_probs=classification.class_probs,
                )
            self._settle_prev_bgr = None
            self._settle_started_at = 0.0
            self._mode = "WATCHING_LOCKED"
            self._scan_epoch += 1
            self._composite_ref = clean_thumb
            self._comp_full_ref = board_bgr
            self._pre_swap_thumb = clean_thumb
            self._composite_ready_at = time.perf_counter()
            self._state_committed_at = self._composite_ready_at
            self._reset_turn_hl_audit_unlocked(None)
            self._single_sq_change_streak = 0
            self._watch_change_streak = 0
            self._live_verify_active = False
            self._live_verify_prev_bgr = None
            self._live_verify_rejected_streak = 0
            self._last_rejected_thumb = None
            self._rejected_since = 0.0
            self._rejected_vacated_touched = False

        if state_changed:
            self.state_updated.emit(state, det)
        self._trigger_engine_for_state(state, force=False)

        self._emit_telemetry(
            PipelineTelemetry(
                status="Locked • Analyzing",
                board_rect=det.rect,
                detection_confidence=det.confidence,
                recognition_confidence=state.mean_confidence,
                capture_ms=cap_ms,
                detect_ms=det_ms,
                classify_ms=cls_ms,
                fps=fps_smooth,
            ),
            force=True,
        )

    def _lock_composite_ref_on_settle(
        self,
        det: BoardDetection,
        board_thumb: np.ndarray,
        expect_overlay: bool,
        fps_smooth: float,
    ) -> None:
        """Lock composite watch + full-res overlay reference after DWM finishes compositing,
        refresh untouched clean baseline pixels (preventing multi-move drift), and check for
        a premove played directly under the arrow during the 75ms settle window."""
        x0, y0, w, h = det.rect.int_bounds()
        try:
            comp_full = self._capturer.capture_region(x0, y0, w, h)
        except ValueError:
            self._drop_board_lock()
            return
        if float(comp_full.std()) < 6.0:
            return
        comp_thumb = _to_thumb_128(comp_full)

        with self._lock:
            if self._mode != "WATCHING_LOCKED" or self._paused or self._locked_det != det:
                return
            alpha_u8 = self._overlay_alpha_u8
            ov_bgr_u8 = self._overlay_bgr_u8
            layers_aligned = self._overlay_layers_aligned
            shift_hint = self._overlay_shift_xy
            align_err_settle = self._overlay_align_err
            touch_mask = self._overlay_touch_mask.copy()
            prev_clean_bgr = self._last_clean_board_bgr
            prev_clean_cls = self._last_clean_cls
            cur_state = self._tracker.current_state

            # Refresh clean baseline B0 on untouched (alpha==0) squares whose pixels didn't change
            # so multi-move zero-blank sequences never accumulate any residual noise!
            sq_diff_clean: np.ndarray | None = None
            if prev_clean_bgr is not None and prev_clean_bgr.shape == comp_full.shape:
                sq_diff_clean = compute_square_change_fractions(
                    comp_thumb, _to_thumb_128(prev_clean_bgr), pixel_thr=14
                )
                if not expect_overlay or not bool(touch_mask.any()):
                    if int((sq_diff_clean > 0.12).sum()) < 2 and float(sq_diff_clean.max()) <= 0.22:
                        self._last_clean_board_bgr = comp_full
                        self._last_clean_thumb = comp_thumb
                        prev_clean_bgr = comp_full
                else:
                    refresh_sq = (~touch_mask) & (sq_diff_clean < 0.12)
                    if bool(refresh_sq.any()):
                        bh, bw = comp_full.shape[:2]
                        updated_b0 = prev_clean_bgr.copy()
                        sw_f, sh_f = bw / 8.0, bh / 8.0
                        for r in range(8):
                            for c in range(8):
                                if refresh_sq[r, c]:
                                    ry0 = int(round(r * sh_f))
                                    ry1 = min(bh, int(round((r + 1) * sh_f)))
                                    rx0 = int(round(c * sw_f))
                                    rx1 = min(bw, int(round((c + 1) * sw_f)))
                                    updated_b0[ry0:ry1, rx0:rx1] = comp_full[ry0:ry1, rx0:rx1]
                        self._last_clean_board_bgr = updated_b0
                        self._last_clean_thumb = _to_thumb_128(updated_b0)
                        prev_clean_bgr = updated_b0

            self._composite_ref = comp_thumb
            self._comp_full_ref = comp_full
            self._pre_swap_thumb = comp_thumb
            self._prev_overlay_touch_mask = touch_mask
            self._settle_thumb_prev = None
            self._single_sq_change_streak = 0
            self._watch_change_streak = 0
            self._last_rejected_thumb = None
            self._rejected_since = 0.0
            self._rejected_vacated_touched = False

        # Align Qt overlay layers to DWM capture coordinates to cancel +/-1..3px Windows HiDPI shift!
        # Persisting the aligned layers eliminates false static-board settle_premove_fallback clears AND
        # gives pixel-exact differential & direct unblending on every future move.
        if (
            expect_overlay
            and ov_bgr_u8 is not None
            and alpha_u8 is not None
            and prev_clean_bgr is not None
            and prev_clean_bgr.shape == comp_full.shape
            and bool(touch_mask.any())
            and not layers_aligned
        ):
            dx_ov, dy_ov, align_err = _estimate_overlay_shift(
                comp_full, prev_clean_bgr, alpha_u8, ov_bgr_u8, max_r=3, hint_xy=shift_hint
            )
            if dx_ov == 0 and dy_ov == 0 and shift_hint != (0, 0) and align_err >= 12.0:
                # A move under our arrow during settle raised align_err; preserve verified HiDPI shift!
                dx_ov, dy_ov = shift_hint
            align_err_settle = align_err
            a_aligned, ov_aligned = _resize_overlay_layers(
                alpha_u8, ov_bgr_u8, comp_full.shape[0], comp_full.shape[1]
            )
            if dx_ov != 0 or dy_ov != 0:
                a_aligned = _shift_overlay_layer(a_aligned, dx_ov, dy_ov)
                ov_aligned = _shift_overlay_layer(ov_aligned, dx_ov, dy_ov)
            alpha_u8 = a_aligned
            ov_bgr_u8 = ov_aligned
            with self._lock:
                if self._mode == "WATCHING_LOCKED" and not self._paused and self._locked_det == det:
                    self._overlay_alpha_u8 = a_aligned
                    self._overlay_bgr_u8 = ov_aligned
                    self._overlay_layers_aligned = True
                    self._overlay_align_err = align_err
                    if align_err < 10.0:
                        self._overlay_shift_xy = (dx_ov, dy_ov)

        # Bonus check: catch ANY move (including low-contrast White King on light corner square!)
        # played ON or spanning touch_mask DURING the overlay paint / settings settle window,
        # without ever poisoning _comp_full_ref with queued premoves or swallowing uncommitted moves!
        committed_pm = False
        unb_for_heal: np.ndarray | None = None
        if (
            expect_overlay
            and ov_bgr_u8 is not None
            and alpha_u8 is not None
            and prev_clean_bgr is not None
            and prev_clean_cls is not None
            and cur_state is not None
            and prev_clean_bgr.shape == comp_full.shape
            and bool(touch_mask.any())
        ):
            exp_c0_full = _composite_expected_board(prev_clean_bgr, alpha_u8, ov_bgr_u8)
            exp_c0_128 = _to_thumb_128(exp_c0_full)
            # Use pixel_thr=10 on overlay-touched squares because opacity=1.0 glow arrows (1-alpha ~ 0.20)
            # attenuate a 75-RGB underlying piece move down to ~15 RGB in the composited frame!
            pm_frac_base = compute_square_change_fractions(comp_thumb, exp_c0_128, pixel_thr=16)
            pm_frac_touch = compute_square_change_fractions(comp_thumb, exp_c0_128, pixel_thr=10)
            pm_frac = np.where(touch_mask, pm_frac_touch, pm_frac_base)
            touched_pm = np.where(touch_mask, pm_frac_touch, 0.0)
            pm_changed_cnt = int((pm_frac > 0.14).sum())
            if pm_changed_cnt >= 2 or (pm_changed_cnt >= 1 and float(pm_frac.max()) > 0.24):
                unb_direct = _direct_unblend_board(comp_full, alpha_u8, ov_bgr_u8)
                unb_for_heal = unb_direct
                dirty_idx = [r * 8 + c for r in range(8) for c in range(8) if pm_frac[r, c] > 0.08]
                dirty_idx = _expand_king_dirty_indices(dirty_idx, cur_state.grid)
                if len(dirty_idx) >= 2:
                    if len(dirty_idx) <= 14:
                        cls_pm = self._classifier.classify_dirty_squares(unb_direct, prev_clean_cls, dirty_idx)
                        if not _has_valid_king_counts(cls_pm.grid):
                            cls_pm = self._classifier.classify_board(unb_direct)
                    else:
                        cls_pm = self._classifier.classify_board(unb_direct)
                    with self._lock:
                        cls_pm = self._tracker.repair_classification(cls_pm)
                    is_exp = False
                    if cls_pm.grid != cur_state.grid and validate_raw_grid(cls_pm.grid)[0]:
                        with self._lock:
                            is_exp = self._tracker.is_expected_incremental_grid(cls_pm.grid)
                    if cls_pm.grid != cur_state.grid and not is_exp and len(dirty_idx) <= 14:
                        cls_full_pm = self._classifier.classify_board(unb_direct)
                        with self._lock:
                            cls_full_pm = self._tracker.repair_classification(cls_full_pm)
                            if validate_raw_grid(cls_full_pm.grid)[0]:
                                cls_pm = cls_full_pm
                                is_exp = self._tracker.is_expected_incremental_grid(cls_pm.grid)
                    held_pm = False
                    vacated_pm = sum(
                        1
                        for r in range(8)
                        for c in range(8)
                        if cur_state.grid[r][c] != "." and cls_pm.grid[r][c] == "."
                    )
                    if cls_pm.grid != cur_state.grid:
                        highlights, premove_sqs = detect_highlight_layers(
                            unb_direct, det.light_rgb, det.dark_rgb
                        )
                        with self._lock:
                            held_pm = self._tracker.is_queued_premove_grid(
                                cls_pm.grid, premove_sqs, highlights
                            )
                        if held_pm:
                            # Keep watch thumb quiet on the queued premove, but pair _comp_full_ref
                            # with B0 (exp_c0_full) so differential unblending NEVER cancels the premove
                            # when it executes!
                            with self._lock:
                                if self._mode == "WATCHING_LOCKED" and not self._paused and self._locked_det == det:
                                    self._comp_full_ref = exp_c0_full
                        elif validate_raw_grid(cls_pm.grid)[0]:
                            touched_changed = [
                                (r, c)
                                for r in range(8)
                                for c in range(8)
                                if touch_mask[r, c] and cls_pm.grid[r][c] != cur_state.grid[r][c]
                            ]
                            min_conf = min((cls_pm.confidences[r][c] for r, c in touched_changed), default=1.0)
                            if (is_exp or len(premove_sqs) >= 2) and min_conf >= 0.52:
                                state_pm = None
                                with self._lock:
                                    if self._mode == "WATCHING_LOCKED" and not self._paused and self._locked_det == det:
                                        state_pm = self._tracker.update(
                                            cls_pm, highlights, force_commit=False, premove_squares=premove_sqs
                                        )
                                        if state_pm is not None and state_pm.fen == cur_state.fen:
                                            held_pm = True
                                            self._comp_full_ref = exp_c0_full
                                        elif state_pm is not None and state_pm.fen != cur_state.fen:
                                            cls_store = cls_pm
                                            pm_set_s = set(premove_sqs) if state_pm.grid != cls_pm.grid else set()
                                            if state_pm.grid != cls_pm.grid:
                                                cls_store = PieceClassification(
                                                    grid=state_pm.grid,
                                                    confidences=state_pm.confidences,
                                                    mean_confidence=state_pm.mean_confidence,
                                                    min_confidence=state_pm.min_confidence,
                                                    inference_ms=cls_pm.inference_ms,
                                                    class_probs=cls_pm.class_probs,
                                                )
                                            if pm_set_s and prev_clean_bgr.shape == unb_direct.shape:
                                                upd_b_s = unb_direct.copy()
                                                bh_s, bw_s = unb_direct.shape[:2]
                                                sw_s, sh_s = bw_s / 8.0, bh_s / 8.0
                                                for pr, pc in pm_set_s:
                                                    if 0 <= pr < 8 and 0 <= pc < 8:
                                                        ry0 = int(round(pr * sh_s))
                                                        ry1 = min(bh_s, int(round((pr + 1) * sh_s)))
                                                        rx0 = int(round(pc * sw_s))
                                                        rx1 = min(bw_s, int(round((pc + 1) * sw_s)))
                                                        upd_b_s[ry0:ry1, rx0:rx1] = prev_clean_bgr[ry0:ry1, rx0:rx1]
                                                self._last_clean_board_bgr = upd_b_s
                                                self._last_clean_thumb = _to_thumb_128(upd_b_s)
                                                self._comp_full_ref = _composite_expected_board(
                                                    upd_b_s, alpha_u8, ov_bgr_u8
                                                )
                                            else:
                                                self._last_clean_board_bgr = unb_direct
                                                self._last_clean_thumb = _to_thumb_128(unb_direct)
                                                self._comp_full_ref = comp_full
                                            self._last_clean_cls = cls_store
                                            self._composite_ref = comp_thumb
                                            self._pre_swap_thumb = comp_thumb
                                            self._scan_epoch += 1
                                            self._consecutive_same_fen_rescans = 0
                                            self._state_committed_at = time.perf_counter()
                                            self._reset_turn_hl_audit_unlocked(None)
                                            committed_pm = True
                                if state_pm is not None and state_pm.fen != cur_state.fen:
                                    self.state_updated.emit(state_pm, det)
                                    self._trigger_engine_for_state(state_pm, force=False)
                                    self._emit_telemetry(
                                        PipelineTelemetry(
                                            status="Locked • Analyzing",
                                            board_rect=det.rect,
                                            detection_confidence=det.confidence,
                                            recognition_confidence=state_pm.mean_confidence,
                                            fps=fps_smooth,
                                        ),
                                        force=True,
                                    )
                    # Safety net: if a real move, mid-slide, or capture effect occurred during settle
                    # and direct unblend could not commit cleanly (and was NOT a held queued premove!),
                    # NEVER swallow it into _composite_ref = comp_thumb! Pair (B0, exp_c0) cleanly and
                    # hand off to zero-blank _step_live_verify so animation/effect settling finishes!
                    diff_pm = sum(
                        1 for r in range(8) for c in range(8) if cls_pm.grid[r][c] != cur_state.grid[r][c]
                    )
                    untouched_pm_cnt = int((np.where(~touch_mask, pm_frac, 0.0) > 0.22).sum())
                    if (
                        not committed_pm
                        and not held_pm
                        and vacated_pm >= 1
                        and (diff_pm >= 2 or not _has_valid_king_counts(cls_pm.grid))
                        and int((pm_frac > 0.20).sum()) >= 2
                        and (
                            is_exp
                            or align_err_settle < 14.0
                            or untouched_pm_cnt >= 1
                            or int((touched_pm > 0.16).sum()) >= 2
                        )
                    ):
                        with self._lock:
                            if self._mode == "WATCHING_LOCKED" and not self._paused and self._locked_det == det:
                                self._composite_ref = exp_c0_128
                                self._comp_full_ref = exp_c0_full
                                self._pre_swap_thumb = exp_c0_128
                                self._live_verify_active = True
                                self._live_verify_prev_bgr = None
                                self._live_verify_started_at = time.perf_counter()
                                self._live_verify_rejected_streak = 0
                        return
        elif sq_diff_clean is not None and prev_clean_bgr is not None and cur_state is not None:
            # Handle moves that occurred during settle when overlay is OFF (`not expect_overlay`)
            # OR when Qt snapshot `ov_bgr_u8` had not yet arrived: never silently swallow the move!
            if not expect_overlay or not bool(touch_mask.any()):
                if int((sq_diff_clean > 0.12).sum()) >= 2 or float(sq_diff_clean.max()) > 0.22:
                    with self._lock:
                        self._composite_ref = _to_thumb_128(prev_clean_bgr)
                        self._live_verify_active = True
                        self._live_verify_prev_bgr = None
                        self._live_verify_started_at = time.perf_counter()
                    return
            else:
                untouched_diff = np.where(~touch_mask, sq_diff_clean, 0.0)
                if int((untouched_diff > 0.14).sum()) >= 1:
                    with self._lock:
                        self._live_verify_active = True
                        self._live_verify_prev_bgr = None
                        self._live_verify_started_at = time.perf_counter()
                    return

        # Self-heal unconfirmed turn if clean last-move highlights appeared during the settle window!
        if not committed_pm and prev_clean_cls is not None and cur_state is not None:
            with self._lock:
                need_settle_heal = not self._tracker.is_turn_confirmed
            if need_settle_heal:
                heal_img = (
                    unb_for_heal
                    if unb_for_heal is not None
                    else (
                        _direct_unblend_board(comp_full, alpha_u8, ov_bgr_u8)
                        if (expect_overlay and ov_bgr_u8 is not None and alpha_u8 is not None)
                        else comp_full
                    )
                )
                hl_s, pm_s = detect_highlight_layers(heal_img, det.light_rgb, det.dark_rgb)
                if hl_s and not pm_s:
                    healed_s: RecognizedState | None = None
                    with self._lock:
                        if self._mode == "WATCHING_LOCKED" and not self._scan_cancelled_unlocked() and self._locked_det == det:
                            cand_s = self._tracker.update(
                                prev_clean_cls, hl_s, force_commit=False, premove_squares=pm_s
                            )
                            healed_s = self._record_turn_heal_unlocked(cur_state, cand_s, time.perf_counter())
                    if healed_s is not None:
                        self.state_updated.emit(healed_s, det)
                        if healed_s.fen == cur_state.fen:
                            return
                        self._trigger_engine_for_state(healed_s, force=False)
                        self._emit_telemetry(
                            PipelineTelemetry(
                                status="Locked • Analyzing",
                                board_rect=det.rect,
                                detection_confidence=det.confidence,
                                recognition_confidence=healed_s.mean_confidence,
                                fps=fps_smooth,
                            ),
                            force=True,
                        )

    def _probe_capture_exclusion(self, det: BoardDetection, now: float, painted_at: float) -> bool:
        """One-time runtime verification of WDA_EXCLUDEFROMCAPTURE after the first overlay paint.

        Compares captured overlay-area pixels against both clean baseline B0 and expected composited
        overlay C0_pred, and checks for black-box driver anomalies. Returns True if probe resolved
        and locked composite_ref (verified clean), False to fall back / continue normal settle.
        """
        if hasattr(self._capturer, "invalidate_cache"):
            self._capturer.invalidate_cache()
        x0, y0, w, h = det.rect.int_bounds()
        try:
            probe_full = self._capturer.capture_region(x0, y0, w, h)
        except ValueError:
            self._drop_board_lock()
            return True
        if float(probe_full.std()) < 6.0:
            return False

        with self._lock:
            if self._mode != "WATCHING_LOCKED" or self._paused or self._locked_det != det:
                return True
            prev_clean_bgr = self._last_clean_board_bgr
            alpha_u8 = self._overlay_alpha_u8
            ov_bgr_u8 = self._overlay_bgr_u8
            touch_mask = self._overlay_touch_mask.copy()

        if (
            prev_clean_bgr is None
            or alpha_u8 is None
            or ov_bgr_u8 is None
            or prev_clean_bgr.shape != probe_full.shape
            or not bool(touch_mask.any())
        ):
            return False

        probe_thumb = _to_thumb_128(probe_full)
        sq_diff = compute_square_change_fractions(probe_thumb, _to_thumb_128(prev_clean_bgr), pixel_thr=14)
        untouched_diff = np.where(~touch_mask, sq_diff, 0.0)
        if int((untouched_diff > 0.14).sum()) >= 2:
            # A real board move happened right during the 55ms probe; retry on next quiet paint!
            return False

        a_full, ov_full = _resize_overlay_layers(alpha_u8, ov_bgr_u8, h, w)
        ov_px = a_full > 64
        if int(ov_px.sum()) < 64:
            return False

        b0_px = prev_clean_bgr[ov_px].astype(np.float32)
        live_px = probe_full[ov_px].astype(np.float32)
        a_f = a_full[ov_px].astype(np.float32)[:, None] / 255.0
        exp_c0_px = ov_full[ov_px].astype(np.float32) * a_f + b0_px * (1.0 - a_f)
        err_clean = float(np.abs(live_px - b0_px).mean())
        err_comp = float(np.abs(live_px - exp_c0_px).mean())

        if float(live_px.mean()) < 8.0 and float(b0_px.mean()) > 25.0:
            logger.warning("WDA_EXCLUDEFROMCAPTURE rendered a black box on this display driver; reverting to DWM unblend.")
            with self._lock:
                self._capture_exclusion_verified = False
                self._capture_exclusion_requested = False
            self.capture_exclusion_failed.emit()
            return False

        if err_clean < 14.0 and err_clean < err_comp * 0.60:
            logger.info("Overlay capture exclusion verified (zero-blank direct capture active; err_clean=%.1f vs err_comp=%.1f)", err_clean, err_comp)
            with self._lock:
                if self._mode == "WATCHING_LOCKED" and not self._paused and self._locked_det == det:
                    self._capture_exclusion_verified = True
                    self._composite_ref = probe_thumb
                    self._comp_full_ref = probe_full
                    self._pre_swap_thumb = probe_thumb
                    self._last_clean_board_bgr = probe_full
                    self._last_clean_thumb = probe_thumb
                    self._overlay_touch_mask = np.zeros((8, 8), dtype=bool)
                    self._prev_overlay_touch_mask = np.zeros((8, 8), dtype=bool)
                    self._overlay_alpha_u8 = None
                    self._overlay_bgr_u8 = None
                    self._overlay_layers_aligned = False
                    self._settle_thumb_prev = None
                    self._watch_change_streak = 0
                    self._watch_change_thumb = None
                    self._single_sq_change_streak = 0
                    self._consecutive_same_fen_rescans = 0
            return True

        if err_comp < err_clean * 0.75 or now >= (painted_at + 0.18):
            logger.info("Overlay pixels visible in capture (err_clean=%.1f vs err_comp=%.1f); using DWM unblend mode.", err_clean, err_comp)
            with self._lock:
                self._capture_exclusion_verified = False
            return False

        return False

    def _skip_uniform_capture(self, image: np.ndarray) -> bool:
        """Ignore black capture dropouts, but release a board obscured by a solid window."""
        uniform = cv2.meanStdDev(image.reshape(-1))[1][0, 0] < 6.0
        if uniform and image.max() <= 4:
            return True
        with self._lock:
            self._uniform_nonblack_streak = self._uniform_nonblack_streak + 1 if uniform else 0
            drop = self._uniform_nonblack_streak >= 18
        if drop:
            self._drop_board_lock()
        return bool(uniform)

    def _step_live_verify(self, fps_smooth: float, pre_settled: bool = False) -> None:
        """Zero-blank live verification of visual board changes without ever hiding the overlay first.

        1. Settles slide animations (~16-32ms) while the overlay remains rock-steady on screen.
        2. Recovers unobstructed board pixels via differential alpha inversion on overlay-touched
           squares (keeping untouched ~93% pixels raw exact) and classifies dirty squares in ~5ms.
        3. Hover / piece selection / legal-move dots / cursor crossings / theme flashes resolve to
           the SAME position -> re-anchors composite_ref with ZERO overlay blanking!
        4. Valid legal moves commit & start Stockfish directly -> overlay atomically swaps arrows!
        5. Only falls back to a bounded single clean scan if an ambiguous low-confidence change
           occurs directly underneath an opaque overlay pixel.
        """
        with self._lock:
            epoch = self._scan_epoch
            det = self._locked_det
            comp_ref = self._composite_ref
            comp_full_ref = self._comp_full_ref
            prev_clean_bgr = self._last_clean_board_bgr
            prev_clean_thumb = self._last_clean_thumb
            prev_clean_cls = self._last_clean_cls
            settle_prev = self._live_verify_prev_bgr
            settle_prev_seq = self._live_verify_prev_seq
            settle_last_motion = self._live_verify_last_motion_at
            verify_started = self._live_verify_started_at
            stab_frames = self._config.vision.stability_frames
            touch_mask = self._overlay_touch_mask.copy()
            prev_touch_mask = self._prev_overlay_touch_mask.copy()
            alpha_u8 = self._overlay_alpha_u8
            ov_bgr_u8 = self._overlay_bgr_u8
            layers_aligned = self._overlay_layers_aligned
            shift_hint = self._overlay_shift_xy
            align_err_cur = self._overlay_align_err
            saw_overlay_cur = self._saw_overlay_pixels
            ov_seq_start = self._overlay_state_seq
            ov_enabled = self._config.overlay.enabled
            cap_excl_ok = self._autoplay is not None or (self._capture_exclusion_requested and self._capture_exclusion_verified is True)
            auto_turn = self._config.vision.turn_mode == "auto"
            use_clear_ack = self._use_clear_ack
            cur_state = self._tracker.current_state
            rejected_since = self._rejected_since
            clean_tried = self._clean_tried_thumb

        if det is None or cur_state is None or prev_clean_cls is None:
            with self._lock:
                self._live_verify_active = False
            if det is None:
                with self._lock:
                    self._mode = "SEARCHING"
            return

        t0 = time.perf_counter()
        try:
            padded_bgr, pad_x, pad_y = self._capture_locked_padded(det, pad=12)
        except ValueError:
            self._drop_board_lock()
            return
        t1 = time.perf_counter()
        is_dxgi_cap, cap_seq = self._capturer_frame_meta()

        live_bgr = extract_board_crop_from_padded(padded_bgr, pad_x, pad_y, det.rect)
        if self._skip_uniform_capture(live_bgr):
            return
        now = time.perf_counter()

        # 1. Pixel-level animation settling while overlay stays visible (rejects mid-slide phantoms,
        #    and guards against DXGI WAIT_TIMEOUT returning cached duplicate frames!).
        #    Skipped when WATCHING_LOCKED already motion-settled the change (`pre_settled=True`).
        if not pre_settled and (stab_frames == 1 or is_dxgi_cap) and prev_clean_bgr is not None:
            if settle_prev is None:
                # Preserve _watch_last_motion_at when cap_seq did not advance so already-settled
                # moves on DXGI don't pay a redundant extra 16-30ms dwell!
                carry_motion = (
                    settle_last_motion
                    if (settle_last_motion > 0.0 and cap_seq == settle_prev_seq)
                    else now
                )
                with self._lock:
                    self._live_verify_prev_bgr = live_bgr
                    self._live_verify_prev_seq = cap_seq
                    self._live_verify_last_motion_at = carry_motion
                    self._live_verify_started_at = now
                return
            if (now - verify_started) < 0.85:
                anim_frac = compute_square_change_fractions(live_bgr, settle_prev, pixel_thr=16)
                if float(anim_frac.max()) > 0.06:
                    with self._lock:
                        self._live_verify_prev_bgr = live_bgr
                        self._live_verify_prev_seq = cap_seq
                        self._live_verify_last_motion_at = now
                        self._live_verify_rejected_streak = 0
                    return
                if is_dxgi_cap and cap_seq == settle_prev_seq and (now - settle_last_motion) < 0.050:
                    # Instant-landed fast path: if live_bgr already displays a brand-new exact 2-square
                    # last-move highlight matching ALL dirty squares (no extra mid-slide or capture-effect
                    # squares!), skip the remaining DXGI quiet dwell and register the move immediately!
                    fast_landed = False
                    if comp_ref is not None and comp_ref.shape == (128, 128, 3):
                        fast_ov = (not cap_excl_ok) and ov_enabled and bool(touch_mask.any()) and use_clear_ack
                        fast_img = (
                            _unblend_live_board(live_bgr, prev_clean_bgr, comp_full_ref, alpha_u8)
                            if (
                                fast_ov
                                and comp_full_ref is not None
                                and prev_clean_bgr is not None
                                and prev_clean_bgr.shape == live_bgr.shape
                            )
                            else live_bgr
                        )
                        hl_f, pm_f = detect_highlight_layers(fast_img, det.light_rgb, det.dark_rgb)
                        if not pm_f and len(hl_f) == 2:
                            prev_hl_f = (
                                frozenset(cur_state.highlighted_squares[:2])
                                if len(cur_state.highlighted_squares) == 2
                                else frozenset()
                            )
                            hl_f_set = frozenset(hl_f)
                            if hl_f_set != prev_hl_f:
                                lt_f = _to_thumb_128(live_bgr)
                                df_f = compute_square_change_fractions(lt_f, comp_ref, pixel_thr=14)
                                if fast_ov:
                                    df_ft = compute_square_change_fractions(lt_f, comp_ref, pixel_thr=10)
                                    df_f = np.where(touch_mask, df_ft, df_f)
                                if (
                                    float(df_f[hl_f[0][0], hl_f[0][1]]) > 0.08
                                    and float(df_f[hl_f[1][0], hl_f[1][1]]) > 0.08
                                ):
                                    extra_dirty = [
                                        (r, c)
                                        for r in range(8)
                                        for c in range(8)
                                        if float(df_f[r, c]) > 0.08 and (r, c) not in hl_f_set
                                    ]
                                    if not extra_dirty:
                                        fast_landed = True
                    if not fast_landed:
                        return

        live_thumb = _to_thumb_128(live_bgr)

        # If a transient blip already vanished back to comp_ref, exit immediately with zero CNN work!
        if comp_ref is not None and comp_ref.shape == live_thumb.shape:
            back_thr = 0.10 if cap_excl_ok else 0.12
            back_frac = compute_square_change_fractions(live_thumb, comp_ref, pixel_thr=14)
            back_t = (
                compute_square_change_fractions(live_thumb, comp_ref, pixel_thr=10)
                if (not cap_excl_ok and bool(touch_mask.any()))
                else back_frac
            )
            if (
                int((back_frac > back_thr).sum()) < 2
                and (cap_excl_ok or int((np.where(touch_mask, back_t, 0.0) > 0.08).sum()) < 2)
                and float(back_frac.max()) <= 0.14
                and (cap_excl_ok or float(np.where(touch_mask, back_t, 0.0).max()) <= 0.12)
            ):
                with self._lock:
                    self._live_verify_active = False
                    self._live_verify_prev_bgr = None
                    self._live_verify_rejected_streak = 0
                    self._watch_change_streak = 0
                    self._single_sq_change_streak = 0
                    self._last_rejected_thumb = None
                    self._rejected_since = 0.0
                    self._rejected_vacated_touched = False
                return

        settle_mode = comp_ref is None
        settle_mask = touch_mask | prev_touch_mask
        ov_active = (not cap_excl_ok) and ov_enabled and bool(touch_mask.any()) and use_clear_ack

        # 2. Construct clean board estimate WITHOUT blanking the overlay
        dirty_indices: list[int] | None = None
        df_live: np.ndarray | None = None
        if settle_mode:
            # During overlay paint settle, only classify untouched squares (~settle_mask), which are 100% clean
            eval_bgr = live_bgr
            if prev_clean_thumb is not None and prev_clean_thumb.shape == live_thumb.shape:
                df_live = compute_square_change_fractions(live_thumb, prev_clean_thumb, pixel_thr=12)
                dirty_indices = [
                    r * 8 + c for r in range(8) for c in range(8) if (not settle_mask[r, c]) and df_live[r, c] > 0.025
                ]
                dirty_indices = _expand_king_dirty_indices(dirty_indices, cur_state.grid, exclude_mask=settle_mask)
            else:
                dirty_indices = [r * 8 + c for r in range(8) for c in range(8) if not settle_mask[r, c]]
        elif ov_active and comp_full_ref is not None and prev_clean_bgr is not None and prev_clean_bgr.shape == live_bgr.shape:
            # If global brightness shifted simultaneously with a move, affine-match B0 & C0 on ~touch_mask first
            b0_use = prev_clean_bgr
            c0_use = comp_full_ref
            if comp_ref is not None:
                df_raw = compute_square_change_fractions(live_thumb, comp_ref, pixel_thr=12)
                if int((df_raw > 0.12).sum()) >= 16:
                    aff = _fit_brightness_affine(live_thumb, comp_ref, exclude_mask=touch_mask)
                    if aff is not None:
                        rm, cm, sc = aff
                        if float(np.abs(cm - rm).max()) > 8.0 or float(np.abs(sc - 1.0).max()) > 0.08:
                            b0_use = _apply_brightness_affine(prev_clean_bgr, rm, cm, sc)
                            c0_use = _apply_brightness_affine(comp_full_ref, rm, cm, sc)
            eval_bgr = _unblend_live_board(live_bgr, b0_use, c0_use, alpha_u8)
            df_live = compute_square_change_fractions(live_thumb, comp_ref, pixel_thr=12)
            df_touched = compute_square_change_fractions(live_thumb, comp_ref, pixel_thr=10)
            dirty_set = {
                r * 8 + c
                for r in range(8)
                for c in range(8)
                if df_live[r, c] > 0.025 or (bool(touch_mask[r, c]) and df_touched[r, c] > 0.020)
            }
            # Also include squares differing on eval_bgr vs b0_use so low-contrast moves under arrows are never skipped
            if b0_use.shape == eval_bgr.shape:
                df_unb = compute_square_change_fractions(eval_bgr, b0_use, pixel_thr=12)
                for r in range(8):
                    for c in range(8):
                        if df_unb[r, c] > 0.04:
                            dirty_set.add(r * 8 + c)
            dirty_indices = _expand_king_dirty_indices(sorted(dirty_set), cur_state.grid)
        else:
            eval_bgr = live_bgr
            if prev_clean_bgr is not None and prev_clean_bgr.shape == live_bgr.shape:
                df_live = compute_square_change_fractions(live_bgr, prev_clean_bgr, pixel_thr=12)
                dirty_indices = [r * 8 + c for r in range(8) for c in range(8) if df_live[r, c] > 0.025]
                dirty_indices = _expand_king_dirty_indices(dirty_indices, cur_state.grid)

        # 3. Verify board geometry hasn't disappeared/shifted when many squares changed or periodically
        self._live_verify_count += 1
        need_verify = (
            det.source != "manual"
            and (dirty_indices is None or len(dirty_indices) > 8 or self._live_verify_count % 10 == 0)
        )
        if need_verify:
            padded_for_verify = padded_bgr
            if eval_bgr is not live_bgr:
                padded_for_verify = padded_bgr.copy()
                bh, bw = eval_bgr.shape[:2]
                px0 = max(0, int(round(pad_x)))
                py0 = max(0, int(round(pad_y)))
                if py0 + bh <= padded_for_verify.shape[0] and px0 + bw <= padded_for_verify.shape[1]:
                    padded_for_verify[py0 : py0 + bh, px0 : px0 + bw] = eval_bgr
            verified = self._detector.verify_locked_board(
                padded_for_verify, det.rect, pad_x=pad_x, pad_y=pad_y, source="locked"
            )
            if verified is None:
                with self._lock:
                    self._live_verify_fail_streak += 1
                    drop_now = (
                        not self._config.vision.focus_detected_board
                        or self._live_verify_fail_streak >= 3
                    )
                if drop_now:
                    self._drop_board_lock()
                return
            with self._lock:
                self._live_verify_fail_streak = 0
            if not verified.rect.is_close_to(det.rect, pos_tol=1.5, size_tol=1.5):
                with self._lock:
                    if self._scan_cancelled_unlocked(epoch):
                        return
                    self._locked_det = verified
                    self._last_clean_board_bgr = None
                    self._last_clean_thumb = None
                    self._last_clean_cls = None
                    self._comp_full_ref = None
                self.board_detected.emit(verified)
                self._begin_clean_scan(dwm_flush_ms=40.0, force_commit=False, reason="board_shifted")
                return
        t2 = time.perf_counter()

        # 4. Run incremental dirty-square CNN (~5ms) on eval_bgr without blanking overlay
        if dirty_indices is not None and len(dirty_indices) == 0:
            with self._lock:
                if not settle_mode and self._overlay_state_seq == ov_seq_start:
                    self._composite_ref = live_thumb
                self._live_verify_active = False
                self._live_verify_prev_bgr = None
                self._live_verify_rejected_streak = 0
                self._watch_change_streak = 0
                self._single_sq_change_streak = 0
            return

        if dirty_indices is not None and len(dirty_indices) <= 14:
            raw_inc = self._classifier.classify_dirty_squares(eval_bgr, prev_clean_cls, dirty_indices)
            if not settle_mode and not _has_valid_king_counts(raw_inc.grid):
                # Never let incremental partial reads collapse 0 or 2 Kings before verifying full board!
                classification = self._classifier.classify_board(eval_bgr)
                with self._lock:
                    classification = self._tracker.repair_classification(classification)
            else:
                with self._lock:
                    classification = self._tracker.repair_classification(raw_inc)
                if classification.grid != cur_state.grid and not settle_mode:
                    with self._lock:
                        is_exp_inc = self._tracker.is_expected_incremental_grid(classification.grid)
                    if not is_exp_inc:
                        classification = self._classifier.classify_board(eval_bgr)
                        with self._lock:
                            classification = self._tracker.repair_classification(classification)
        elif settle_mode:
            untouched_all = [r * 8 + c for r in range(8) for c in range(8) if not settle_mask[r, c]]
            classification = self._classifier.classify_dirty_squares(eval_bgr, prev_clean_cls, untouched_all)
            with self._lock:
                classification = self._tracker.repair_classification(classification)
        else:
            classification = self._classifier.classify_board(eval_bgr)
            with self._lock:
                classification = self._tracker.repair_classification(classification)

        t3 = time.perf_counter()
        cap_ms = (t1 - t0) * 1000.0
        det_ms = (t2 - t1) * 1000.0
        cls_ms = (t3 - t2) * 1000.0

        already_clean_tried = (
            clean_tried is not None
            and clean_tried.shape == live_thumb.shape
            and float(compute_square_change_fractions(live_thumb, clean_tried, pixel_thr=14).max()) < 0.10
        )

        # 5A. IDENTICAL CHESS POSITION -> Hover / piece click / legal-move dots / cursor / tint flash!
        #     Re-anchor watch ref cleanly with ZERO overlay blanking!
        #     Guard: only do ONE bounded clean scan if AT LEAST TWO touched squares strongly changed
        #     AND suffered degraded confidence (<0.58) with an occupied square <0.48 — selecting a
        #     single piece under an arrow (yellow square + confident empty dots) NEVER flickers!
        if classification.grid == cur_state.grid:
            suspicious_touched_same = False
            if ov_active and not settle_mode and not already_clean_tried and df_live is not None and dirty_indices:
                lowconf_touched_cnt = 0
                has_very_low_occ = False
                for idx in dirty_indices:
                    rr_i, cc_i = divmod(idx, 8)
                    if bool(touch_mask[rr_i, cc_i]) and float(df_live[rr_i, cc_i]) > 0.25:
                        c_i = classification.confidences[rr_i][cc_i]
                        if c_i < 0.58:
                            lowconf_touched_cnt += 1
                            if cur_state.grid[rr_i][cc_i] != "." and c_i < 0.48:
                                has_very_low_occ = True
                if lowconf_touched_cnt >= 2 and has_very_low_occ:
                    suspicious_touched_same = True
            if suspicious_touched_same:
                with self._lock:
                    self._clean_tried_thumb = live_thumb
                    self._live_verify_active = False
                    self._live_verify_prev_bgr = None
                self._begin_clean_scan(
                    dwm_flush_ms=40.0,
                    force_commit=False,
                    reason="touched_lowconf_same_fallback",
                )
                return

            with self._lock:
                is_turn_confirmed = self._tracker.is_turn_confirmed
            changed_hl_squares = int((df_live > 0.10).sum()) if df_live is not None else 0
            check_confirmed_heal = (
                is_turn_confirmed
                and auto_turn
                and not settle_mode
                and changed_hl_squares >= 2
            )
            healed_state: RecognizedState | None = None
            if (not is_turn_confirmed and auto_turn) or check_confirmed_heal:
                hl_ignore = (
                    settle_mask
                    if settle_mode
                    else (touch_mask if (ov_active and align_err_cur >= 6.0) else None)
                )
                hl_heal, pm_heal = detect_highlight_layers(
                    eval_bgr, det.light_rgb, det.dark_rgb, ignore_mask=hl_ignore
                )
                if hl_heal and not pm_heal:
                    allow_override = False
                    # Never override a confirmed turn when squares were masked out (`hl_ignore is not None`),
                    # because hiding 1 square of a 3-square highlight can form a fake 2-square pair!
                    if check_confirmed_heal and len(hl_heal) == 2 and hl_ignore is None:
                        prev_hl = (
                            frozenset(cur_state.highlighted_squares[:2])
                            if len(cur_state.highlighted_squares) == 2
                            else frozenset()
                        )
                        hl_touches_ov = ov_active and any(bool(touch_mask[r, c]) for r, c in hl_heal)
                        if frozenset(hl_heal) != prev_hl and not hl_touches_ov:
                            allow_override = True
                    if (not is_turn_confirmed) or allow_override:
                        with self._lock:
                            if self._mode == "WATCHING_LOCKED" and not self._scan_cancelled_unlocked(epoch) and self._locked_det == det:
                                cand_heal = self._tracker.heal_turn_from_highlight(
                                    classification.grid,
                                    hl_heal,
                                    premove_squares=pm_heal,
                                    allow_override_confirmed=allow_override,
                                    classification=classification,
                                )
                                healed_state = self._record_turn_heal_unlocked(cur_state, cand_heal, now)
            with self._lock:
                if settle_mode:
                    # Absorb non-move visual changes (e.g. dots/highlights) on ~settle_mask so settle completes cleanly
                    if self._last_clean_thumb is not None and self._last_clean_thumb.shape == live_thumb.shape:
                        upd_t = self._last_clean_thumb.copy()
                        keep_px = np.repeat(np.repeat(~settle_mask, 16, axis=0), 16, axis=1)
                        upd_t[keep_px] = live_thumb[keep_px]
                        self._last_clean_thumb = upd_t
                    if self._last_clean_board_bgr is not None and self._last_clean_board_bgr.shape == live_bgr.shape:
                        upd_b = self._last_clean_board_bgr.copy()
                        bh, bw = live_bgr.shape[:2]
                        sw_f, sh_f = bw / 8.0, bh / 8.0
                        for r in range(8):
                            for c in range(8):
                                if not settle_mask[r, c]:
                                    ry0, ry1 = int(round(r * sh_f)), min(bh, int(round((r + 1) * sh_f)))
                                    rx0, rx1 = int(round(c * sw_f)), min(bw, int(round((c + 1) * sw_f)))
                                    upd_b[ry0:ry1, rx0:rx1] = live_bgr[ry0:ry1, rx0:rx1]
                        self._last_clean_board_bgr = upd_b
                elif self._overlay_state_seq == ov_seq_start:
                    # Keep original (B0, C0) intact on touch_mask for exact future differential unblending!
                    self._composite_ref = live_thumb
                self._live_verify_active = False
                self._live_verify_prev_bgr = None
                self._live_verify_rejected_streak = 0
                self._watch_change_streak = 0
                self._single_sq_change_streak = 0
                self._consecutive_same_fen_rescans = 0
                self._last_rejected_thumb = None
                self._rejected_since = 0.0
                self._rejected_vacated_touched = False
                self._clean_tried_thumb = None
            if healed_state is not None:
                self.state_updated.emit(healed_state, det)
                if healed_state.fen == cur_state.fen:
                    return
                self._trigger_engine_for_state(healed_state, force=False)
                self._emit_telemetry(
                    PipelineTelemetry(
                        status="Locked • Analyzing",
                        board_rect=det.rect,
                        detection_confidence=det.confidence,
                        recognition_confidence=healed_state.mean_confidence,
                        capture_ms=cap_ms,
                        detect_ms=det_ms,
                        classify_ms=cls_ms,
                        fps=fps_smooth,
                    ),
                    force=True,
                )
            return

        # 5B. Grid differs from cur_state.grid -> check validity, legality, and confidence!
        valid_grid, _ = validate_raw_grid(classification.grid)
        diff_sq = sum(
            1 for r in range(8) for c in range(8) if classification.grid[r][c] != cur_state.grid[r][c]
        )
        vacated_sq = sum(
            1
            for r in range(8)
            for c in range(8)
            if cur_state.grid[r][c] != "." and classification.grid[r][c] == "."
        )
        departed_sq = sum(
            1
            for r in range(8)
            for c in range(8)
            if cur_state.grid[r][c] != "." and classification.grid[r][c] != cur_state.grid[r][c]
        )
        touched_dirty = [idx for idx in (dirty_indices or ()) if touch_mask[idx // 8, idx % 8]]
        touched_changed = [
            (r, c)
            for r in range(8)
            for c in range(8)
            if touch_mask[r, c] and classification.grid[r][c] != cur_state.grid[r][c]
        ]
        min_touched_conf = min((classification.confidences[r][c] for r, c in touched_changed), default=1.0)
        with self._lock:
            is_expected = self._tracker.is_expected_incremental_grid(classification.grid)
            is_expected_1ply = (
                self._tracker.is_expected_1ply_grid(classification.grid) if settle_mode else is_expected
            )

        # In settle_mode (overlay-touched squares are frozen), ONLY commit a strict 1-ply move for the
        # expected side-to-move directly! Any flipped-turn 1-ply or 2-ply change on ~settle_mask could be
        # Ply 2 arriving ahead of a Ply 1 hidden under settle_mask -> route to Branch 5C full-64 unblend
        # so Ply 1 + Ply 2 commit together with the exact right turn!
        can_commit_directly = (
            valid_grid
            and diff_sq >= 2
            and (not settle_mode or is_expected_1ply)
            and (
                (not ov_active)
                or (not touched_changed)
                or (
                    comp_full_ref is not None
                    and ((is_expected and min_touched_conf >= 0.62) or (not is_expected and min_touched_conf >= 0.78))
                )
            )
        )

        if can_commit_directly:
            hl_ignore = settle_mask if settle_mode else None
            highlights, premove_sqs = detect_highlight_layers(
                eval_bgr, det.light_rgb, det.dark_rgb, ignore_mask=hl_ignore
            )
            state = None
            with self._lock:
                if self._mode != "WATCHING_LOCKED" or self._scan_cancelled_unlocked(epoch) or self._locked_det != det:
                    self._live_verify_active = False
                    return
                state = self._tracker.update(
                    classification, highlights, force_commit=False, premove_squares=premove_sqs
                )
                if state is not None:
                    if state.fen == cur_state.fen:
                        if not settle_mode and self._overlay_state_seq == ov_seq_start:
                            self._composite_ref = live_thumb
                        self._live_verify_active = False
                        self._live_verify_prev_bgr = None
                        self._live_verify_rejected_streak = 0
                        self._watch_change_streak = 0
                        self._single_sq_change_streak = 0
                        self._last_rejected_thumb = None
                        self._rejected_since = 0.0
                        self._rejected_vacated_touched = False
                        return
                    # NEW POSITION COMMITTED WITH ZERO OVERLAY BLANKING!
                    pm_set = set(premove_sqs) if state.grid != classification.grid else set()
                    if settle_mode:
                        # During settle_mode, eval_bgr is raw live_bgr with overlay painted on settle_mask:
                        # only update untouched (~settle_mask) squares in _last_clean_board_bgr so overlay
                        # pixels are NEVER baked into our clean baseline!
                        if (
                            self._last_clean_board_bgr is not None
                            and self._last_clean_board_bgr.shape == live_bgr.shape
                        ):
                            upd_b = self._last_clean_board_bgr.copy()
                            bh, bw = live_bgr.shape[:2]
                            sw_f, sh_f = bw / 8.0, bh / 8.0
                            for r in range(8):
                                for c in range(8):
                                    if not settle_mask[r, c] and (r, c) not in pm_set:
                                        ry0 = int(round(r * sh_f))
                                        ry1 = min(bh, int(round((r + 1) * sh_f)))
                                        rx0 = int(round(c * sw_f))
                                        rx1 = min(bw, int(round((c + 1) * sw_f)))
                                        upd_b[ry0:ry1, rx0:rx1] = live_bgr[ry0:ry1, rx0:rx1]
                            self._last_clean_board_bgr = upd_b
                            self._last_clean_thumb = _to_thumb_128(upd_b)
                    else:
                        if pm_set and self._last_clean_board_bgr is not None and self._last_clean_board_bgr.shape == eval_bgr.shape:
                            upd_b = eval_bgr.copy()
                            bh, bw = eval_bgr.shape[:2]
                            sw_f, sh_f = bw / 8.0, bh / 8.0
                            for r, c in pm_set:
                                if 0 <= r < 8 and 0 <= c < 8:
                                    ry0 = int(round(r * sh_f))
                                    ry1 = min(bh, int(round((r + 1) * sh_f)))
                                    rx0 = int(round(c * sw_f))
                                    rx1 = min(bw, int(round((c + 1) * sw_f)))
                                    upd_b[ry0:ry1, rx0:rx1] = self._last_clean_board_bgr[ry0:ry1, rx0:rx1]
                            self._last_clean_board_bgr = upd_b
                            self._last_clean_thumb = _to_thumb_128(upd_b)
                        else:
                            self._last_clean_board_bgr = eval_bgr
                            self._last_clean_thumb = _to_thumb_128(eval_bgr)
                        # Only keep live_bgr/live_thumb as composite ref if no new overlay painted mid-CNN!
                        if self._overlay_state_seq == ov_seq_start:
                            if (
                                pm_set
                                and ov_active
                                and alpha_u8 is not None
                                and ov_bgr_u8 is not None
                                and self._last_clean_board_bgr is not None
                                and self._last_clean_board_bgr.shape == live_bgr.shape
                            ):
                                exp_pm_c = _composite_expected_board(
                                    self._last_clean_board_bgr, alpha_u8, ov_bgr_u8
                                )
                                upd_c = live_bgr.copy()
                                bh_c, bw_c = live_bgr.shape[:2]
                                sw_c, sh_c = bw_c / 8.0, bh_c / 8.0
                                for pr, pc in pm_set:
                                    if 0 <= pr < 8 and 0 <= pc < 8:
                                        ry0 = int(round(pr * sh_c))
                                        ry1 = min(bh_c, int(round((pr + 1) * sh_c)))
                                        rx0 = int(round(pc * sw_c))
                                        rx1 = min(bw_c, int(round((pc + 1) * sw_c)))
                                        upd_c[ry0:ry1, rx0:rx1] = exp_pm_c[ry0:ry1, rx0:rx1]
                                self._comp_full_ref = upd_c
                            else:
                                self._comp_full_ref = live_bgr
                            self._composite_ref = live_thumb
                            self._pre_swap_thumb = live_thumb
                    if state.grid != classification.grid:
                        self._last_clean_cls = PieceClassification(
                            grid=state.grid,
                            confidences=state.confidences,
                            mean_confidence=state.mean_confidence,
                            min_confidence=state.min_confidence,
                            inference_ms=classification.inference_ms,
                            class_probs=classification.class_probs,
                        )
                    else:
                        self._last_clean_cls = classification
                    self._scan_epoch += 1
                    self._state_committed_at = now
                    self._reset_turn_hl_audit_unlocked(None)
                    self._live_verify_active = False
                    self._live_verify_prev_bgr = None
                    self._live_verify_rejected_streak = 0
                    self._watch_change_streak = 0
                    self._single_sq_change_streak = 0
                    self._consecutive_same_fen_rescans = 0
                    self._last_rejected_thumb = None
                    self._rejected_since = 0.0
                    self._rejected_vacated_touched = False
                    self._clean_tried_thumb = None

            if state is not None:
                self.state_updated.emit(state, det)
                self._trigger_engine_for_state(state, force=False)
                self._emit_telemetry(
                    PipelineTelemetry(
                        status="Locked • Analyzing",
                        board_rect=det.rect,
                        detection_confidence=det.confidence,
                        recognition_confidence=state.mean_confidence,
                        capture_ms=cap_ms,
                        detect_ms=det_ms,
                        classify_ms=cls_ms,
                        fps=fps_smooth,
                    ),
                    force=True,
                )
            else:
                # Waiting for multi-frame consensus or capture-effect / occlusion dwell without blanking
                with self._lock:
                    self._live_verify_prev_bgr = live_bgr
                    self._live_verify_rejected_streak += 1
            return

        # 5C. During settle_mode, any move that could not commit safely from untouched squares alone
        #     (e.g. a spanning move touching settle_mask -> invalid partial grid, OR an out-of-order
        #     flipped-turn Ply 2 arriving while Ply 1 is hidden under settle_mask) MUST inspect ALL 64
        #     squares via shift-aligned direct unblend, or fall back to ONE bounded clean scan so it
        #     NEVER commits out-of-order and NEVER livelocks!
        if settle_mode and diff_sq >= 1:
            held_span = False
            if ov_bgr_u8 is not None and alpha_u8 is not None:
                a_span, ov_span = _resize_overlay_layers(
                    alpha_u8, ov_bgr_u8, live_bgr.shape[0], live_bgr.shape[1]
                )
                if not layers_aligned:
                    dx_sp, dy_sp, err_sp = (
                        _estimate_overlay_shift(
                            live_bgr, prev_clean_bgr, a_span, ov_span, max_r=3, hint_xy=shift_hint
                        )
                        if (prev_clean_bgr is not None and prev_clean_bgr.shape == live_bgr.shape)
                        else (shift_hint[0], shift_hint[1], 999.0)
                    )
                    if dx_sp == 0 and dy_sp == 0 and shift_hint != (0, 0) and err_sp >= 18.0:
                        dx_sp, dy_sp = shift_hint
                    if dx_sp != 0 or dy_sp != 0:
                        a_span = _shift_overlay_layer(a_span, dx_sp, dy_sp)
                        ov_span = _shift_overlay_layer(ov_span, dx_sp, dy_sp)
                if not saw_overlay_cur:
                    # DWM hasn't painted the new arrows yet: test raw live_bgr first before subtracting ov_span!
                    cls_raw_sp = self._classifier.classify_board(live_bgr)
                    with self._lock:
                        cls_raw_sp = self._tracker.repair_classification(cls_raw_sp)
                        raw_sp_exp = (
                            validate_raw_grid(cls_raw_sp.grid)[0]
                            and cls_raw_sp.grid != cur_state.grid
                            and self._tracker.is_expected_incremental_grid(cls_raw_sp.grid)
                        )
                    if raw_sp_exp:
                        unb_span = live_bgr
                        cls_span = cls_raw_sp
                        span_exp = True
                    else:
                        unb_span = _direct_unblend_board(live_bgr, a_span, ov_span)
                        cls_span = self._classifier.classify_board(unb_span)
                        with self._lock:
                            cls_span = self._tracker.repair_classification(cls_span)
                            span_exp = (
                                validate_raw_grid(cls_span.grid)[0]
                                and cls_span.grid != cur_state.grid
                                and self._tracker.is_expected_incremental_grid(cls_span.grid)
                            )
                else:
                    unb_span = _direct_unblend_board(live_bgr, a_span, ov_span)
                    cls_span = self._classifier.classify_board(unb_span)
                    with self._lock:
                        cls_span = self._tracker.repair_classification(cls_span)
                        span_exp = (
                            validate_raw_grid(cls_span.grid)[0]
                            and cls_span.grid != cur_state.grid
                            and self._tracker.is_expected_incremental_grid(cls_span.grid)
                        )
                if cls_span.grid == cur_state.grid:
                    # Pure visual tint / piece click / legal-move dots during settle -> ZERO blanking!
                    with self._lock:
                        if self._last_clean_thumb is not None and self._last_clean_thumb.shape == live_thumb.shape:
                            upd_t = self._last_clean_thumb.copy()
                            keep_px = np.repeat(np.repeat(~settle_mask, 16, axis=0), 16, axis=1)
                            upd_t[keep_px] = live_thumb[keep_px]
                            self._last_clean_thumb = upd_t
                        self._live_verify_active = False
                        self._live_verify_prev_bgr = None
                        self._watch_change_streak = 0
                        self._single_sq_change_streak = 0
                    return
                hl_sp, pm_sp = detect_highlight_layers(unb_span, det.light_rgb, det.dark_rgb)
                diff_span = sum(
                    1 for r in range(8) for c in range(8) if cls_span.grid[r][c] != cur_state.grid[r][c]
                )
                vacated_span = sum(
                    1
                    for r in range(8)
                    for c in range(8)
                    if cur_state.grid[r][c] != "." and cls_span.grid[r][c] == "."
                )
                with self._lock:
                    is_pm_span = self._tracker.is_queued_premove_grid(cls_span.grid, pm_sp, hl_sp)
                if is_pm_span or vacated_span == 0 or (diff_span < 2 and _has_valid_king_counts(cls_span.grid)):
                    # Queued premove, legal-move dots, or single lifted piece mid-drag -> NEVER blank!
                    held_span = True
                elif span_exp:
                    span_changed = [
                        (r, c)
                        for r in range(8)
                        for c in range(8)
                        if settle_mask[r, c] and cls_span.grid[r][c] != cur_state.grid[r][c]
                    ]
                    min_span_conf = min((cls_span.confidences[r][c] for r, c in span_changed), default=1.0)
                    if min_span_conf >= 0.65:
                        state_sp = None
                        with self._lock:
                            if self._mode == "WATCHING_LOCKED" and not self._scan_cancelled_unlocked(epoch) and self._locked_det == det:
                                state_sp = self._tracker.update(
                                    cls_span, hl_sp, force_commit=False, premove_squares=pm_sp
                                )
                                if state_sp is not None and state_sp.fen == cur_state.fen:
                                    held_span = True
                                elif state_sp is not None and state_sp.fen != cur_state.fen:
                                    cls_store = cls_span
                                    if state_sp.grid != cls_span.grid:
                                        cls_store = PieceClassification(
                                            grid=state_sp.grid,
                                            confidences=state_sp.confidences,
                                            mean_confidence=state_sp.mean_confidence,
                                            min_confidence=state_sp.min_confidence,
                                            inference_ms=cls_span.inference_ms,
                                            class_probs=cls_span.class_probs,
                                        )
                                    self._last_clean_board_bgr = unb_span
                                    self._last_clean_thumb = _to_thumb_128(unb_span)
                                    self._last_clean_cls = cls_store
                                    self._scan_epoch += 1
                                    self._state_committed_at = now
                                    self._reset_turn_hl_audit_unlocked(None)
                                    self._live_verify_active = False
                                    self._live_verify_prev_bgr = None
                                    self._live_verify_rejected_streak = 0
                                    self._watch_change_streak = 0
                                    self._single_sq_change_streak = 0
                                    self._consecutive_same_fen_rescans = 0
                                    self._last_rejected_thumb = None
                                    self._rejected_since = 0.0
                                    self._rejected_vacated_touched = False
                                    self._clean_tried_thumb = None
                        if state_sp is not None and state_sp.fen != cur_state.fen:
                            self.state_updated.emit(state_sp, det)
                            self._trigger_engine_for_state(state_sp, force=False)
                            self._emit_telemetry(
                                PipelineTelemetry(
                                    status="Locked • Analyzing",
                                    board_rect=det.rect,
                                    detection_confidence=det.confidence,
                                    recognition_confidence=state_sp.mean_confidence,
                                    capture_ms=cap_ms,
                                    detect_ms=det_ms,
                                    classify_ms=cls_ms,
                                    fps=fps_smooth,
                                ),
                                force=True,
                            )
                            return
            else:
                # Qt interior snapshot hasn't arrived yet: don't blank on a 1-square dot/highlight!
                if vacated_sq == 0 and diff_sq < 2 and _has_valid_king_counts(classification.grid):
                    held_span = True
                else:
                    # A delayed paint can mask one end of a queued move. Keep the
                    # current arrows only when the live highlights and grid agree.
                    hl_live, pm_live = detect_highlight_layers(live_bgr, det.light_rgb, det.dark_rgb)
                    if len(pm_live) >= 2:
                        with self._lock:
                            held_span = self._tracker.is_queued_premove_grid(classification.grid, pm_live, hl_live)
            if not held_span and not already_clean_tried:
                # Direct unblend could not resolve this settle-window move (e.g. DWM still compositing
                # old arrows or extreme shift): do ONE bounded clean scan instead of livelocking!
                with self._lock:
                    self._clean_tried_thumb = live_thumb
                    self._live_verify_active = False
                    self._live_verify_prev_bgr = None
                    self._watch_change_streak = 0
                    self._single_sq_change_streak = 0
                self._begin_clean_scan(
                    dwm_flush_ms=40.0,
                    force_commit=False,
                    reason="settle_spanning_fallback",
                )
                return
            with self._lock:
                self._last_rejected_thumb = live_thumb
                if self._rejected_since == 0.0:
                    self._rejected_since = now
                self._live_verify_active = False
                self._live_verify_prev_bgr = None
                self._watch_change_streak = 0
                self._single_sq_change_streak = 0
            return

        # 5D. Bounded safety fallback to a SINGLE clean scan ONLY if an ambiguous/low-confidence
        #     REAL piece move (`departed_sq >= 1` — either vacated to '.' or misclassified under
        #     an opaque arrow/capture, NEVER legal-move dots on empty squares or queued premoves!)
        #     directly involves overlay-touched squares (never loops on static frames!).
        if ov_active and (bool(touched_dirty) or bool(touched_changed)) and not already_clean_tried and departed_sq >= 1:
            hl_5d, pm_5d = detect_highlight_layers(eval_bgr, det.light_rgb, det.dark_rgb)
            with self._lock:
                is_held_premove_5d = self._tracker.is_queued_premove_grid(classification.grid, pm_5d, hl_5d)
            if is_held_premove_5d:
                with self._lock:
                    if not settle_mode and self._overlay_state_seq == ov_seq_start:
                        self._composite_ref = live_thumb
                    self._live_verify_active = False
                    self._live_verify_prev_bgr = None
                    self._live_verify_rejected_streak = 0
                    self._watch_change_streak = 0
                    self._watch_change_thumb = None
                    self._single_sq_change_streak = 0
                    self._last_rejected_thumb = None
                    self._rejected_since = 0.0
                    self._rejected_vacated_touched = False
                return

        other_touched_strong = (
            any(
                bool(touch_mask[r, c])
                and classification.grid[r][c] == cur_state.grid[r][c]
                and float(df_live[r, c]) > 0.22
                for r in range(8)
                for c in range(8)
            )
            if df_live is not None
            else False
        )
        need_clean_fallback = False
        if ov_active and (bool(touched_dirty) or bool(touched_changed)) and not already_clean_tried and departed_sq >= 1:
            if valid_grid and diff_sq >= 2 and is_expected:
                # Genuine legal piece move touching overlay, but confidence was too low to commit blind
                need_clean_fallback = True
            elif (
                rejected_since > 0.0
                and (now - rejected_since) >= 0.25
                and (not valid_grid or other_touched_strong or (valid_grid and diff_sq >= 2))
            ):
                # Sustained (>=250ms) King-missing, arrow-landed, or non-expected touched move
                # (waits out short capture effects without blanking the overlay!).
                need_clean_fallback = True

        if need_clean_fallback:
            with self._lock:
                self._clean_tried_thumb = live_thumb
                self._live_verify_active = False
                self._live_verify_prev_bgr = None
                self._live_verify_rejected_streak = 0
            self._begin_clean_scan(
                dwm_flush_ms=40.0,
                force_commit=False,
                reason=f"touched_fallback(diff={diff_sq},vac={vacated_sq},dep={departed_sq},conf={min_touched_conf:.2f})",
            )
            return

        # 5E. Transient cursor occlusion / piece lifted mid-drag / capture effect -> DO NOT BLANK OVERLAY!
        #     Park in _last_rejected_thumb so steady 60Hz watcher skips redundant CNN until pixels move.
        with self._lock:
            self._last_rejected_thumb = live_thumb
            if self._rejected_since == 0.0:
                self._rejected_since = now
            self._rejected_vacated_touched = bool(
                ov_active
                and departed_sq >= 1
                and (not valid_grid or other_touched_strong or (valid_grid and diff_sq >= 2))
                and (bool(touched_dirty) or bool(touched_changed))
                and not already_clean_tried
            )
            self._live_verify_active = False
            self._live_verify_prev_bgr = None
            self._live_verify_rejected_streak = 0
            self._watch_change_streak = 0
            self._watch_change_thumb = None
            self._single_sq_change_streak = 0

    def _step_watching_locked(self, fps_smooth: float) -> None:
        with self._lock:
            det = self._locked_det
            live_verify_active = self._live_verify_active
            comp_ref = self._composite_ref
            pre_swap_thumb = self._pre_swap_thumb
            ready_at = self._composite_ready_at
            painted_at = self._overlay_painted_at
            paint_deadline = self._overlay_paint_deadline
            pending_gen = self._overlay_pending_gen
            acked_gen = self._overlay_acked_gen
            saw_overlay = self._saw_overlay_pixels
            settle_prev = self._settle_thumb_prev
            suppress_until = self._suppress_settings_until
            clean_thumb = self._last_clean_thumb
            touch_mask = self._overlay_touch_mask.copy()
            prev_touch_mask = self._prev_overlay_touch_mask.copy()
            ov_enabled = self._config.overlay.enabled
            cap_excl_req = self._capture_exclusion_requested
            cap_excl_ver = self._capture_exclusion_verified
            same_fen_rescans = self._consecutive_same_fen_rescans
            cur_state = self._tracker.current_state
            last_rejected = self._last_rejected_thumb
            rejected_since = self._rejected_since
            rejected_vacated_touched = self._rejected_vacated_touched
            continuous_scanning = self._config.vision.continuous_scanning

        if det is None:
            with self._lock:
                self._mode = "SEARCHING"
            return

        if not continuous_scanning and comp_ref is not None and not live_verify_active:
            self._emit_telemetry(
                PipelineTelemetry(
                    status="Locked • Single Scan",
                    board_rect=det.rect,
                    detection_confidence=det.confidence,
                    recognition_confidence=cur_state.mean_confidence if cur_state else 0.0,
                    fps=0.0,
                )
            )
            return

        if live_verify_active:
            self._step_live_verify(fps_smooth)
            return

        t0 = time.perf_counter()
        try:
            x0, y0, w, h = det.rect.int_bounds()
            if hasattr(self._capturer, "capture_region_thumb"):
                board_thumb = self._capturer.capture_region_thumb(x0, y0, w, h, 128)
            else:
                board_thumb = _to_thumb_128(self._capturer.capture_region(x0, y0, w, h))
        except ValueError:
            self._drop_board_lock()
            return
        cap_ms = (time.perf_counter() - t0) * 1000.0
        is_dxgi_cap, cap_seq = self._capturer_frame_meta()

        if self._skip_uniform_capture(board_thumb):
            return

        now = time.perf_counter()
        cap_excl_ok = self._autoplay is not None or (cap_excl_req and cap_excl_ver is True)
        if comp_ref is None:
            # One-time runtime verification probe for WDA_EXCLUDEFROMCAPTURE after first overlay paint
            ack_ready = (acked_gen >= pending_gen) or (now >= (painted_at + 0.060))
            probe_pending = cap_excl_req and cap_excl_ver is None and ov_enabled and bool(touch_mask.any())
            if probe_pending and ack_ready and now >= (painted_at + 0.040):
                if self._probe_capture_exclusion(det, now, painted_at):
                    return
                with self._lock:
                    cap_excl_req = self._capture_exclusion_requested
                    cap_excl_ver = self._capture_exclusion_verified
                    cap_excl_ok = self._autoplay is not None or (cap_excl_req and cap_excl_ver is True)
                    probe_pending = cap_excl_req and cap_excl_ver is None and ov_enabled and bool(touch_mask.any())

            settle_mask = touch_mask | prev_touch_mask
            frac_clean = (
                compute_square_change_fractions(board_thumb, clean_thumb, pixel_thr=14)
                if (clean_thumb is not None and clean_thumb.shape == board_thumb.shape)
                else None
            )

            # 1. Monitor strictly untouched squares (~settle_mask) against clean_thumb FIRST.
            #    Uses zero-blank live verification (never blanks overlay on hover/dots during settle!).
            if now >= suppress_until and frac_clean is not None and clean_thumb is not None:
                untouched = np.where(~settle_mask, frac_clean, 0.0)
                u_cnt = int((untouched > 0.14).sum())
                u_max = float(untouched.max())
                if u_cnt >= 2 or u_max > 0.42:
                    same_as_rej = (
                        last_rejected is not None
                        and last_rejected.shape == board_thumb.shape
                        and float(compute_square_change_fractions(board_thumb, last_rejected, pixel_thr=14).max()) < 0.08
                    )
                    if same_as_rej:
                        with self._lock:
                            self._watch_change_streak = 0
                    elif u_cnt >= 16 and _is_global_brightness_shift(board_thumb, clean_thumb, exclude_mask=settle_mask):
                        with self._lock:
                            self._watch_change_streak = 0
                    else:
                        with self._lock:
                            self._watch_change_streak += 1
                            streak_ok = self._watch_change_streak >= 2
                        if streak_ok:
                            with self._lock:
                                self._live_verify_active = True
                                self._live_verify_prev_bgr = None
                                self._live_verify_prev_seq = cap_seq
                                self._live_verify_last_motion_at = now
                                self._live_verify_started_at = now
                                self._watch_change_streak = 0
                            self._step_live_verify(fps_smooth, pre_settled=False)
                            return
                else:
                    with self._lock:
                        self._watch_change_streak = 0

            # 2. Strobe-proof DWM-lag-resilient overlay paint settle:
            #    Wait for UI paint ACK (bounded at 60ms for headless tests), observe pixel transition
            #    on settle_mask (>0.11 vs pre-swap thumb), require >=75ms post-paint AND 2 identical
            #    frames (<0.04) before locking composite_ref + comp_full_ref.
            expect_overlay = (not cap_excl_ok) and ov_enabled and bool(touch_mask.any()) and self._use_clear_ack
            expect_transition = (not cap_excl_ok) and (expect_overlay or bool(prev_touch_mask.any())) and self._use_clear_ack
            cmp_base = (
                pre_swap_thumb
                if (pre_swap_thumb is not None and pre_swap_thumb.shape == board_thumb.shape)
                else clean_thumb
            )
            frac_swap = (
                compute_square_change_fractions(board_thumb, cmp_base, pixel_thr=14)
                if (cmp_base is not None and cmp_base.shape == board_thumb.shape)
                else None
            )
            swap_max = (
                float(np.where(settle_mask, frac_swap, 0.0).max())
                if (frac_swap is not None and expect_transition and bool(settle_mask.any()))
                else 0.0
            )
            min_post_paint_s = 0.035 + min(0.25, same_fen_rescans * 0.08)

            should_lock = False
            if expect_transition and not saw_overlay:
                if ack_ready and now >= painted_at and swap_max > 0.11:
                    with self._lock:
                        self._saw_overlay_pixels = True
                        self._settle_thumb_prev = board_thumb
                elif now >= ready_at and now >= paint_deadline and now >= suppress_until:
                    should_lock = True
            elif expect_transition and saw_overlay:
                if settle_prev is not None and settle_prev.shape == board_thumb.shape:
                    delta_ov = compute_square_change_fractions(board_thumb, settle_prev, pixel_thr=14)
                    stable_enough = float(delta_ov.max()) < 0.04 and now >= (painted_at + min_post_paint_s)
                    timed_out = now >= (paint_deadline + 0.25)
                    if (stable_enough or timed_out) and now >= suppress_until:
                        should_lock = True
                    else:
                        with self._lock:
                            self._settle_thumb_prev = board_thumb
                else:
                    with self._lock:
                        self._settle_thumb_prev = board_thumb
            elif now >= ready_at and now >= suppress_until:
                should_lock = True

            with self._lock:
                untouched_changing = self._watch_change_streak > 0
            if should_lock and not untouched_changing and not probe_pending:
                self._lock_composite_ref_on_settle(det, board_thumb, expect_overlay, fps_smooth)

            self._emit_telemetry(
                PipelineTelemetry(
                    status="Locked • Ready",
                    board_rect=det.rect,
                    detection_confidence=det.confidence,
                    recognition_confidence=cur_state.mean_confidence if cur_state else 0.0,
                    capture_ms=cap_ms,
                    fps=fps_smooth,
                )
            )
            return

        if now < suppress_until:
            return

        # If holding on a static rejected hover/cursor/drag/effect frame, skip CNN until pixels change
        # (including attenuated touched squares) or until 260ms static dwell expires for touched moves.
        if last_rejected is not None and last_rejected.shape == board_thumb.shape:
            rej_diff = compute_square_change_fractions(board_thumb, last_rejected, pixel_thr=14)
            has_t_rej = (not cap_excl_ok) and bool(touch_mask.any())
            rej_diff_t = (
                compute_square_change_fractions(board_thumb, last_rejected, pixel_thr=10)
                if has_t_rej
                else rej_diff
            )
            rej_max = float(rej_diff.max())
            rej_t_max = float(np.where(touch_mask, rej_diff_t, 0.0).max()) if has_t_rej else 0.0
            if rej_max < 0.06 and rej_t_max < 0.06:
                if rejected_vacated_touched and rejected_since > 0.0 and (now - rejected_since) >= 0.26:
                    with self._lock:
                        self._live_verify_active = True
                        self._live_verify_prev_bgr = None
                        self._live_verify_started_at = now
                        self._live_verify_rejected_streak = 0
                        self._rejected_vacated_touched = False
                    return
                self._emit_telemetry(
                    PipelineTelemetry(
                        status="Locked • Ready",
                        board_rect=det.rect,
                        detection_confidence=det.confidence,
                        recognition_confidence=cur_state.mean_confidence if cur_state else 0.0,
                        capture_ms=cap_ms,
                        fps=fps_smooth,
                    )
                )
                return
            with self._lock:
                self._last_rejected_thumb = None
                self._rejected_since = 0.0
                self._rejected_vacated_touched = False
                self._clean_tried_thumb = None

        # Compare live 128x128 thumb against cached 128x128 composite reference (<0.1ms SIMD!)
        frac = compute_square_change_fractions(board_thumb, comp_ref, pixel_thr=14)
        multi_thr = 0.10 if cap_excl_ok else 0.12
        changed_multi = int((frac > multi_thr).sum())
        has_touch = (not cap_excl_ok) and bool(touch_mask.any())
        frac_t = compute_square_change_fractions(board_thumb, comp_ref, pixel_thr=10) if has_touch else frac
        touched_vals = np.where(touch_mask, frac_t, 0.0) if has_touch else np.zeros((8, 8), dtype=np.float32)
        touched_multi = int((touched_vals > 0.08).sum())
        max_touched_change = float(touched_vals.max())
        max_sq_change = float(frac.max())

        # Defense 2: Uniform global brightness/gamma/MPO shift under unchanged overlay -> re-anchor cleanly!
        if changed_multi >= 16 and _is_global_brightness_shift(
            board_thumb, comp_ref, exclude_mask=(touch_mask if has_touch else None), allow_unchanged_overlay=True
        ):
            aff = _fit_brightness_affine(board_thumb, comp_ref, exclude_mask=(touch_mask if has_touch else None))
            try:
                new_comp_full = self._capturer.capture_region(x0, y0, w, h)
            except ValueError:
                new_comp_full = None
            with self._lock:
                self._composite_ref = board_thumb
                if new_comp_full is not None and float(new_comp_full.std()) >= 6.0:
                    self._comp_full_ref = new_comp_full
                    if aff is not None and self._last_clean_board_bgr is not None:
                        rm, cm, sc = aff
                        self._last_clean_board_bgr = _apply_brightness_affine(
                            self._last_clean_board_bgr, rm, cm, sc
                        )
                        self._last_clean_thumb = _to_thumb_128(self._last_clean_board_bgr)
                self._watch_change_streak = 0
                self._watch_change_thumb = None
                self._single_sq_change_streak = 0
            return

        enter_live_verify = False
        with self._lock:
            if changed_multi >= 2 or touched_multi >= 2:
                self._single_sq_change_streak = 0
                prev_wt = self._watch_change_thumb
                if prev_wt is None or prev_wt.shape != board_thumb.shape:
                    # Tick 1 of change: record baseline motion thumb (rejects 1-frame glitches/flashes!)
                    self._watch_change_thumb = board_thumb
                    self._watch_change_seq = cap_seq
                    self._watch_last_motion_at = now
                    self._watch_motion_started_at = now
                    self._watch_change_streak = 1
                else:
                    motion_max = float(compute_square_change_fractions(board_thumb, prev_wt, pixel_thr=14).max())
                    if motion_max > 0.05 and (now - self._watch_motion_started_at) < 0.65:
                        # Piece is still sliding across the board: track motion cheaply at 60Hz!
                        self._watch_change_thumb = board_thumb
                        self._watch_change_seq = cap_seq
                        self._watch_last_motion_at = now
                        self._watch_change_streak += 1
                    else:
                        # Motion paused on 128x128 thumb -> immediately take full-res settle frame 1
                        # in this same tick (saves 16.6ms round-trip while still verifying 2 full-res frames!)
                        enter_live_verify = True
            elif max_sq_change > 0.14 or max_touched_change > 0.12:
                self._watch_change_streak = 0
                self._watch_change_thumb = None
                self._single_sq_change_streak += 1
                # Single-square sustained change (~65ms): verify cleanly WITHOUT blanking overlay
                if self._single_sq_change_streak >= 4:
                    enter_live_verify = True
            else:
                self._watch_change_streak = 0
                self._watch_change_thumb = None
                self._single_sq_change_streak = 0

            if enter_live_verify:
                self._live_verify_active = True
                self._live_verify_prev_bgr = None
                self._live_verify_prev_seq = cap_seq
                self._live_verify_last_motion_at = (
                    self._watch_last_motion_at
                    if (self._watch_change_seq == cap_seq and self._watch_last_motion_at > 0.0)
                    else now
                )
                self._live_verify_started_at = now
                self._watch_change_streak = 0
                self._watch_change_thumb = None
                self._single_sq_change_streak = 0

        if enter_live_verify:
            # Take full-res settle frame 1 immediately in this same tick (eliminates wasted 16.6ms tick
            # while still verifying full-res animation stability + DXGI frame_seq before committing!)
            self._step_live_verify(fps_smooth, pre_settled=False)
            return

        # Ground-truth sustained highlight turn check (first at >=180ms static dwell, retrying up to
        # 4 times spaced 450ms apart if a capture effect, queued premove, or click was temporarily
        # present): self-heals even a confirmed wrong turn with zero overlay blanking!
        if (
            cur_state is not None
            and changed_multi == 0
            and touched_multi == 0
            and max_sq_change <= 0.10
            and max_touched_change <= 0.10
        ):
            with self._lock:
                do_hl_audit = (
                    self._config.vision.turn_mode == "auto"
                    and self._turn_hl_checked_fen != cur_state.fen
                    and self._state_committed_at > 0.0
                    and (now - self._state_committed_at) >= 0.18
                    and self._turn_hl_attempts < 4
                    and (
                        self._turn_hl_attempts == 0
                        or (now - self._turn_hl_last_attempt_at) >= 0.45
                    )
                )
                if do_hl_audit:
                    self._turn_hl_last_attempt_at = now
                    self._turn_hl_attempts += 1
                    ov_active_b = (
                        (not cap_excl_ok)
                        and self._config.overlay.enabled
                        and bool(self._overlay_touch_mask.any())
                        and self._use_clear_ack
                    )
                    touch_b = self._overlay_touch_mask.copy()
                    alpha_b = self._overlay_alpha_u8
                    ov_b = self._overlay_bgr_u8
                    align_err_b = self._overlay_align_err
                    clean_b_snap = self._last_clean_board_bgr
                    is_turn_confirmed_b = self._tracker.is_turn_confirmed
                    drawn_arrow_pairs_b: set[frozenset[tuple[int, int]]] = set()
                    if ov_active_b and self._last_analysis is not None:
                        for tok in self._last_drawn_arrows_sig:
                            uci_t = tok[2:] if tok.startswith("p:") else tok
                            try:
                                frc_t, trc_t = uci_to_grid_coords(uci_t, cur_state.white_at_bottom)
                                drawn_arrow_pairs_b.add(frozenset((frc_t, trc_t)))
                            except ValueError:
                                pass
            if do_hl_audit:
                try:
                    live_chk = self._capturer.capture_region(x0, y0, w, h)
                except ValueError:
                    live_chk = None
                if live_chk is not None and float(live_chk.std()) >= 6.0:
                    # Guard against a move landing between the thumb capture and full-res capture:
                    # only audit highlights if `live_chk` still matches the settled static `comp_ref`!
                    chk_thumb = _to_thumb_128(live_chk)
                    if (
                        comp_ref is not None
                        and chk_thumb.shape == comp_ref.shape
                        and float(compute_square_change_fractions(chk_thumb, comp_ref, pixel_thr=14).max()) > 0.10
                    ):
                        live_chk = None
                if live_chk is not None and float(live_chk.std()) >= 6.0:
                    if not ov_active_b:
                        chk_bgr = live_chk
                        hl_ignore_b = None
                    elif ov_b is not None and alpha_b is not None and align_err_b < 10.0:
                        chk_bgr = _direct_unblend_board(live_chk, alpha_b, ov_b)
                        hl_ignore_b = None
                    else:
                        chk_bgr = live_chk
                        hl_ignore_b = touch_b
                    hl_b, pm_b = detect_highlight_layers(
                        chk_bgr, det.light_rgb, det.dark_rgb, ignore_mask=hl_ignore_b
                    )
                    # Only override a confirmed turn when ALL 64 squares were visible (`hl_ignore_b is None`);
                    # otherwise an occluded destination + clicked piece could look like a 2-square pair!
                    can_override_b = hl_ignore_b is None
                    # Guard against our own overlay's (from, to) square-highlight residual mimicking a
                    # highlight pair after direct unblend: confirm against pre-overlay `clean_b_snap`!
                    if (
                        can_override_b
                        and ov_active_b
                        and not pm_b
                        and len(hl_b) == 2
                        and align_err_b >= 1.5
                        and frozenset(hl_b) in drawn_arrow_pairs_b
                    ):
                        verified_pre_ov = False
                        if clean_b_snap is not None and clean_b_snap.shape == live_chk.shape:
                            hl_pre, pm_pre = detect_highlight_layers(clean_b_snap, det.light_rgb, det.dark_rgb)
                            if not pm_pre and len(hl_pre) == 2 and frozenset(hl_pre) == frozenset(hl_b):
                                verified_pre_ov = True
                        if not verified_pre_ov:
                            can_override_b = False
                    # Only fall back to `clean_b_snap` (captured at t=0) when turn is STILL UNCONFIRMED;
                    # never let a stale t=0 lagged highlight override an already-confirmed turn!
                    if (
                        not is_turn_confirmed_b
                        and (not pm_b)
                        and len(hl_b) != 2
                        and clean_b_snap is not None
                        and clean_b_snap.shape == live_chk.shape
                    ):
                        hl_c, pm_c = detect_highlight_layers(clean_b_snap, det.light_rgb, det.dark_rgb)
                        if not pm_c and len(hl_c) == 2:
                            hl_b, pm_b = hl_c, pm_c
                    if not pm_b and len(hl_b) == 2:
                        healed_b: RecognizedState | None = None
                        with self._lock:
                            if (
                                self._mode == "WATCHING_LOCKED"
                                and not self._scan_cancelled_unlocked()
                                and self._locked_det == det
                                and self._tracker.current_state is cur_state
                            ):
                                cand_b = self._tracker.heal_turn_from_highlight(
                                    cur_state.grid,
                                    hl_b,
                                    premove_squares=pm_b,
                                    allow_override_confirmed=can_override_b,
                                )
                                healed_b = self._record_turn_heal_unlocked(cur_state, cand_b, now)
                                if healed_b is None and can_override_b and self._tracker.is_turn_confirmed:
                                    self._turn_hl_checked_fen = cur_state.fen
                        if healed_b is not None:
                            self.state_updated.emit(healed_b, det)
                            if healed_b.fen == cur_state.fen:
                                return
                            self._trigger_engine_for_state(healed_b, force=False)
                            self._emit_telemetry(
                                PipelineTelemetry(
                                    status="Locked • Analyzing",
                                    board_rect=det.rect,
                                    detection_confidence=det.confidence,
                                    recognition_confidence=healed_b.mean_confidence,
                                    capture_ms=cap_ms,
                                    fps=fps_smooth,
                                ),
                                force=True,
                            )
                            return

        self._emit_telemetry(
            PipelineTelemetry(
                status="Locked • Ready",
                board_rect=det.rect,
                detection_confidence=det.confidence,
                recognition_confidence=cur_state.mean_confidence if cur_state else 0.0,
                capture_ms=cap_ms,
                fps=fps_smooth,
            )
        )

    def _drop_board_lock(self) -> None:
        self.disable_autoplay("Board lost")
        self._engine.cancel_current()
        with self._lock:
            self._locked_det = None
            self._mode = "SEARCHING"
            self._empty_search_streak = 0
            self._scan_epoch += 1
            self._composite_ref = None
            self._comp_full_ref = None
            self._pre_swap_thumb = None
            self._prev_overlay_touch_mask = np.zeros((8, 8), dtype=bool)
            self._overlay_touch_mask = np.zeros((8, 8), dtype=bool)
            self._overlay_alpha_u8 = None
            self._overlay_bgr_u8 = None
            self._overlay_layers_aligned = False
            self._overlay_shift_xy = (0, 0)
            self._overlay_align_err = 999.0
            self._overlay_state_seq += 1
            self._state_committed_at = 0.0
            self._reset_turn_hl_audit_unlocked(None)
            self._last_clean_board_bgr = None
            self._last_clean_thumb = None
            self._last_clean_cls = None
            self._settle_prev_bgr = None
            self._settle_started_at = 0.0
            self._last_analyzed_fen = None
            self._last_analysis = None
            self._last_drawn_arrows_sig = ()
            self._pending_force_commit = False
            self._consecutive_same_fen_rescans = 0
            self._scan_state_none_streak = 0
            self._live_verify_active = False
            self._live_verify_prev_bgr = None
            self._live_verify_fail_streak = 0
            self._live_verify_rejected_streak = 0
            self._watch_change_thumb = None
            self._watch_change_streak = 0
            self._single_sq_change_streak = 0
            self._uniform_nonblack_streak = 0
            self._last_rejected_thumb = None
            self._rejected_since = 0.0
            self._rejected_vacated_touched = False
            self._clean_tried_thumb = None
            self._need_cache_invalidate = True
            self._tracker.suspend_board_lock()
        self.clear_overlay_requested.emit()
        self.board_detected.emit(None)
