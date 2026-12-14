"""Multi-stage chessboard detector for arbitrary screen captures.

Locates 8x8 chessboards across arbitrary themes (including low-contrast dark modes),
sizes (160px to fullscreen 4K), piece sets, highlights, and cluttered multi-monitor
desktops while excluding the application's own UI windows.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

from ..models import BoardDetection, BoardRect, DetectionSource


@dataclass
class _GridScore:
    valid: bool
    score: float
    light_bgr: tuple[float, float, float]
    dark_bgr: tuple[float, float, float]
    inlier_frac: float
    edge_ratio: float


def _patch_means(image, x_centers, y_centers, pw, ph):
    """Gather the sampled rectangles before filtering instead of blurring the entire screen."""
    def indices(centers, size, limit):
        offsets = np.arange(size) - size // 2
        return np.clip(np.concatenate(centers)[:, None] + offsets, 0, limit-1).ravel()

    ys = indices(y_centers, ph, image.shape[0])
    xs = indices(x_centers, pw, image.shape[1])
    patches = np.take(image[ys], xs, axis=1)
    blurred = cv2.boxFilter(patches, cv2.CV_32F, (pw, ph), borderType=cv2.BORDER_REPLICATE)
    return blurred[ph//2::ph, pw//2::pw].reshape(len(y_centers),8,len(x_centers),8,3).transpose(
        1,3,0,2,4
    ).reshape(8,8,-1,3)


def _sample_square_backgrounds(
    img_bgr: np.ndarray,
    left: float,
    top: float,
    width: float,
    height: float,
) -> np.ndarray | None:
    """Sample six border patches per square so wide piece bases cannot bias the median."""
    h_img, w_img = img_bgr.shape[:2]
    if left < -2 or top < -2 or left + width > w_img + 2 or top + height > h_img + 2:
        return None
    if width < 96 or height < 96:
        return None

    x0_i = max(0, int(math.floor(left)))
    y0_i = max(0, int(math.floor(top)))
    x1_i = min(w_img, int(math.ceil(left + width)))
    y1_i = min(h_img, int(math.ceil(top + height)))
    rh, rw = y1_i - y0_i, x1_i - x0_i
    if rh < 64 or rw < 64:
        return None

    sw = width / 8.0
    sh = height / 8.0
    pw = max(3, int(round(sw * 0.14))) | 1  # odd kernel size
    ph = max(3, int(round(sh * 0.14))) | 1
    inset_x = max(2.0, sw * 0.06) + pw * 0.5
    inset_y = max(2.0, sh * 0.06) + ph * 0.5

    roi = img_bgr[y0_i:y1_i, x0_i:x1_i]

    r_idx = np.arange(8, dtype=np.float32)
    c_idx = np.arange(8, dtype=np.float32)

    y_top = np.clip(np.round((top - y0_i) + r_idx * sh + inset_y).astype(np.int32), 0, rh - 1)
    y_mid = np.rint(y_top + sh * 0.18).astype(np.int32)
    y_bot = np.clip(np.round((top - y0_i) + (r_idx + 1.0) * sh - inset_y).astype(np.int32), 0, rh - 1)
    x_lft = np.clip(np.round((left - x0_i) + c_idx * sw + inset_x).astype(np.int32), 0, rw - 1)
    x_rgt = np.clip(np.round((left - x0_i) + (c_idx + 1.0) * sw - inset_x).astype(np.int32), 0, rw - 1)

    patches = _patch_means(roi, (x_lft, x_rgt), (y_top, y_mid, y_bot), pw, ph)
    return np.median(patches, axis=2).astype(np.float32)


def _sample_highlight_backgrounds(board_bgr: np.ndarray) -> np.ndarray | None:
    """Sample unobstructed pure square background BGR for all 64 squares for highlight detection.

    Uses 6 border points per square (TL, TR, upper-left, upper-right, BL, BR) and averages the
    tightest 3-point cluster per square — eliminating piece-base spillover on wide piece sets
    (Merida/Alpha/Neo) and rank/file coordinate labels while staying resilient to 1-2px drift.
    """
    h, w = board_bgr.shape[:2]
    if w < 96 or h < 96:
        return None
    sw = w / 8.0
    sh = h / 8.0
    pw = max(3, int(round(sw * 0.08))) | 1
    ph = max(3, int(round(sh * 0.08))) | 1
    ix = max(2.0 if sw < 30.0 else 3.0, sw * 0.06) + pw * 0.5
    iy = max(2.0 if sh < 30.0 else 3.0, sh * 0.06) + ph * 0.5

    r_idx = np.arange(8, dtype=np.float32)
    c_idx = np.arange(8, dtype=np.float32)

    yt = np.clip(np.round(r_idx * sh + iy).astype(np.int32), 0, h - 1)
    ym = np.clip(np.round(r_idx * sh + sh * 0.34).astype(np.int32), 0, h - 1)
    yb = np.clip(np.round((r_idx + 1.0) * sh - iy).astype(np.int32), 0, h - 1)
    xl = np.clip(np.round(c_idx * sw + ix).astype(np.int32), 0, w - 1)
    xr = np.clip(np.round((c_idx + 1.0) * sw - ix).astype(np.int32), 0, w - 1)

    pts = _patch_means(board_bgr, (xl, xr), (yt, ym, yb), pw, ph)
    diff = pts[:, :, :, None, :] - pts[:, :, None, :, :]
    d2 = (diff * diff).sum(axis=-1)  # (8, 8, 6, 6)
    order = np.argsort(d2, axis=-1)  # nearest indices per point
    d2_sorted = np.take_along_axis(d2, order, axis=-1)
    cluster_cost = d2_sorted[:, :, :, 1] + d2_sorted[:, :, :, 2]  # (8, 8, 6)
    best_i = np.argmin(cluster_cost, axis=-1)  # (8, 8)
    rr, cc = np.indices((8, 8))
    nbrs = order[rr, cc, best_i, :3]  # (8, 8, 3) indices of tightest 3 border points
    return pts[rr[:, :, None], cc[:, :, None], nbrs].mean(axis=2).astype(np.float32)


def detect_highlight_layers(
    board_bgr: np.ndarray,
    light_rgb: tuple[int, int, int],
    dark_rgb: tuple[int, int, int],
    threshold: float = 17.5,
    ignore_mask: np.ndarray | None = None,
) -> tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]:
    """Identify highlighted last-move squares AND separate crimson/red queued premove squares.

    Returns `(last_move_squares, premove_red_squares)`.
    - Ignores any square where `ignore_mask[r, c]` is True (e.g. overlay-covered squares during settle).
    - Uses 6-point tight-cluster background sampling + noise-adaptive threshold so subtle light-square
      highlights (e.g. Chess.com Brown) are caught without false triggers on wide piece sets or wood grain.
    - Scans up to 14 changed squares so chained multi-premoves never evict the 2 yellow last-move squares.
    - Deprioritizes crimson/red (check/Chess.com premove) and deep blue/cyan (Lichess premove / selection)
      pairs whenever a clean same-tint last-move pair exists.
    - Retains ALL squares belonging to the winning same-tint cluster (e.g. 3 yellow squares when clicking
      a piece to refocus Chess.com) so downstream chess-geometry checks never drop the true destination square.
    - Reports `premove_red_squares` whenever >=2 crimson/red squares exist (a red check highlight is only 1 square).
    """
    bg = _sample_highlight_backgrounds(board_bgr)
    if bg is None:
        return (), ()

    light_bgr = np.array([light_rgb[2], light_rgb[1], light_rgb[0]], dtype=np.float32)
    dark_bgr = np.array([dark_rgb[2], dark_rgb[1], dark_rgb[0]], dtype=np.float32)

    rr, cc = np.indices((8, 8))
    even_mask = (rr + cc) % 2 == 0
    if ignore_mask is not None and ignore_mask.shape == (8, 8):
        # OpenCV masks are commonly uint8. Inverting those directly indexes rows.
        ignore_mask = ignore_mask.astype(bool, copy=False)
        valid_even = even_mask & (~ignore_mask)
        valid_odd = (~even_mask) & (~ignore_mask)
    else:
        valid_even = even_mask
        valid_odd = ~even_mask
    if bool(valid_even.any()) and bool(valid_odd.any()):
        cur_light = np.median(bg[valid_even], axis=0)
        cur_dark = np.median(bg[valid_odd], axis=0)
        if np.linalg.norm(cur_light - cur_dark) >= 16.0:
            light_bgr = cur_light
            dark_bgr = cur_dark

    even_dists = np.linalg.norm(bg[valid_even] - light_bgr, axis=1) if bool(valid_even.any()) else np.zeros(0)
    odd_dists = np.linalg.norm(bg[valid_odd] - dark_bgr, axis=1) if bool(valid_odd.any()) else np.zeros(0)
    def noise_threshold(distances: np.ndarray) -> float:
        if not len(distances):
            return float(threshold)
        # A long premove chain can cover over a quarter of one square color.
        # Bound the noise estimate by the still-unhighlighted majority.
        median, upper = np.percentile(distances, (50, 75))
        return max(float(threshold), float(min(upper, 2 * median)) * 2.3 + 9.0)

    even_threshold = noise_threshold(even_dists)
    odd_threshold = noise_threshold(odd_dists)

    diffs: list[tuple[float, int, int, np.ndarray, np.ndarray, np.ndarray]] = []
    for r in range(8):
        for c in range(8):
            if ignore_mask is not None and ignore_mask.shape == (8, 8) and bool(ignore_mask[r, c]):
                continue
            is_even = (r + c) % 2 == 0
            expected = light_bgr if is_even else dark_bgr
            eff_threshold = even_threshold if is_even else odd_threshold
            obs = bg[r, c]
            delta = obs - expected
            dist = float(np.linalg.norm(delta))
            if dist >= eff_threshold:
                diffs.append((dist, r, c, obs, expected, delta))

    if not diffs:
        return (), ()

    diffs.sort(key=lambda item: item[0], reverse=True)
    top = diffs[:14]

    def _alpha_tint_error(i: int, j: int) -> float:
        _, _, _, bi, ei, _ = top[i]
        _, _, _, bj, ej, _ = top[j]
        best_e = 1e9
        for alpha in (0.25, 0.38, 0.50, 0.65, 0.80):
            hi = np.clip(ei + (bi - ei) / alpha, 0.0, 255.0)
            hj = np.clip(ej + (bj - ej) / alpha, 0.0, 255.0)
            h_mid = 0.5 * (hi + hj)
            ri = ei * (1.0 - alpha) + h_mid * alpha
            rj = ej * (1.0 - alpha) + h_mid * alpha
            err = 0.5 * (float(np.linalg.norm(ri - bi)) + float(np.linalg.norm(rj - bj)))
            if err < best_e:
                best_e = err
        return best_e

    is_red_flags: list[bool] = []
    is_blue_flags: list[bool] = []
    is_deep_blue_flags: list[bool] = []
    red_metrics: list[tuple[float, float]] = []
    for _, _, _, obs, _, delta in top:
        # Crimson/red/coral tint (Chess.com premove or check): R dominates B & G AND shift is redward.
        # On cool dark tiles (e.g. Icy Blue / Green dark-square Bishop premoves), raw red_dom blends
        # lower even when R jumps strongly while G drops/stays flat and red_shift is huge.
        red_dom = float(obs[2] - max(obs[1], obs[0]))
        red_shift = float(delta[2] - 0.5 * (delta[1] + delta[0]))
        red_metrics.append((red_dom, red_shift))
        is_red = (red_dom > 36.0 and red_shift > 26.0) or (
            red_dom > 12.0 and red_shift > 38.0 and float(delta[2]) > 28.0 and float(delta[1]) < 8.0
        )
        is_red_flags.append(is_red)

        # Deep blue/indigo/navy (Lichess premove) vs cyan click vs pastel lavender/purple last-move (RoChess).
        # Lichess dark navy premoves heavily DARKEN the square (delta_luma < -32, delta_B < +12).
        # Pastel lavender/purple last-move highlights (e.g. RoChess) BRIGHTEN blue (delta_B > +12) while
        # keeping red above green (obs_R >= obs_G + 10) -> must NEVER be discarded as Lichess deep navy!
        blue_shift = float(delta[0] - 0.5 * (delta[1] + delta[2]))
        delta_luma = 0.114 * float(delta[0]) + 0.587 * float(delta[1]) + 0.299 * float(delta[2])
        is_pastel_purple = float(delta[0]) > 12.0 and float(obs[2]) >= float(obs[1]) + 10.0 and delta_luma > -34.0
        is_deep_blue = (
            blue_shift > 32.0
            and float(delta[2]) < -20.0
            and float(delta[1]) < -20.0
            and delta_luma < -32.0
            and float(delta[0]) < 12.0
        )
        is_blue = is_deep_blue or (blue_shift > 32.0 and float(delta[2]) < -10.0 and not is_pastel_purple)
        is_blue_flags.append(is_blue)
        is_deep_blue_flags.append(is_deep_blue)

    # Expand red premove detection across dark/cool tiles whose red dominance blended slightly lower
    primary_red_indices = [idx for idx, flag in enumerate(is_red_flags) if flag]
    if primary_red_indices:
        for k in range(len(top)):
            if is_red_flags[k]:
                continue
            r_dom, r_shift = red_metrics[k]
            if (r_dom > 24.0 and r_shift > 18.0) or (
                r_dom > 8.0 and r_shift > 30.0 and float(top[k][5][2]) > 22.0 and float(top[k][5][1]) < 10.0
            ):
                if any(_alpha_tint_error(k, r_idx) <= 18.0 for r_idx in primary_red_indices):
                    is_red_flags[k] = True

    red_squares = tuple((top[idx][1], top[idx][2]) for idx, is_r in enumerate(is_red_flags) if is_r)
    premove_red_squares = red_squares if len(red_squares) >= 2 else ()

    # Strict 1-square / 2-square validation: never leak red premoves, red check + unrelated square,
    # Lichess deep-navy premoves, or mismatched tint pairs (e.g. cyan click + 1 yellow square) into last_move_squares!
    if len(top) == 1:
        if is_red_flags[0] or is_deep_blue_flags[0]:
            return (), ()
        return ((top[0][1], top[0][2]),), ()

    if len(top) == 2:
        if is_red_flags[0] and is_red_flags[1]:
            return (), premove_red_squares
        if is_red_flags[0] != is_red_flags[1]:
            return (), ()
        if is_deep_blue_flags[0] and is_deep_blue_flags[1]:
            return (), ()
        if _alpha_tint_error(0, 1) > 24.0:
            return (), ()
        return ((top[0][1], top[0][2]), (top[1][1], top[1][2])), ()

    # When 3+ squares are highlighted (e.g., red check + yellow last-move, clicked own piece + last-move,
    # Chess.com red premove chain + yellow last-move, or Lichess blue premove + yellow last-move),
    # use light/dark base-color-invariant alpha-blend tint matching to isolate the true tint cluster!
    best_clean: tuple[float, int, int] | None = None
    best_non_red: tuple[float, int, int] | None = None
    best_any: tuple[float, int, int] | None = None
    for i in range(len(top)):
        di = top[i][0]
        for j in range(i + 1, len(top)):
            dj = top[j][0]
            err = _alpha_tint_error(i, j)
            if err > 18.0:
                continue
            # Lower score is better: prioritize tight tint match, break ties with stronger highlight
            score = err - 0.02 * (di + dj)
            if best_any is None or score < best_any[0]:
                best_any = (score, i, j)
            if not is_red_flags[i] and not is_red_flags[j]:
                if best_non_red is None or score < best_non_red[0]:
                    best_non_red = (score, i, j)
                if not is_blue_flags[i] and not is_blue_flags[j]:
                    if best_clean is None or score < best_clean[0]:
                        best_clean = (score, i, j)

    if best_clean is not None:
        chosen = best_clean
        tier = "clean"
    elif best_non_red is not None:
        chosen = best_non_red
        tier = "non_red"
    else:
        chosen = best_any
        tier = "any"

    if chosen is not None:
        _, pi, pj = chosen
        # Never leak pure red premove/check pairs or Lichess deep-navy premove pairs as last-move highlights!
        if tier == "any" and (is_red_flags[pi] or is_red_flags[pj]):
            return (), premove_red_squares
        if tier == "non_red" and is_deep_blue_flags[pi] and is_deep_blue_flags[pj]:
            return (), premove_red_squares
        cluster_indices = [pi, pj]
        extra_scored: list[tuple[float, int]] = []
        for k in range(len(top)):
            if k == pi or k == pj:
                continue
            if tier == "clean" and (is_red_flags[k] or is_blue_flags[k]):
                continue
            if tier == "non_red" and is_red_flags[k]:
                continue
            ek_i = _alpha_tint_error(k, pi)
            ek_j = _alpha_tint_error(k, pj)
            if ek_i <= 14.0 and ek_j <= 14.0:
                extra_scored.append((0.5 * (ek_i + ek_j), k))
        extra_scored.sort(key=lambda item: item[0])
        for _, k in extra_scored[:4]:
            cluster_indices.append(k)
        return tuple((top[idx][1], top[idx][2]) for idx in cluster_indices), premove_red_squares

    non_red = tuple((top[idx][1], top[idx][2]) for idx in range(len(top)) if not is_red_flags[idx])
    return non_red[:6], premove_red_squares


def detect_highlighted_squares(
    board_bgr: np.ndarray,
    light_rgb: tuple[int, int, int],
    dark_rgb: tuple[int, int, int],
    threshold: float = 17.5,
) -> tuple[tuple[int, int], ...]:
    """Identify squares whose border background color differs from the standard board palette."""
    last_move_sqs, _ = detect_highlight_layers(board_bgr, light_rgb, dark_rgb, threshold=threshold)
    return last_move_sqs


def _compute_color_gradients(img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute fast max-across-RGB horizontal (d/dy) and vertical (d/dx) central edge strengths."""
    h, w = img_bgr.shape[:2]
    ev = np.zeros((h, w), dtype=np.float32)
    eh = np.zeros((h, w), dtype=np.float32)
    if w > 2:
        dv = cv2.absdiff(img_bgr[:, 2:], img_bgr[:, :-2])
        ev[:, 1:-1] = _channel_max(dv) * 0.5
    if h > 2:
        dh = cv2.absdiff(img_bgr[2:, :], img_bgr[:-2, :])
        eh[1:-1, :] = _channel_max(dh) * 0.5
    return ev, eh


def _channel_max(bgr: np.ndarray) -> np.ndarray:
    b, g, r = cv2.split(bgr)
    cv2.max(b, g, dst=b)
    return cv2.max(b, r, dst=b)


def _line_gradients(img, centers, axis, radius):
    """Read only strips used by the seven grid-line probes and their neighbours."""
    n = img.shape[axis]
    idx = np.unique(np.clip(np.asarray(centers)[:, None] + np.arange(-radius, radius+1), 0, n-1))
    if axis == 1:
        delta = cv2.absdiff(img[:, idx], img[:, idx-1])
    else:
        delta = cv2.absdiff(img[idx], img[idx-1])
    if idx[0] == 0:
        delta.swapaxes(0, axis)[0] = 0
    return idx, _channel_max(delta).astype(np.float32)


def _compute_forward_gradients(img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute fast 1px forward-difference max-RGB gradients using OpenCV SIMD uint8 ops."""
    h, w = img_bgr.shape[:2]
    ev = np.zeros((h, w), dtype=np.float32)
    eh = np.zeros((h, w), dtype=np.float32)
    if w > 1:
        dv = cv2.absdiff(img_bgr[:, 1:], img_bgr[:, :-1])
        ev[:, 1:] = _channel_max(dv)
    if h > 1:
        dh = cv2.absdiff(img_bgr[1:, :], img_bgr[:-1, :])
        eh[1:, :] = _channel_max(dh)
    return ev, eh


_IDX_8 = np.arange(8, dtype=np.float32)
_RR_8, _CC_8 = np.indices((8, 8))
_EVEN_MASK_8 = (_RR_8 + _CC_8) % 2 == 0
_ODD_MASK_8 = ~_EVEN_MASK_8


def _quick_downscaled_parity_ok(small_blur: np.ndarray, cx: float, cy: float, csize: float) -> bool:
    """Ultra-fast (<0.02ms) permissive checkerboard pre-filter on a pre-blurred downscaled image.

    Accepts either normal or 1-square-shifted parity (either even>odd or odd>even) so
    valid boards with ±1 square comb offsets always pass while desktop clutter is rejected
    before expensive full-resolution refinement.
    """
    hs, ws = small_blur.shape[:2]
    if csize < 52:
        return True  # Very small downscaled boards (e.g. 160px on 4K) skip downscaled filter
    l = max(0.0, min(float(ws - 48), cx))
    t = max(0.0, min(float(hs - 48), cy))
    sz = min(csize, float(ws - l), float(hs - t))
    if sz < 52:
        return True

    sw = sz / 8.0
    # Keep the 3x3 blur inside each square on both sides after rounding.
    inset = max(2.0, sw * 0.14)
    yt = np.clip((t + _IDX_8 * sw + inset + 0.5).astype(np.int32), 0, hs - 1)
    yb = np.clip((t + (_IDX_8 + 1.0) * sw - inset + 0.5).astype(np.int32), 0, hs - 1)
    xl = np.clip((l + _IDX_8 * sw + inset + 0.5).astype(np.int32), 0, ws - 1)
    xr = np.clip((l + (_IDX_8 + 1.0) * sw - inset + 0.5).astype(np.int32), 0, ws - 1)

    # Exact median of 4 corners: ((a+b+c+d) - min - max) * 0.5 — zero np.median overhead!
    c0 = small_blur[yt[:, None], xl[None, :]]
    c1 = small_blur[yt[:, None], xr[None, :]]
    c2 = small_blur[yb[:, None], xl[None, :]]
    c3 = small_blur[yb[:, None], xr[None, :]]
    c_min = np.minimum(np.minimum(c0, c1), np.minimum(c2, c3))
    c_max = np.maximum(np.maximum(c0, c1), np.maximum(c2, c3))
    bg = (c0 + c1 + c2 + c3 - c_min - c_max) * 0.5  # (8, 8, 3)

    even_c = bg[_EVEN_MASK_8]
    odd_c = bg[_ODD_MASK_8]
    c_e = np.partition(even_c, 16, axis=0)[16]
    c_o = np.partition(odd_c, 16, axis=0)[16]
    diff_co = c_e - c_o
    sep2 = float(diff_co[0] * diff_co[0] + diff_co[1] * diff_co[1] + diff_co[2] * diff_co[2])
    if sep2 < 121.0:  # 11.0^2
        return False

    # Permissive bimodal separation check using squared L2 (avoids sqrt)
    d_ee = ((even_c - c_e) ** 2).sum(axis=1)
    d_eo = ((even_c - c_o) ** 2).sum(axis=1)
    d_oo = ((odd_c - c_o) ** 2).sum(axis=1)
    d_oe = ((odd_c - c_e) ** 2).sum(axis=1)
    good = int((d_ee < d_eo * 0.7225).sum()) + int((d_oo < d_oe * 0.7225).sum())  # 0.85^2
    return good >= 36  # 36/64 = 0.5625


def _score_candidate_grid(
    img_bgr: np.ndarray,
    left: float,
    top: float,
    width: float,
    height: float,
    ev_full: np.ndarray | None = None,
    eh_full: np.ndarray | None = None,
    strict: bool = True,
) -> _GridScore:
    """Evaluate how strongly a rectangle matches a true 8x8 chessboard."""
    invalid = _GridScore(False, 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0, 0.0)
    h_img, w_img = img_bgr.shape[:2]

    # A least-squares fit of the minimum 112px grid can fall a few ulps short.
    if min(width, height) < 112 - 1e-6:
        return invalid
    if left < -2 or top < -2 or left + width > w_img + 2 or top + height > h_img + 2:
        return invalid

    aspect = width / max(1e-6, height)
    if aspect < 0.94 or aspect > 1.06:
        return invalid

    bg = _sample_square_backgrounds(img_bgr, left, top, width, height)
    if bg is None:
        return invalid

    rr, cc = np.indices((8, 8))
    even_mask = (rr + cc) % 2 == 0
    odd_mask = ~even_mask

    even_colors = bg[even_mask]
    odd_colors = bg[odd_mask]

    c_light = np.median(even_colors, axis=0)
    c_dark = np.median(odd_colors, axis=0)

    color_sep = float(np.linalg.norm(c_light - c_dark))
    if color_sep < 16.0:
        return invalid

    # Chromatic themes can have distinct colors at the same luminance.
    luma_light = 0.114 * c_light[0] + 0.587 * c_light[1] + 0.299 * c_light[2]
    luma_dark = 0.114 * c_dark[0] + 0.587 * c_dark[1] + 0.299 * c_dark[2]
    if luma_light < luma_dark - 3.0:
        return invalid

    d_even = np.linalg.norm(even_colors - c_light, axis=1)
    d_odd = np.linalg.norm(odd_colors - c_dark, axis=1)

    tol = max(18.0, min(42.0, color_sep * 0.42))
    inlier_even = d_even <= tol
    inlier_odd = d_odd <= tol

    d_even_opp = np.linalg.norm(even_colors - c_dark, axis=1)
    d_odd_opp = np.linalg.norm(odd_colors - c_light, axis=1)
    strict_even = inlier_even & (d_even < d_even_opp * 0.65)
    strict_odd = inlier_odd & (d_odd < d_odd_opp * 0.65)

    inlier_map = np.zeros((8, 8), dtype=bool)
    inlier_map[even_mask] = strict_even
    inlier_map[odd_mask] = strict_odd

    total_inliers = int(inlier_map.sum())
    inlier_frac = total_inliers / 64.0
    min_inlier_frac = 0.78 if strict else 0.50
    if inlier_frac < min_inlier_frac:
        return invalid

    row_counts = inlier_map.sum(axis=1)
    col_counts = inlier_map.sum(axis=0)
    # When brightness cannot disambiguate parity, a missing outer rank/file
    # could let a one-square displacement survive the relaxed lock checks.
    if strict or luma_light < luma_dark + 3.0:
        if int(row_counts.min()) < 5 or int(col_counts.min()) < 5:
            return invalid
        trim_k = 26
        max_rel_err = 0.32
    else:
        # Locked-board verification tolerates a selected Rook/Queen tinting an entire rank, file,
        # and diagonals (~20+ squares) while still rejecting non-chess windows immediately!
        if int((row_counts >= 3).sum()) < 6 or int((col_counts >= 3).sum()) < 6:
            return invalid
        # A selection tint can resemble one base color. Random two-color grids
        # instead have many outright swaps in both directions.
        swapped_even = (d_even_opp <= tol) & (d_even_opp < d_even * 0.65)
        swapped_odd = (d_odd_opp <= tol) & (d_odd_opp < d_odd * 0.65)
        if min(np.count_nonzero(swapped_even), np.count_nonzero(swapped_odd)) >= 8:
            return invalid
        # A two-file or diagonal move preserves parity in the old crop but
        # exposes two flat strips of desktop. Tinted ranks retain variation.
        flat_limit = max(4.0, color_sep * 0.08)
        flat_ranks = np.ptp(bg, axis=1).max(axis=1) < flat_limit
        flat_files = np.ptp(bg, axis=0).max(axis=1) < flat_limit
        if np.count_nonzero(flat_ranks) + np.count_nonzero(flat_files) >= 2:
            return invalid
        trim_k = 18
        max_rel_err = 0.36

    trim_err = 0.5 * (float(np.sort(d_even)[:trim_k].mean()) + float(np.sort(d_odd)[:trim_k].mean()))
    rel_err = trim_err / max(1.0, color_sep)
    if rel_err > max_rel_err:
        return invalid

    x0_i = max(0, int(round(left)))
    y0_i = max(0, int(round(top)))
    x1_i = min(w_img, int(round(left + width)))
    y1_i = min(h_img, int(round(top + height)))
    if x1_i - x0_i < 96 or y1_i - y0_i < 96:
        return invalid

    roi = img_bgr[y0_i:y1_i, x0_i:x1_i]

    def edge_strength(axis, start, span, origin, gradients):
        centers = np.rint(start + np.arange(1, 8) * (span / 8)).astype(int) - origin
        centers = centers[(centers >= 3) & (centers < roi.shape[axis]-3)]
        if len(centers) < 6:
            return None
        if gradients is None:
            idx, strip = _line_gradients(roi, centers, axis, 3)
            centers = np.searchsorted(idx, centers)
        else:
            strip = gradients[y0_i:y1_i, x0_i:x1_i]
        if axis == 1:
            strip = strip.T
        band = np.maximum(np.maximum(strip[centers-1], strip[centers]), strip[centers+1])
        adjacent = 0.5 * (strip[centers-3] + strip[centers+3])
        return (float(np.median(np.percentile(band, 60, axis=1))),
                float(np.median(np.percentile(adjacent, 45, axis=1))) + 1.5)

    vertical = edge_strength(1, left, width, x0_i, ev_full)
    horizontal = edge_strength(0, top, height, y0_i, eh_full)
    if vertical is None or horizontal is None:
        return invalid
    v_med, v_bg = vertical
    h_med, h_bg = horizontal
    # Gradients are measured in the strongest channel. L2 alone overstates
    # the required edge strength for softly resampled grayscale boards.
    channel_sep = float(np.max(np.abs(c_light - c_dark)))
    if min(v_med, h_med) < max(5.0, channel_sep * 0.16, color_sep * 0.12):
        return invalid
    if min(v_med, h_med) > 3.0 * channel_sep:
        # Heavy ruling on a striped table can mimic faint checker colors at
        # the border samples. Check parity independently inside each cell.
        ys = ((_IDX_8 + 0.2) * roi.shape[0] / 8).astype(int)
        xs = ((_IDX_8 + 0.2) * roi.shape[1] / 8).astype(int)
        inside = roi[ys[:, None], xs]
        contrast = np.median(inside[even_mask], axis=0) - np.median(inside[odd_mask], axis=0)
        if np.dot(contrast, c_light - c_dark) <= 0:
            return invalid

    edge_ratio = min(v_med / v_bg, h_med / h_bg)
    if edge_ratio < (1.35 if strict else 1.25):
        return invalid

    parity_score = min(1.0, inlier_frac)
    consistency_score = max(0.0, 1.0 - rel_err * 2.2)
    edge_score = min(1.0, (edge_ratio - 1.0) / 3.5)
    aspect_score = max(0.0, 1.0 - abs(aspect - 1.0) * 10.0)
    contrast_score = min(1.0, color_sep / 55.0)

    final_score = (
        0.38 * parity_score
        + 0.27 * consistency_score
        + 0.20 * edge_score
        + 0.10 * contrast_score
        + 0.05 * aspect_score
    )
    return _GridScore(
        valid=True,
        score=float(final_score),
        light_bgr=(float(c_light[0]), float(c_light[1]), float(c_light[2])),
        dark_bgr=(float(c_dark[0]), float(c_dark[1]), float(c_dark[2])),
        inlier_frac=inlier_frac,
        edge_ratio=edge_ratio,
    )


def _refine_grid_subpixel(
    img_bgr: np.ndarray,
    left: float,
    top: float,
    width: float,
    height: float,
    search_radius: int | None = None,
) -> tuple[float, float, float, float]:
    """Refine (left, top, width, height) to sub-pixel accuracy by fitting the 7x7 internal lines.

    Uses 1px forward-difference edge-coverage fraction so continuous tile boundaries
    (~95-100% row/column coverage) completely dominate high-contrast piece bases (~45% coverage).
    """
    h_img, w_img = img_bgr.shape[:2]
    sw = width / 8.0
    sh = height / 8.0
    search_r = (
        search_radius
        if search_radius is not None
        else max(5, min(18, int(round(max(sw, sh) * 0.22))))
    )
    search_r = max(4, min(int(max(sw, sh) * 0.42), search_r))
    pad = max(12, search_r + int(round(max(sw, sh) * 0.20)))

    rx0 = max(0, int(round(left)) - pad)
    ry0 = max(0, int(round(top)) - pad)
    rx1 = min(w_img, int(round(left + width)) + pad)
    ry1 = min(h_img, int(round(top + height)) + pad)
    if rx1 - rx0 < 96 or ry1 - ry0 < 96:
        return left, top, width, height

    roi = img_bgr[ry0:ry1, rx0:rx1]

    iy0 = max(0, int(round(top - ry0 + sh * 0.12)))
    iy1 = min(roi.shape[0], int(round(top + height - ry0 - sh * 0.12)))
    ix0 = max(0, int(round(left - rx0 + sw * 0.12)))
    ix1 = min(roi.shape[1], int(round(left + width - rx0 - sw * 0.12)))
    if iy1 <= iy0 + 16 or ix1 <= ix0 + 16:
        return left, top, width, height

    # Adaptive edge threshold from board contrast (safe fallback for rough unaligned initial boxes)
    bg = _sample_square_backgrounds(img_bgr, left, top, width, height)
    if bg is not None:
        rr, cc = np.indices((8, 8))
        c_l = np.median(bg[(rr + cc) % 2 == 0], axis=0)
        c_d = np.median(bg[(rr + cc) % 2 == 1], axis=0)
        chan_sep = float(np.max(np.abs(c_l - c_d)))
        edge_thr = max(6.0, min(26.0, chan_sep * 0.30)) if chan_sep >= 12.0 else 9.0
    else:
        edge_thr = 9.0

    def coverage(axis, start, step, sample):
        centers = np.rint(start + np.arange(1, 8) * step).astype(int)
        # Include outward rounding of a fractional boundary and its neighbor.
        idx, grad = _line_gradients(sample, centers, axis, search_r + 2)
        result = np.zeros(roi.shape[axis], dtype=np.float64)
        result[idx] = ((grad >= edge_thr).mean(axis=1-axis)
                       + 0.002 * np.minimum(grad, edge_thr * 2).mean(axis=1-axis))
        return result

    v_cov = coverage(1, left-rx0, sw, roi[iy0:iy1])
    h_cov = coverage(0, top-ry0, sh, roi[:, ix0:ix1])

    xs_k: list[int] = []
    xs_pos: list[float] = []
    for k in range(1, 8):
        est = left + k * sw - rx0
        lo = max(1, math.floor(est) - search_r)
        hi = min(len(v_cov) - 2, math.ceil(est) + search_r)
        if hi <= lo:
            continue
        seg = v_cov[lo : hi + 1]
        p_idx = lo + int(np.argmax(seg))
        if v_cov[p_idx] < 0.25:
            continue
        y_l, y_c, y_r = float(v_cov[p_idx - 1]), float(v_cov[p_idx]), float(v_cov[p_idx + 1])
        denom = y_l - 2.0 * y_c + y_r
        delta = 0.5 * (y_l - y_r) / denom if abs(denom) > 1e-5 else 0.0
        delta = max(-0.5, min(0.5, delta))
        xs_k.append(k)
        xs_pos.append(rx0 + p_idx + delta)

    ys_k: list[int] = []
    ys_pos: list[float] = []
    for k in range(1, 8):
        est = top + k * sh - ry0
        lo = max(1, math.floor(est) - search_r)
        hi = min(len(h_cov) - 2, math.ceil(est) + search_r)
        if hi <= lo:
            continue
        seg = h_cov[lo : hi + 1]
        p_idx = lo + int(np.argmax(seg))
        if h_cov[p_idx] < 0.25:
            continue
        y_l, y_c, y_r = float(h_cov[p_idx - 1]), float(h_cov[p_idx]), float(h_cov[p_idx + 1])
        denom = y_l - 2.0 * y_c + y_r
        delta = 0.5 * (y_l - y_r) / denom if abs(denom) > 1e-5 else 0.0
        delta = max(-0.5, min(0.5, delta))
        ys_k.append(k)
        ys_pos.append(ry0 + p_idx + delta)

    def _robust_line_fit(ks: list[int], vals: list[float], orig_start: float, orig_step: float) -> tuple[float, float]:
        if len(ks) < 4:
            return orig_start, orig_step
        slopes = []
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                dk = ks[j] - ks[i]
                if dk > 0:
                    slopes.append((vals[j] - vals[i]) / dk)
        step = float(np.median(slopes))
        if abs(step - orig_step) > orig_step * 0.14:
            return orig_start, orig_step
        intercepts = [v - k * step for k, v in zip(ks, vals)]
        start = float(np.median(intercepts))
        inliers = [(k, v) for k, v in zip(ks, vals) if abs(v - (start + k * step)) <= 1.8]
        if len(inliers) >= 4:
            k_arr = np.array([p[0] for p in inliers], dtype=np.float64)
            v_arr = np.array([p[1] for p in inliers], dtype=np.float64)
            step, start = np.polyfit(k_arr, v_arr, 1)
        return float(start), float(step)

    new_left, new_sw = _robust_line_fit(xs_k, xs_pos, left, sw)
    new_top, new_sh = _robust_line_fit(ys_k, ys_pos, top, sh)
    new_w = new_sw * 8.0
    new_h = new_sh * 8.0

    if (
        new_left < -2
        or new_top < -2
        or new_left + new_w > w_img + 2
        or new_top + new_h > h_img + 2
        or abs(new_w - new_h) / max(1.0, max(new_w, new_h)) > 0.06
    ):
        return left, top, width, height
    return new_left, new_top, new_w, new_h


def _best_shift_disambiguation(
    img_bgr: np.ndarray,
    left: float,
    top: float,
    width: float,
    height: float,
    coarse_search_r: int | None = None,
) -> tuple[float, float, float, float, _GridScore]:
    """Refine coarse candidate onto true full-res grid lines FIRST, then disambiguate {-1, 0, +1} shifts."""
    # Step 1: Snap coarse downscaled proposal onto exact full-res internal lines BEFORE strict scoring!
    # Crucial on 1440p & 4K where downscaled 1px quantization maps to 3-16px full-res drift.
    snapped_l, snapped_t, snapped_w, snapped_h = _refine_grid_subpixel(
        img_bgr, left, top, width, height, search_radius=coarse_search_r
    )
    # Second pass tight refinement in case initial spacing shifted by a few pixels
    snapped_l, snapped_t, snapped_w, snapped_h = _refine_grid_subpixel(
        img_bgr, snapped_l, snapped_t, snapped_w, snapped_h, search_radius=6
    )

    sw = snapped_w / 8.0
    sh = snapped_h / 8.0
    best_score = _score_candidate_grid(img_bgr, snapped_l, snapped_t, snapped_w, snapped_h)
    best_box = (snapped_l, snapped_t, snapped_w, snapped_h)

    # Check all 8 neighboring 1-square shifts (fixes outer-border off-by-1 proposals)
    for dy in (-1, 0, 1):
        if best_score.valid and best_score.score + 0.015 >= 1.0:
            break  # No other grid can beat the replacement margin.
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            cand_l = snapped_l + dx * sw
            cand_t = snapped_t + dy * sh
            sc = _score_candidate_grid(img_bgr, cand_l, cand_t, snapped_w, snapped_h)
            if sc.valid and (not best_score.valid or sc.score > best_score.score + 0.015):
                best_score = sc
                best_box = (cand_l, cand_t, snapped_w, snapped_h)

    # Final tight sub-pixel fit on the winning shifted box
    if best_score.valid:
        rl, rt, rw, rh = _refine_grid_subpixel(img_bgr, *best_box, search_radius=5)
        rsc = _score_candidate_grid(img_bgr, rl, rt, rw, rh)
        if rsc.valid and rsc.score >= best_score.score - 0.03:
            return rl, rt, rw, rh, rsc

    return best_box[0], best_box[1], best_box[2], best_box[3], best_score


def _extract_1d_peaks(profile: np.ndarray, min_val: float, min_dist: int = 7) -> list[int]:
    """Find local maxima in a 1D signal separated by at least min_dist pixels."""
    n = len(profile)
    if n < 5:
        return []
    candidates = []
    for i in range(1, n - 1):
        v = float(profile[i])
        if v >= min_val and v >= profile[i - 1] and v >= profile[i + 1]:
            candidates.append((v, i))
    candidates.sort(reverse=True)
    kept: list[int] = []
    for _, idx in candidates:
        if all(abs(idx - k) >= min_dist for k in kept):
            kept.append(idx)
    kept.sort()
    return kept


def _estimate_candidate_spacings(
    v_prof: np.ndarray,
    h_prof: np.ndarray,
    min_s: int,
    max_s: int,
) -> list[float]:
    """Combine FFT autocorrelation and pairwise peak differences to propose square sizes `s`."""
    spacings: dict[int, float] = {}

    for prof in (v_prof, h_prof):
        arr = prof.astype(np.float64)
        arr = np.maximum(0.0, arr - np.median(arr))
        if arr.max() <= 1e-4:
            continue
        n = len(arr)
        fft_len = 1 << (2 * n - 1).bit_length()
        spec = np.fft.rfft(arr, n=fft_len)
        ac = np.fft.irfft(spec * np.conj(spec), n=fft_len)[:n]
        if ac[0] <= 1e-6:
            continue
        ac /= ac[0]
        hi = min(max_s + 1, n - 2)
        for s in range(min_s, hi):
            if ac[s] > ac[s - 1] and ac[s] >= ac[s + 1] and ac[s] > 0.07:
                boost = float(ac[s])
                if 2 * s < n:
                    boost += 0.6 * float(ac[2 * s])
                if 3 * s < n:
                    boost += 0.4 * float(ac[3 * s])
                spacings[s] = spacings.get(s, 0.0) + boost

    for prof in (v_prof, h_prof):
        thr = max(float(prof.max()) * 0.14, float(np.percentile(prof, 80)) * 1.4, 2.0)
        peaks = _extract_1d_peaks(prof, min_val=thr, min_dist=max(5, min_s // 2))
        if len(peaks) < 4:
            continue
        votes: dict[int, float] = {}
        for i in range(len(peaks)):
            for j in range(i + 1, min(len(peaks), i + 10)):
                diff = peaks[j] - peaks[i]
                for div in (1, 2):
                    s_est = int(round(diff / div))
                    if min_s <= s_est <= max_s:
                        w = 1.0 if div == 1 else 0.45
                        for b in (s_est - 1, s_est, s_est + 1):
                            if min_s <= b <= max_s:
                                votes[b] = votes.get(b, 0.0) + (w if b == s_est else w * 0.5)
        for s_bin, v in votes.items():
            spacings[s_bin] = spacings.get(s_bin, 0.0) + v * 0.25

    if not spacings:
        return []

    ranked = sorted(spacings.items(), key=lambda kv: kv[1], reverse=True)
    selected: list[float] = []
    for s_val, _ in ranked:
        if all(abs(s_val - existing) > max(1.8, s_val * 0.035) for existing in selected):
            selected.append(float(s_val))
            if len(selected) >= 12:
                break
    # At 4K a regular 160–168px board can span 6.3–6.6 search pixels
    # per square. Integer rounding can accumulate an entire file of drift.
    if min_s == 6 and (6.0 in selected or 7.0 in selected):
        selected.append(6.5)
    return selected


def _best_comb_positions(profile: np.ndarray, s: float, top_k: int = 3) -> list[tuple[float, float]]:
    """Find top starting offsets `start` maximizing a 7-line periodic comb (handles 0px-margin boards)."""
    n = len(profile)
    board_len = int(round(8.0 * s))
    if board_len > n + 2 or board_len < 48:
        return []

    p = profile.astype(np.float32, copy=False)
    smooth = p * 0.5
    smooth[1:] += 0.25 * p[:-1]
    smooth[:-1] += 0.25 * p[1:]

    # Allow tightly cropped / full-height boards (board_len == n -> max_start = 1, start = 0)
    max_start = max(1, n - board_len + 1)
    comb = np.zeros(max_start, dtype=np.float32)

    for k in range(1, 8):
        off = int(round(k * s))
        hi = min(n, off + max_start)
        length = hi - off
        if length > 0:
            comb[:length] += smooth[off:hi]
        mid_off = int(round((k - 0.5) * s))
        m_hi = min(n, mid_off + max_start)
        m_len = m_hi - mid_off
        if m_len > 0:
            comb[:m_len] -= 0.25 * smooth[mid_off:m_hi]

    results: list[tuple[float, float]] = []
    work = comb.copy()
    suppress_r = max(4, int(round(s * 1.4)))
    for _ in range(top_k):
        best_i = int(np.argmax(work))
        best_v = float(work[best_i])
        if best_v <= 0.0:
            break
        results.append((float(best_i), best_v))
        lo = max(0, best_i - suppress_r)
        hi = min(len(work), best_i + suppress_r + 1)
        work[lo:hi] = -1e9
    return results


def _overlap_fraction(
    rect_a: tuple[float, float, float, float],
    rect_b: tuple[float, float, float, float],
) -> float:
    """Return fraction of rect_a's area overlapped by rect_b."""
    ax0, ay0, aw, ah = rect_a
    bx0, by0, bw, bh = rect_b
    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    ix1 = min(ax0 + aw, bx0 + bw)
    iy1 = min(ay0 + ah, by0 + bh)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    return inter / max(1.0, aw * ah)


def _bounded_grid(
    img: np.ndarray, left: float, top: float, width: float, height: float
) -> tuple[float, float, float, float]:
    """Keep the fit's two-pixel tolerance inside the actual capture."""
    h, w = img.shape[:2]
    right, bottom = min(left + width, w), min(top + height, h)
    left, top = max(left, 0.0), max(top, 0.0)
    return left, top, right - left, bottom - top


def _continues_outside_board(
    img: np.ndarray, left: float, top: float, width: float, height: float, score: _GridScore
) -> bool:
    """Reject a crop of a larger checker pattern when a complete ninth strip matches."""
    h, w = img.shape[:2]
    xs = (left + (_IDX_8 + 0.5) * (width / 8)).astype(int)
    ys = (top + (_IDX_8 + 0.5) * (height / 8)).astype(int)
    expected = np.array([score.dark_bgr, score.light_bgr] * 4)
    for step, colors in ((-0.5, expected), (8.5, expected[::-1])):
        x, y = left + step * width / 8, top + step * height / 8
        if 0 <= x < w and np.all(np.abs(img[ys, int(x)] - colors) <= 3):
            return True
        if 0 <= y < h and np.all(np.abs(img[int(y), xs] - colors) <= 3):
            return True
    return False


class BoardDetector:
    """Fast, theme-agnostic, false-positive-resistant chessboard detector."""

    def __init__(self, min_board_px: int = 160) -> None:
        self.min_board_px = max(112, int(min_board_px))

    def detect(
        self,
        img_bgr: np.ndarray,
        offset_x: int = 0,
        offset_y: int = 0,
        monitor_index: int = 0,
        excluded_rects: Sequence[tuple[float, float, float, float]] = (),
    ) -> BoardDetection | None:
        """Detect the strongest 8x8 chessboard anywhere in `img_bgr`, ignoring `excluded_rects`."""
        h_full, w_full = img_bgr.shape[:2]
        if h_full < self.min_board_px or w_full < self.min_board_px:
            return None

        # Preserve generous resolution across 1080p, 1440p, 4K, and dual-monitor desktops
        min_dim = min(h_full, w_full)
        scale = 1.0
        if min_dim > 760:
            scale = 680.0 / min_dim
        if (w_full * scale) * (h_full * scale) > 1_900_000:
            scale = min(scale, float(np.sqrt(1_900_000.0 / (w_full * h_full))))

        if scale < 0.98:
            small = cv2.resize(
                img_bgr,
                (int(round(w_full * scale)), int(round(h_full * scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            scale = 1.0
            small = img_bgr

        hs, ws = small.shape[:2]
        # 1px forward gradients preserve full contrast on low-contrast dark themes (no 0.5x attenuation!)
        ev, eh = _compute_forward_gradients(small)

        pv = np.zeros_like(ev, dtype=np.float32)
        pv[:, 1:-1] = np.where(
            (ev[:, 1:-1] >= 5.0)
            & (ev[:, 1:-1] >= ev[:, :-2])
            & (ev[:, 1:-1] >= ev[:, 2:]),
            np.minimum(ev[:, 1:-1], 65.0),
            0.0,
        )
        ph = np.zeros_like(eh, dtype=np.float32)
        ph[1:-1, :] = np.where(
            (eh[1:-1, :] >= 5.0)
            & (eh[1:-1, :] >= eh[:-2, :])
            & (eh[1:-1, :] >= eh[2:, :]),
            np.minimum(eh[1:-1, :], 65.0),
            0.0,
        )

        # Zero out excluded app windows (e.g. MainWindow's MiniBoardWidget!) BEFORE line proposals
        local_excluded: list[tuple[float, float, float, float]] = []
        for ex_l, ex_t, ex_w, ex_h in excluded_rects:
            rel_l = ex_l - offset_x
            rel_t = ex_t - offset_y
            local_excluded.append((rel_l, rel_t, ex_w, ex_h))
            sx0 = max(0, int(math.floor((rel_l - 6) * scale)))
            sy0 = max(0, int(math.floor((rel_t - 6) * scale)))
            sx1 = min(ws, int(math.ceil((rel_l + ex_w + 6) * scale)))
            sy1 = min(hs, int(math.ceil((rel_t + ex_h + 6) * scale)))
            if sx1 > sx0 and sy1 > sy0:
                pv[sy0:sy1, sx0:sx1] = 0.0
                ph[sy0:sy1, sx0:sx1] = 0.0

        # Floor for tightly cropped fractional cells. A 160px board at 4K
        # can have only 6.3 pixels per cell in the search image.
        min_s = max(6, int((self.min_board_px / 8.0) * scale))
        max_s = min(int(min(hs, ws) / 8.0) + 1, int(round(max(hs, ws) / 8.0)))
        if max_s < min_s:
            return None

        run_len = max(5, min(11, int(round(min_s * 0.65))))
        v_persist = cv2.boxFilter((pv > 0).astype(np.float32), -1, (1, run_len))
        h_persist = cv2.boxFilter((ph > 0).astype(np.float32), -1, (run_len, 1))
        v_lines = np.where(v_persist >= 0.45, pv, 0.0)
        h_lines = np.where(h_persist >= 0.45, ph, 0.0)

        candidates: list[tuple[float, float, float, float]] = []

        def _search_window(wx0: int, wy0: int, wx1: int, wy1: int) -> None:
            sub_v = v_lines[wy0:wy1, wx0:wx1]
            sub_h = h_lines[wy0:wy1, wx0:wx1]
            sh_w, sw_w = sub_v.shape
            if min(sh_w, sw_w) < min_s * 8 - 2:
                return
            local_max_s = min(max_s, (min(sh_w, sw_w) + 2) // 8)
            if local_max_s < min_s:
                return

            v_prof = sub_v.sum(axis=0)
            h_prof = sub_h.sum(axis=1)
            spacings = _estimate_candidate_spacings(v_prof, h_prof, min_s, local_max_s)
            if not spacings:
                return

            # Precompute 1D prefix sums so every band profile query is O(H) / O(W) instead of O(H*W)!
            h_cs = np.empty((sh_w, sw_w + 1), dtype=np.float32)
            h_cs[:, 0] = 0.0
            np.cumsum(sub_h, axis=1, out=h_cs[:, 1:])

            v_cs = np.empty((sh_w + 1, sw_w), dtype=np.float32)
            v_cs[0, :] = 0.0
            np.cumsum(sub_v, axis=0, out=v_cs[1:, :])

            for s in spacings:
                b_len = int(round(8.0 * s))
                for x0_rel, vx_score in _best_comb_positions(v_prof, s, top_k=2):
                    bx0 = int(round(x0_rel))
                    bx1 = min(sw_w, bx0 + b_len)
                    if bx1 - bx0 < int(b_len * 0.88):
                        continue
                    h_band_prof = h_cs[:, bx1] - h_cs[:, bx0]
                    for y0_rel, hy_score in _best_comb_positions(h_band_prof, s, top_k=2):
                        candidates.append((wx0 + x0_rel, wy0 + y0_rel, 8.0 * s, vx_score + hy_score))

                for y0_rel, hy_score in _best_comb_positions(h_prof, s, top_k=2):
                    by0 = int(round(y0_rel))
                    by1 = min(sh_w, by0 + b_len)
                    if by1 - by0 < int(b_len * 0.88):
                        continue
                    v_band_prof = v_cs[by1, :] - v_cs[by0, :]
                    for x0_rel, vx_score in _best_comb_positions(v_band_prof, s, top_k=2):
                        candidates.append((wx0 + x0_rel, wy0 + y0_rel, 8.0 * s, vx_score + hy_score))

        _search_window(0, 0, ws, hs)

        if ws > hs * 1.45:
            mid = ws // 2
            pad = min(ws // 6, hs // 2)
            _search_window(0, 0, min(ws, mid + pad), hs)
            _search_window(max(0, mid - pad), 0, ws, hs)

        # Connected grid-intersection clusters (isolates small boards in busy desktop UIs)
        dil_k = np.ones((3, 3), dtype=np.uint8)
        inter = cv2.dilate((v_lines > 0).astype(np.uint8), dil_k) & cv2.dilate((h_lines > 0).astype(np.uint8), dil_k)
        if inter.any():
            close_sz = max(13, min(41, int(min(hs, ws) * 0.075)))
            if close_sz % 2 == 0:
                close_sz += 1
            blob_mask = cv2.morphologyEx(inter, cv2.MORPH_CLOSE, np.ones((close_sz, close_sz), dtype=np.uint8))
            num_labels, _, stats, _ = cv2.connectedComponentsWithStats(blob_mask, connectivity=8)
            blob_boxes = []
            for lbl in range(1, num_labels):
                bx, by, bw, bh, area = stats[lbl]
                if bw >= min_s * 5 and bh >= min_s * 5:
                    # Skip full-screen blobs already covered by the top-level full-frame search
                    if bw >= ws * 0.85 and bh >= hs * 0.85:
                        continue
                    blob_boxes.append((area, bx, by, bw, bh))
            blob_boxes.sort(reverse=True)
            for _, bx, by, bw, bh in blob_boxes[:3]:
                m = max(14, int(max(bw, bh) * 0.20))
                _search_window(max(0, bx - m), max(0, by - m), min(ws, bx + bw + m), min(hs, by + bh + m))

        if not candidates:
            return None

        small_blur = cv2.boxFilter(small, cv2.CV_32F, (3, 3), borderType=cv2.BORDER_REPLICATE)
        unique_cands: list[tuple[float, float, float]] = []
        seen_buckets: set[tuple[int, int, int]] = set()
        inv_scale = 1.0 / scale

        def _filter_candidates(budget: int) -> None:
            candidates.sort(key=lambda c: c[3], reverse=True)
            for cx, cy, csize, _ in candidates:
                fx = cx * inv_scale
                fy = cy * inv_scale
                fs = csize * inv_scale
                if fs < self.min_board_px * 0.90:
                    continue
                step = max(6.0, csize * 0.05)
                bucket = (int(cx // step), int(cy // step), int(csize // step))
                if bucket in seen_buckets:
                    continue
                seen_buckets.add(bucket)
                if _quick_downscaled_parity_ok(small_blur, cx, cy, csize) and all(
                    abs(fx - ux) > fs * 0.08 or abs(fy - uy) > fs * 0.08 or abs(fs - us) > fs * 0.08
                    for ux, uy, us in unique_cands
                ):
                    unique_cands.append((fx, fy, fs))
                budget -= 1
                if budget == 0 or len(unique_cands) >= 14:
                    break

        _filter_candidates(72)
        if not unique_cands and len(seen_buckets) >= 72:
            # A dense table can dominate both full-frame profiles. Isolate
            # the center once when every top proposal failed the parity test.
            candidates.clear()
            m = min(ws, hs) // 4
            _search_window(ws // 2 - m, hs // 2 - m, ws // 2 + m, hs // 2 + m)
            _filter_candidates(24)

        coarse_r = max(8, int(math.ceil(3.2 * inv_scale)))
        best_det: BoardDetection | None = None
        best_val = 0.0

        for fx, fy, fs in unique_cands:
            # A bright preview may be large enough to look dominant. Keep
            # checking larger proposals even after finding a confident match.
            if (
                best_det is not None
                and best_det.confidence >= 0.98
                and best_det.rect.width >= min(w_full, h_full) * 0.55
                and fs <= best_det.rect.width
            ):
                continue
            rl, rt, rw, rh, gscore = _best_shift_disambiguation(
                img_bgr, fx, fy, fs, fs, coarse_search_r=coarse_r
            )
            if not gscore.valid:
                continue
            rl, rt, rw, rh = _bounded_grid(img_bgr, rl, rt, rw, rh)
            if rw < self.min_board_px * 0.92 or rh < self.min_board_px * 0.92:
                continue
            # Reject any board overlapping excluded application windows (e.g. MainWindow!)
            if any(_overlap_fraction((rl, rt, rw, rh), ex) > 0.15 for ex in local_excluded):
                continue
            if _continues_outside_board(img_bgr, rl, rt, rw, rh, gscore):
                continue

            size_bonus = min(0.05, (rw / max(1.0, min(w_full, h_full))) * 0.05)
            rank_val = gscore.score + size_bonus
            if rank_val > best_val:
                best_val = rank_val
                lb = gscore.light_bgr
                db = gscore.dark_bgr
                best_det = BoardDetection(
                    rect=BoardRect(
                        left=rl + offset_x,
                        top=rt + offset_y,
                        width=rw,
                        height=rh,
                        monitor_index=monitor_index,
                    ),
                    confidence=min(1.0, gscore.score),
                    light_rgb=(int(round(lb[2])), int(round(lb[1])), int(round(lb[0]))),
                    dark_rgb=(int(round(db[2])), int(round(db[1])), int(round(db[0]))),
                    source="auto",
                )

        if best_det is not None and best_det.confidence >= 0.58:
            return best_det
        return None

    def verify_locked_board(
        self,
        crop_bgr: np.ndarray,
        expected_rect: BoardRect,
        pad_x: int = 0,
        pad_y: int = 0,
        source: DetectionSource = "locked",
    ) -> BoardDetection | None:
        """Fast verification & micro-refinement of a previously locked board crop."""
        local_l = float(pad_x)
        local_t = float(pad_y)
        bw = expected_rect.width
        bh = expected_rect.height
        if not all(map(math.isfinite, (expected_rect.left, expected_rect.top, local_l, local_t, bw, bh))):
            return None

        sc = _score_candidate_grid(crop_bgr, local_l, local_t, bw, bh, strict=False)
        if not sc.valid:
            rl, rt, rw, rh = _refine_grid_subpixel(crop_bgr, local_l, local_t, bw, bh, search_radius=8)
            sc = _score_candidate_grid(crop_bgr, rl, rt, rw, rh, strict=False)
            if not sc.valid or sc.score < 0.48:
                return None
            local_l, local_t, bw, bh = rl, rt, rw, rh
        else:
            rl, rt, rw, rh = _refine_grid_subpixel(crop_bgr, local_l, local_t, bw, bh, search_radius=6)
            if (
                abs(rl - local_l) <= 4.0
                and abs(rt - local_t) <= 4.0
                and abs(rw - bw) <= 4.0
                and abs(rh - bh) <= 4.0
            ):
                rsc = _score_candidate_grid(crop_bgr, rl, rt, rw, rh, strict=False)
                if rsc.valid and rsc.score >= sc.score - 0.02:
                    local_l, local_t, bw, bh, sc = rl, rt, rw, rh, rsc

        if sc.score < 0.48:
            return None

        local_l, local_t, bw, bh = _bounded_grid(crop_bgr, local_l, local_t, bw, bh)
        new_left = expected_rect.left + (local_l - pad_x)
        new_top = expected_rect.top + (local_t - pad_y)
        lb = sc.light_bgr
        db = sc.dark_bgr
        return BoardDetection(
            rect=BoardRect(
                left=new_left,
                top=new_top,
                width=bw,
                height=bh,
                monitor_index=expected_rect.monitor_index,
            ),
            confidence=min(1.0, sc.score),
            light_rgb=(int(round(lb[2])), int(round(lb[1])), int(round(lb[0]))),
            dark_rgb=(int(round(db[2])), int(round(db[1])), int(round(db[0]))),
            source=source,
        )

    def detect_in_manual_region(
        self,
        region_bgr: np.ndarray,
        region_left: int,
        region_top: int,
        monitor_index: int = 0,
    ) -> BoardDetection:
        """Auto-snap to the exact 8x8 grid inside a user-selected region, falling back cleanly."""
        h, w = region_bgr.shape[:2]

        snapped = self.detect(region_bgr, offset_x=region_left, offset_y=region_top, monitor_index=monitor_index)
        if snapped is not None and snapped.rect.width >= min(w, h) * 0.55:
            return BoardDetection(
                rect=snapped.rect,
                confidence=snapped.confidence,
                light_rgb=snapped.light_rgb,
                dark_rgb=snapped.dark_rgb,
                source="manual",
            )

        side = float(min(w, h))
        dx = (w - side) * 0.5
        dy = (h - side) * 0.5
        rl, rt, rw, rh, sc = _best_shift_disambiguation(region_bgr, dx, dy, side, side, coarse_search_r=10)
        if sc.valid:
            rl, rt, rw, rh = _bounded_grid(region_bgr, rl, rt, rw, rh)
            lb, db = sc.light_bgr, sc.dark_bgr
            return BoardDetection(
                rect=BoardRect(
                    left=region_left + rl,
                    top=region_top + rt,
                    width=rw,
                    height=rh,
                    monitor_index=monitor_index,
                ),
                confidence=min(1.0, sc.score),
                light_rgb=(int(round(lb[2])), int(round(lb[1])), int(round(lb[0]))),
                dark_rgb=(int(round(db[2])), int(round(db[1])), int(round(db[0]))),
                source="manual",
            )

        bg = _sample_square_backgrounds(region_bgr, 0.0, 0.0, float(w), float(h))
        if bg is not None:
            rr, cc = np.indices((8, 8))
            cl = np.median(bg[(rr + cc) % 2 == 0], axis=0)
            cd = np.median(bg[(rr + cc) % 2 == 1], axis=0)
            light_rgb = (int(round(cl[2])), int(round(cl[1])), int(round(cl[0])))
            dark_rgb = (int(round(cd[2])), int(round(cd[1])), int(round(cd[0])))
        else:
            light_rgb = (238, 238, 210)
            dark_rgb = (118, 150, 86)

        return BoardDetection(
            rect=BoardRect(
                left=float(region_left),
                top=float(region_top),
                width=float(w),
                height=float(h),
                monitor_index=monitor_index,
            ),
            confidence=0.65,
            light_rgb=light_rgb,
            dark_rgb=dark_rgb,
            source="manual",
        )
