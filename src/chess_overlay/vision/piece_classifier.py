"""Fast ONNX Runtime chess piece classifier (64 squares batched in ~22ms on CPU)
with tile-invariant starting-position template calibration for exotic custom piece themes."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import replace
import json
import time
from collections.abc import Sequence
from pathlib import Path

from .. import ensure_windows_dll_paths

ensure_windows_dll_paths()

import cv2
import numpy as np
import onnxruntime as ort

from ..models import PieceClassification

CLASSES: tuple[str, ...] = (".", "P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k")
_DESCRIPTOR_SIZE = 26 * 26 * 3 + 16

STARTING_GRID_WHITE_BOTTOM: tuple[tuple[str, ...], ...] = (
    ("r", "n", "b", "q", "k", "b", "n", "r"),
    ("p", "p", "p", "p", "p", "p", "p", "p"),
    (".", ".", ".", ".", ".", ".", ".", "."),
    (".", ".", ".", ".", ".", ".", ".", "."),
    (".", ".", ".", ".", ".", ".", ".", "."),
    (".", ".", ".", ".", ".", ".", ".", "."),
    ("P", "P", "P", "P", "P", "P", "P", "P"),
    ("R", "N", "B", "Q", "K", "B", "N", "R"),
)

STARTING_GRID_BLACK_BOTTOM: tuple[tuple[str, ...], ...] = tuple(
    tuple(reversed(row)) for row in reversed(STARTING_GRID_WHITE_BOTTOM)
)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def _board_shape(board_bgr: np.ndarray, input_size: int) -> tuple[int, int]:
    if (
        not isinstance(board_bgr, np.ndarray)
        or board_bgr.ndim != 3
        or board_bgr.shape[2] != 3
        or board_bgr.dtype != np.uint8
    ):
        raise ValueError("Board crop must be a BGR uint8 array with three channels")
    if not isinstance(input_size, (int, np.integer)) or isinstance(input_size, bool) or input_size < 1:
        raise ValueError("Square input size must be a positive integer")
    h, w = board_bgr.shape[:2]
    if h < 64 or w < 64:
        raise ValueError(f"Board crop too small: {w}x{h}")
    return h, w


def _tile_interpolation(short_side: float, input_size: int) -> int:
    if short_side >= input_size:
        return cv2.INTER_AREA
    # Preserve fine crown and rook details on very small boards. Near the
    # model's native resolution, cubic sharpening can reduce confidence.
    return cv2.INTER_CUBIC if short_side < 0.75 * input_size else cv2.INTER_LINEAR


def extract_64_squares_rgb(board_bgr: np.ndarray, input_size: int = 48) -> np.ndarray:
    """Slice an 8x8 board crop (BGR uint8) into a (64, input_size, input_size, 3) RGB uint8 array."""
    h, w = _board_shape(board_bgr, input_size)

    # Integer cell boundaries align with every eighth of the area-resized board.
    # Upsampling and fractional cells keep independent tiles to prevent edge bleed.
    side = int(input_size) * 8
    if h % 8 == 0 and w % 8 == 0 and min(h, w) >= side:
        resized = cv2.resize(board_bgr, (side, side), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        return rgb.reshape(8, input_size, 8, input_size, 3).transpose(0, 2, 1, 3, 4).reshape(
            64, input_size, input_size, 3
        )

    board_rgb = cv2.cvtColor(board_bgr, cv2.COLOR_BGR2RGB)
    sw = w / 8.0
    sh = h / 8.0
    interp = _tile_interpolation(min(sw, sh), input_size)

    squares = np.empty((64, input_size, input_size, 3), dtype=np.uint8)
    idx = 0
    for r in range(8):
        y0 = int(round(r * sh))
        y1 = int(round((r + 1) * sh))
        y1 = max(y0 + 1, min(h, y1))
        for c in range(8):
            x0 = int(round(c * sw))
            x1 = int(round((c + 1) * sw))
            x1 = max(x0 + 1, min(w, x1))
            patch = board_rgb[y0:y1, x0:x1]
            squares[idx] = cv2.resize(patch, (input_size, input_size), interpolation=interp)
            idx += 1
    return squares


def _square_foreground_energy(square_rgb: np.ndarray) -> tuple[float, float]:
    """Return (foreground_energy, foreground_mean_luma) relative to the tile border color."""
    small = cv2.resize(square_rgb, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    inner = small[4:28, 4:28, :]
    border = np.concatenate(
        [
            small[:3, :, :].reshape(-1, 3),
            small[-3:, :, :].reshape(-1, 3),
            small[:, :3, :].reshape(-1, 3),
            small[:, -3:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_col = np.median(border, axis=0).reshape(1, 1, 3)
    fg_dist = np.linalg.norm(inner - bg_col, axis=2)
    fg_mask = fg_dist > 22.0
    energy = float(fg_mask.mean())
    if fg_mask.any():
        fg_rgb = inner[fg_mask]
        luma = float((0.299 * fg_rgb[:, 0] + 0.587 * fg_rgb[:, 1] + 0.114 * fg_rgb[:, 2]).mean())
    else:
        luma = 128.0
    return energy, luma


def _compute_patch_descriptor(square_rgb: np.ndarray) -> np.ndarray:
    """Tile-color-invariant descriptor combining silhouette mask, gradient shape, foreground color,
    and an explicit empty-square indicator channel (never collapses to zero on flat empty tiles!)."""
    small = cv2.resize(square_rgb, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    inner = small[3:29, 3:29, :]  # 26x26
    border = np.concatenate(
        [
            small[:3, :, :].reshape(-1, 3),
            small[-3:, :, :].reshape(-1, 3),
            small[:, :3, :].reshape(-1, 3),
            small[:, -3:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_col = np.median(border, axis=0).reshape(1, 1, 3)

    # 1. Unsigned distance from tile background -> silhouette invariant across light & dark tiles!
    fg_dist = np.linalg.norm(inner - bg_col, axis=2) / 180.0
    fg_mask = fg_dist > 0.14

    # 2. Pure Sobel edge magnitude of interior (tile-color invariant shape!)
    gray = cv2.cvtColor(inner.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy) / 300.0

    # 3. Foreground absolute luminance (separates White vs Black pieces regardless of tile color!)
    fg_luma_map = np.where(fg_mask, (gray - 128.0) / 128.0, 0.0)

    # 4. Explicit occupancy / empty-square indicator (dimension = 16 for clear separation)
    occ = float(fg_mask.mean())
    if occ < 0.04 and float(mag.mean()) < 0.04:
        # Clean canonical empty-square unit descriptor
        vec = np.zeros(_DESCRIPTOR_SIZE, dtype=np.float32)
        vec[-16:] = 1.0 / np.sqrt(16.0)
        return vec

    empty_pad = np.full(16, max(0.0, 0.06 - occ) * 5.0, dtype=np.float32)
    vec = np.concatenate(
        [
            fg_dist.reshape(-1) * 1.1,
            mag.reshape(-1) * 1.2,
            fg_luma_map.reshape(-1) * 1.3,
            empty_pad,
        ]
    ).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / max(norm, 1e-6)


def extract_selected_squares_rgb(
    board_bgr: np.ndarray,
    indices: Sequence[int],
    input_size: int = 48,
) -> np.ndarray:
    """Slice ONLY the specified flat square indices (0..63) into (K, input_size, input_size, 3) RGB."""
    h, w = _board_shape(board_bgr, input_size)

    k = len(indices)
    if k == 0:
        return np.empty((0, input_size, input_size, 3), dtype=np.uint8)

    sw = w / 8.0
    sh = h / 8.0
    interp = _tile_interpolation(min(sw, sh), input_size)

    squares = np.empty((k, input_size, input_size, 3), dtype=np.uint8)
    for out_i, flat_idx in enumerate(indices):
        if not 0 <= flat_idx < 64:
            raise ValueError(f"Square index out of bounds: {flat_idx}")
        r, c = divmod(int(flat_idx), 8)
        y0 = int(round(r * sh))
        y1 = max(y0 + 1, min(h, int(round((r + 1) * sh))))
        x0 = int(round(c * sw))
        x1 = max(x0 + 1, min(w, int(round((c + 1) * sw))))
        patch_rgb = cv2.cvtColor(board_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
        squares[out_i] = cv2.resize(patch_rgb, (input_size, input_size), interpolation=interp)
    return squares


class PieceClassifier:
    """Batched ONNX CNN piece classifier supporting both full-64 and ~5-10ms incremental dirty-square runs."""

    _output_order: list[int] | None = None

    def __init__(self, model_path: str | Path, num_threads: int = 2) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Piece classifier ONNX model not found at {self.model_path}. "
                "Run scripts/train_piece_model.py to generate it."
            )

        meta_path = self.model_path.parent / "model_meta.json"
        self.input_size = 48
        self.classes: tuple[str, ...] = CLASSES
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                size = meta.get("input_size")
                if isinstance(size, int) and size >= 8:
                    self.input_size = size
                labels = meta.get("classes")
                if isinstance(labels, list) and len(labels) == len(CLASSES) and all(c in labels for c in CLASSES):
                    # State tracking consumes probability columns in CLASSES order.
                    if tuple(labels) != CLASSES:
                        self._output_order = [labels.index(c) for c in CLASSES]
            except Exception:
                pass
        self._class_to_idx: dict[str, int] = {c: i for i, c in enumerate(self.classes)}

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, min(4, num_threads))
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # Disable ONNX thread-pool busy-spinning so idle CPU drops to ~0% between moves!
        try:
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
        except Exception:
            pass

        self._session = ort.InferenceSession(
            str(self.model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        # Cache model outputs only. Calibration can change between scans.
        self._last_full: tuple[np.ndarray, PieceClassification] | None = None
        self._logits: OrderedDict[bytes, np.ndarray] = OrderedDict()
        inputs, outputs = self._session.get_inputs(), self._session.get_outputs()
        if not inputs or not outputs:
            raise ValueError("Piece classifier model needs both an input and an output")
        self._input_name = inputs[0].name
        self._output_name = outputs[0].name
        shape = getattr(inputs[0], "shape", None)
        if shape and len(shape) == 4 and isinstance(shape[2], int) and shape[2] == shape[3]:
            # A fixed model shape takes precedence over stale sidecar metadata.
            self.input_size = shape[2]

        self._calib_templates: dict[int, list[np.ndarray]] | None = None
        self.use_calibration: bool = False

    @property
    def is_calibrated(self) -> bool:
        return self._calib_templates is not None

    def clear_calibration(self, save_path: Path | None = None) -> None:
        self._calib_templates = None
        self.use_calibration = False
        if save_path is not None and save_path.exists():
            try:
                save_path.unlink()
            except OSError:
                pass

    def save_calibration(self, path: Path) -> None:
        if self._calib_templates is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {
            f"cls_{cls_idx}": np.stack(protos, axis=0)
            for cls_idx, protos in self._calib_templates.items()
            if protos
        }
        np.savez_compressed(str(path), **arrays)

    def _sanitize_templates(self, templates: dict[int, list[np.ndarray]]) -> dict[int, list[np.ndarray]]:
        """Drop corrupted empty-square or extreme outlier prototypes from piece classes."""
        empty_idx = self._class_to_idx.get(".", 0)
        cleaned: dict[int, list[np.ndarray]] = {}
        for cls_idx, protos in templates.items():
            if not protos:
                cleaned[cls_idx] = []
                continue
            if cls_idx == empty_idx:
                cleaned[cls_idx] = list(protos)
                continue
            # A genuine piece prototype never has the empty_pad tail (>=0.60 norm means empty square!)
            non_empty = [p for p in protos if float(np.linalg.norm(p[-16:])) < 0.60]
            # On multi-prototype classes (e.g. 8 pawns), drop any occluded/moved outlier
            if len(non_empty) >= 3:
                kept = [
                    p
                    for i, p in enumerate(non_empty)
                    if max(float(np.dot(p, non_empty[j])) for j in range(len(non_empty)) if j != i) >= 0.50
                ]
                if kept:
                    non_empty = kept
            cleaned[cls_idx] = non_empty
        return cleaned

    def load_calibration(self, path: Path) -> bool:
        if not path.exists():
            return False
        try:
            with np.load(str(path)) as data:
                templates: dict[int, list[np.ndarray]] = {i: [] for i in range(len(self.classes))}
                for i in range(len(self.classes)):
                    key = f"cls_{i}"
                    if key in data:
                        arr = data[key]
                        # Descriptors are unit vectors from at most one starting
                        # board. Reject incompatible files before cosine matching.
                        if (
                            arr.ndim != 2
                            or arr.shape[1] != _DESCRIPTOR_SIZE
                            or arr.shape[0] > 64
                            or arr.dtype.kind != "f"
                            or not np.all(np.abs(arr) <= 1.0)
                            or not np.allclose(np.linalg.norm(arr, axis=1), 1.0, atol=1e-3)
                        ):
                            return False
                        templates[i] = list(arr.astype(np.float32, copy=False))
            templates = self._sanitize_templates(templates)
            if all(templates.values()):
                self._calib_templates = templates
                return True
        except Exception:
            pass
        return False

    def calibrate_from_starting_board(
        self,
        board_bgr: np.ndarray,
        white_at_bottom: bool | None = None,
    ) -> bool:
        """Capture tile-invariant piece prototypes from a standard starting chess position.

        Validates that ALL 32 squares on ranks 1-2 & 7-8 are occupied while ranks 3-6 are empty,
        and auto-detects `white_at_bottom` from foreground luminance if omitted.
        Returns the resolved `white_at_bottom` boolean.
        """
        squares = extract_64_squares_rgb(board_bgr, input_size=self.input_size)

        # Verify starting-board occupancy pattern (both row averages AND per-square checks so a
        # board with 1-2 moves already played like 1. e4 c5 can never corrupt piece prototypes!)
        energies = np.zeros((8, 8), dtype=np.float32)
        lumas = np.zeros((8, 8), dtype=np.float32)
        for r in range(8):
            for c in range(8):
                e, lum = _square_foreground_energy(squares[r * 8 + c])
                energies[r, c] = e
                lumas[r, c] = lum

        occ_patch = energies[[0, 1, 6, 7], :]
        empty_patch = energies[[2, 3, 4, 5], :]
        occ_rows = float(occ_patch.mean())
        empty_rows = float(empty_patch.mean())
        min_occ_sq = float(occ_patch.min())
        max_empty_sq = float(empty_patch.max())
        if (
            occ_rows < 0.08
            or empty_rows > occ_rows * 0.55
            or min_occ_sq < max(0.032, occ_rows * 0.20)
            or max_empty_sq >= min_occ_sq
            or max_empty_sq > max(0.085, occ_rows * 0.65)
        ):
            raise ValueError(
                "Current board does not look like an unplayed starting position "
                "(all 32 pieces must be on ranks 1-2 & 7-8 and ranks 3-6 empty)."
            )

        if white_at_bottom is None:
            top_luma = float(lumas[[0, 1], :].mean())
            bot_luma = float(lumas[[6, 7], :].mean())
            white_at_bottom = bot_luma >= top_luma

        ref_grid = STARTING_GRID_WHITE_BOTTOM if white_at_bottom else STARTING_GRID_BLACK_BOTTOM
        templates: dict[int, list[np.ndarray]] = {i: [] for i in range(len(self.classes))}
        for r in range(8):
            for c in range(8):
                cls_idx = self._class_to_idx[ref_grid[r][c]]
                desc = _compute_patch_descriptor(squares[r * 8 + c])
                templates[cls_idx].append(desc)

        templates = self._sanitize_templates(templates)
        if not all(templates.values()):
            raise ValueError("Cannot distinguish every starting piece from its tile. Try a higher-contrast board.")

        # Occupancy alone cannot spot transposed kings and queens. Require
        # strong agreement on both swapped pieces to allow unfamiliar themes.
        royal_probs = self._predict(squares[[3, 4, 59, 60]]).reshape(2, 2, -1)
        for pair, row in zip(royal_probs, (0, 7), strict=True):
            left, right = (self._class_to_idx[ref_grid[row][c]] for c in (3, 4))
            if pair[0, right] >= 0.85 and pair[1, left] >= 0.85:
                raise ValueError("The king and queen appear reversed. Use the standard starting position.")
        self._calib_templates = templates
        self.use_calibration = True
        return white_at_bottom

    def _predict(self, squares: np.ndarray) -> np.ndarray:
        # Exact pixel keys avoid stale results after highlights, motion or theme changes.
        keys = [patch.tobytes() for patch in squares]
        missing = {}
        found = {}
        for i, key in enumerate(keys):
            if key in self._logits:
                found[key] = self._logits[key]
                self._logits.move_to_end(key)
            else:
                missing[key] = i
        if missing:
            batch = np.ascontiguousarray(
                squares[list(missing.values())].transpose(0, 3, 1, 2), dtype=np.float32
            )
            batch *= 1.0 / 127.5
            batch -= 1.0
            (rows,) = self._session.run([self._output_name], {self._input_name: batch})
            # Validate the complete batch before committing any rows to the cache.
            if (
                not isinstance(rows, np.ndarray)
                or rows.shape != (len(missing), len(self.classes))
                or rows.dtype.kind != "f"
                or not np.isfinite(rows).all()
            ):
                raise ValueError("Expected one finite ONNX logit per square and piece class")
            if self._output_order is not None:
                rows = rows[:, self._output_order]
            for key, row in zip(missing, rows, strict=True):
                self._logits[key] = found[key] = row.copy()
            while len(self._logits) > 256:
                self._logits.popitem(last=False)
        return _softmax(np.stack([found[k] for k in keys]))

    def _run_squares_inference(
        self,
        squares_u8: np.ndarray,
        prev: PieceClassification | None = None,
        dirty_indices: Sequence[int] = (),
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run batched ONNX + optional calibration fusion on (N, H, W, 3) RGB squares."""
        n = squares_u8.shape[0]
        probs = self._predict(squares_u8)

        if self.use_calibration and self._calib_templates is not None:
            empty_idx = self._class_to_idx.get(".", 0)
            fused = probs.copy()
            for idx in range(n):
                top_idx = int(np.argmax(probs[idx]))
                top_p = float(probs[idx, top_idx])
                # Never let starting-board piece templates override a CNN-empty square
                if top_idx == empty_idx and top_p >= np.float32(0.48):
                    continue
                desc = _compute_patch_descriptor(squares_u8[idx])
                sims = np.full(len(self.classes), -1.0, dtype=np.float32)
                for cls_idx, protos in self._calib_templates.items():
                    if protos:
                        sims[cls_idx] = max(float(np.dot(desc, p)) for p in protos)
                sim_max = float(sims.max())
                if sim_max < 0.50:
                    continue
                # If ONNX is highly confident (>=0.85), still apply calibration when this square
                # strongly & unambiguously matches the calibrated piece set (sim>=0.84, margin>=0.06,
                # rescuing confident-but-wrong OOD custom themes like Roblox while ignoring stale
                # calibrations from a different piece set!).
                if top_p >= 0.85:
                    s_sorted = np.sort(sims)
                    margin = float(s_sorted[-1] - s_sorted[-2]) if len(s_sorted) >= 2 else 1.0
                    if sim_max < 0.84 or margin < 0.06:
                        continue
                calib_p = _softmax((sims * 14.0).reshape(1, -1))[0]
                fused[idx] = 0.28 * probs[idx] + 0.72 * calib_p
            probs = fused

        pred_indices = np.argmax(probs, axis=1)
        pred_confs = probs[np.arange(n), pred_indices]
        # Recheck an uncertain crowned king across shifted crops. Never change
        # the predicted piece or accept a single favorable view.
        for i in np.flatnonzero(pred_confs < 0.55):
            k = pred_indices[i]
            if self.classes[k] not in ("k", "K"):
                continue
            n = self.input_size
            large = cv2.resize(squares_u8[i], (n + 8, n + 8))
            views = self._predict(np.stack([large[y:y+n, x:x+n] for y in (5, 6) for x in (3, 4, 5)]))
            avg = views.mean(axis=0)
            if (views.argmax(axis=1) == k).all() and avg[k] >= 0.55:
                probs[i], pred_confs[i] = avg, avg[k]

        # A tall crown can resemble a queen at the model's native scale.
        # Require one ambiguous candidate across the board, including unchanged
        # squares in an incremental scan, and independent zoom confirmation.
        # Most incremental batches have no queens. Skip both array scans then.
        predicted = pred_indices.tolist()
        for king, queen in (("k", "q"), ("K", "Q")):
            k, q = self._class_to_idx[king], self._class_to_idx[queen]
            if k in predicted or q not in predicted:
                continue
            candidates = np.flatnonzero((pred_indices == q) & (probs[:, k] >= 0.025))
            if len(candidates) != 1:
                continue
            if prev is not None and any(
                r * 8 + c not in dirty_indices
                and (
                    piece == king
                    or (piece == queen and (prev.class_probs is None or prev.class_probs[r, c, k] >= 0.025))
                )
                for r, row in enumerate(prev.grid)
                for c, piece in enumerate(row)
            ):
                continue
            i = candidates[0]
            size = self.input_size
            zoom = cv2.resize(squares_u8[i], (size + 4, size + 4))[2:-2, 2:-2]
            second = self._predict(zoom[None])[0]
            if second[k] <= 0.5:
                # Fractional square boundaries shift fine crown details. Require
                # agreement across two horizontally offset views before repair.
                large = cv2.resize(squares_u8[i], (size + 6, size + 6))
                views = self._predict(np.stack([large[:size, x:x+size] for x in (1, 2, 4, 5)]))
                if np.count_nonzero(views[:, k] > 0.55) < 2:
                    continue
                second = views.mean(axis=0)
            if second[k] > 0.5:
                probs[i] = second
                pred_indices[i], pred_confs[i] = k, second[k]

        return pred_indices, pred_confs, probs.astype(np.float32, copy=False)

    def _check_crown(self, squares, indices, predictions, confidence, probs, grid):
        # A decorative king can extend into the lower third of the tile above.
        # Only recheck uncertain tiles with a completely plain upper interior.
        size = self.input_size
        empty = self._class_to_idx["."]
        for j in np.flatnonzero(confidence < 0.70):
            row, col = divmod(indices[j], 8)
            if row >= 7 or grid[row+1][col] not in ("k", "K"):
                continue
            patch = squares[j]
            cut = size * 5 // 8
            interior = patch[2:cut, size // 8:-(size // 8)]
            if max(cv2.meanStdDev(interior)[1].flat) > 3.0:
                continue
            clean = patch.copy()
            clean[cut:] = patch[cut-1]
            check = self._predict(clean[None])[0]
            if check[empty] >= 0.90:
                predictions[j], confidence[j], probs[j] = empty, check[empty], check

    def classify_dirty_squares(
        self,
        board_bgr: np.ndarray,
        prev: PieceClassification,
        dirty_indices: Sequence[int],
    ) -> PieceClassification:
        """Ultra-fast incremental classification (~5ms for 2 squares!) updating only changed cells."""
        unique_dirty = sorted({int(i) for i in dirty_indices if 0 <= int(i) < 64})
        if not unique_dirty:
            return replace(
                prev,
                inference_ms=0.0,
                class_probs=prev.class_probs.copy() if prev.class_probs is not None else None,
            )
        if len(unique_dirty) > 14:
            return self.classify_board(board_bgr)

        t0 = time.perf_counter()
        while True:
            squares_u8 = extract_selected_squares_rgb(board_bgr, unique_dirty, input_size=self.input_size)
            pred_indices, pred_confs, dirty_probs = self._run_squares_inference(squares_u8, prev, unique_dirty)
            grid_mut = [list(row) for row in prev.grid]
            recheck_above = []
            for k, idx in enumerate(unique_dirty):
                r, c = divmod(idx, 8)
                piece = self.classes[int(pred_indices[k])]
                was_king = grid_mut[r][c] in ("k", "K")
                grid_mut[r][c] = piece
                # Crown suppression depends on the king below, even when none of
                # the upper tile's pixels changed. Revisit it on arrival or departure.
                if r and idx - 8 not in unique_dirty and was_king != (piece in ("k", "K")):
                    if was_king or prev.confidences[r - 1][c] < 0.70:
                        recheck_above.append(idx - 8)
            if not recheck_above:
                break
            unique_dirty.extend(recheck_above)
        self._check_crown(squares_u8, unique_dirty, pred_indices, pred_confs, dirty_probs, grid_mut)
        conf_mut = [list(row) for row in prev.confidences]
        probs_mut = prev.class_probs.copy() if prev.class_probs is not None else None
        for k, flat_idx in enumerate(unique_dirty):
            r, c = divmod(flat_idx, 8)
            grid_mut[r][c] = self.classes[int(pred_indices[k])]
            conf_mut[r][c] = float(pred_confs[k])
            if probs_mut is not None:
                probs_mut[r, c] = dirty_probs[k]

        flat_confs = [v for row in conf_mut for v in row]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return PieceClassification(
            grid=tuple(tuple(row) for row in grid_mut),
            confidences=tuple(tuple(row) for row in conf_mut),
            mean_confidence=float(sum(flat_confs) / 64.0),
            min_confidence=float(min(flat_confs)),
            inference_ms=elapsed_ms,
            class_probs=probs_mut,
        )

    def classify_board(self, board_bgr: np.ndarray) -> PieceClassification:
        """Classify all 64 squares of a detected chessboard crop in one batched ONNX pass."""
        t0 = time.perf_counter()
        _board_shape(board_bgr, self.input_size)
        # Reuse only byte-identical frames. Calibrated predictions can change
        # without pixel changes, so they bypass the complete-frame cache.
        cacheable = not self.use_calibration and board_bgr.nbytes <= 8 * 1024**2
        if cacheable and self._last_full is not None and self._logits:
            pixels, cached = self._last_full
            if pixels.shape == board_bgr.shape and cv2.norm(pixels, board_bgr, cv2.NORM_INF) == 0:
                return replace(cached, inference_ms=(time.perf_counter()-t0)*1000,
                               class_probs=cached.class_probs.copy())
        squares_u8 = extract_64_squares_rgb(board_bgr, input_size=self.input_size)
        pred_indices, pred_confs, all_probs = self._run_squares_inference(squares_u8)

        if pred_confs.min() < 0.70:
            labels = np.asarray(self.classes)[pred_indices].reshape(8, 8)
            self._check_crown(squares_u8, range(64), pred_indices, pred_confs, all_probs, labels)
        grid_rows: list[tuple[str, ...]] = []
        conf_rows: list[tuple[float, ...]] = []
        for r in range(8):
            row_chars = tuple(self.classes[int(pred_indices[r * 8 + c])] for c in range(8))
            row_confs = tuple(float(pred_confs[r * 8 + c]) for c in range(8))
            grid_rows.append(row_chars)
            conf_rows.append(row_confs)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        result = PieceClassification(
            grid=tuple(grid_rows),
            confidences=tuple(conf_rows),
            mean_confidence=float(pred_confs.mean()),
            min_confidence=float(pred_confs.min()),
            inference_ms=elapsed_ms,
            class_probs=all_probs.reshape(8, 8, len(self.classes)),
        )
        if cacheable:
            self._last_full = (board_bgr.copy(), replace(result, class_probs=result.class_probs.copy()))
        return result
