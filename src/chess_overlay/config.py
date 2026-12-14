"""Persistent application configuration with speed presets, strict coercion, and shared UI limits."""

from __future__ import annotations

import json
import math
import os
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from .models import ArrowStyle, OrientationMode, TurnMode

SpeedPreset = Literal["bullet", "blitz", "deep", "custom"]

# Shared validation & UI control bounds
OPACITY_MIN, OPACITY_MAX = 0.25, 1.0
ARROWS_MIN, ARROWS_MAX = 1, 3
DEPTH_MIN, DEPTH_MAX = 6, 24
MOVETIME_MIN, MOVETIME_MAX = 50, 5000
MULTIPV_MIN, MULTIPV_MAX = 1, 3
THREADS_MIN = 1
THREADS_MAX = max(1, os.cpu_count() or 4)
HASH_MIN, HASH_MAX = 16, 1024
SCAN_INTERVAL_MIN, SCAN_INTERVAL_MAX = 16, 1000
STABILITY_MIN, STABILITY_MAX = 1, 4
MIN_CONF_MIN, MIN_CONF_MAX = 0.10, 0.95

# Qt and Win32 use signed 32-bit coordinates. Leave room for offsets and
# additions like x + width when validating saved window and region geometry.
_COORD_LIMIT = (1 << 30) - 1
_CONFIG_IO_LOCK = threading.Lock()

SPEED_PRESETS: dict[str, dict[str, Any]] = {
    "bullet": {
        "scan_interval_ms": 16,
        "stability_frames": 1,
        "depth": 12,
        "movetime_ms": 140,
        "use_movetime": True,
        "multipv": 1,
    },
    "blitz": {
        "scan_interval_ms": 16,
        "stability_frames": 1,
        "depth": 15,
        "movetime_ms": 300,
        "use_movetime": True,
        "multipv": 2,
    },
    "deep": {
        "scan_interval_ms": 16,
        "stability_frames": 1,
        "depth": 18,
        "movetime_ms": 1500,
        "use_movetime": False,
        "multipv": 3,
    },
}


def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def _is_engine_file(path: str | Path) -> bool:
    # An inaccessible engine must not prevent loading unrelated preferences.
    try:
        return Path(path).is_file()
    except (OSError, ValueError):
        return False


def get_default_stockfish_path() -> str:
    candidate = get_project_root() / "assets" / "engine" / "stockfish.exe"
    return str(candidate) if _is_engine_file(candidate) else ""


def get_default_model_path() -> str:
    candidate = get_project_root() / "assets" / "models" / "piece_classifier.onnx"
    return str(candidate)


def get_default_calibration_path() -> Path:
    return get_project_root() / "assets" / "models" / "user_calibration.npz"


def get_default_pieces_dir() -> Path:
    return get_project_root() / "assets" / "pieces"


def get_default_config_path() -> Path:
    return get_project_root() / "config.json"


def _config_io[T](operation: Callable[[], T]) -> T:
    # Windows can deny both open and replace while another instance holds
    # the file. Serialize local access and bound retries on the UI thread.
    deadline = time.perf_counter() + 0.050
    while True:
        try:
            with _CONFIG_IO_LOCK:
                return operation()
        except PermissionError:
            if os.name != "nt" or time.perf_counter() >= deadline:
                raise
            time.sleep(0.00025)


def _coerce_float(val: Any, default: float, lo: float, hi: float) -> float:
    if isinstance(val, bool):
        return default
    try:
        f = float(val)
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(f):
        return default
    return max(lo, min(hi, f))


def _coerce_int(val: Any, default: int, lo: int, hi: int) -> int:
    if isinstance(val, bool):
        return default
    try:
        f = float(val)
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(f):
        return default
    return max(lo, min(hi, int(round(f))))


def _coerce_bool(val: Any, default: bool) -> bool:
    if isinstance(val, bool):
        return val
    return default


def _coerce_opt_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError, OverflowError):
        return None
    if not -_COORD_LIMIT <= f <= _COORD_LIMIT:
        return None
    return int(round(f))


@dataclass
class OverlayConfig:
    enabled: bool = True
    opacity: float = 0.90
    arrow_style: ArrowStyle = "glow"
    num_arrows: int = 2
    show_square_highlights: bool = True
    show_eval_bar: bool = True
    show_move_pill: bool = True
    show_threat_arrow: bool = True
    show_corner_brackets: bool = True
    knight_l_arrows: bool = True
    show_coordinates: bool = True


@dataclass
class EngineConfig:
    stockfish_path: str = field(default_factory=get_default_stockfish_path)
    depth: int = 15
    movetime_ms: int = 300
    use_movetime: bool = True
    multipv: int = 2
    threads: int = field(default_factory=lambda: max(1, min(2, THREADS_MAX // 4 or 1)))
    hash_mb: int = 64


@dataclass
class VisionConfig:
    monitor_index: int = 0
    scan_interval_ms: int = 16
    orientation_mode: OrientationMode = "auto"
    turn_mode: TurnMode = "auto"
    stability_frames: int = 1
    min_piece_confidence: float = 0.45
    manual_region: list[int] | None = None
    use_calibration: bool = False
    focus_detected_board: bool = True
    auto_flip_board: bool = True
    continuous_scanning: bool = True
    ignore_mouse_cursor: bool = True


@dataclass
class UiConfig:
    always_on_top: bool = True
    show_confidence_overlay: bool = False
    compact_mode: bool = False
    speed_preset: SpeedPreset = "blitz"
    play_for_win: bool = False
    global_hotkeys: bool = True
    window_x: int | None = None
    window_y: int | None = None
    launch_on_startup: bool = False
    minimize_to_tray: bool = True
    audio_notifications: bool = False
    auto_save_studies: bool = False


@dataclass
class AppConfig:
    overlay: OverlayConfig = field(default_factory=OverlayConfig)
    engine: EngineConfig = field(default_factory=EngineConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    ui: UiConfig = field(default_factory=UiConfig)

    def apply_speed_preset(self, preset: SpeedPreset) -> None:
        """Apply one-click Bullet / Blitz / Deep performance tuning across vision & engine."""
        if preset not in SPEED_PRESETS:
            self.ui.speed_preset = "custom"
            return
        spec = SPEED_PRESETS[preset]
        self.ui.speed_preset = preset
        self.vision.scan_interval_ms = int(spec["scan_interval_ms"])
        self.vision.stability_frames = int(spec["stability_frames"])
        self.engine.depth = int(spec["depth"])
        self.engine.movetime_ms = int(spec["movetime_ms"])
        self.engine.use_movetime = bool(spec["use_movetime"])
        self.engine.multipv = int(spec["multipv"])
        # Sync displayed arrows cleanly with preset MultiPV (Bullet=1, Blitz=2, Deep=3)
        self.overlay.num_arrows = int(spec["multipv"])
        self.sanitize()

    def sanitize(self) -> AppConfig:
        """Safely coerce and clamp every field so corrupted config files never crash startup."""
        d_ov = OverlayConfig()
        d_eng = EngineConfig()
        d_vis = VisionConfig()
        d_ui = UiConfig()

        self.overlay.enabled = _coerce_bool(self.overlay.enabled, d_ov.enabled)
        self.overlay.opacity = _coerce_float(self.overlay.opacity, d_ov.opacity, OPACITY_MIN, OPACITY_MAX)
        self.overlay.num_arrows = _coerce_int(self.overlay.num_arrows, d_ov.num_arrows, ARROWS_MIN, ARROWS_MAX)
        if self.overlay.arrow_style not in ("glow", "flat", "classic"):
            self.overlay.arrow_style = d_ov.arrow_style
        self.overlay.show_square_highlights = _coerce_bool(
            self.overlay.show_square_highlights, d_ov.show_square_highlights
        )
        self.overlay.show_eval_bar = _coerce_bool(self.overlay.show_eval_bar, d_ov.show_eval_bar)
        self.overlay.show_move_pill = _coerce_bool(self.overlay.show_move_pill, d_ov.show_move_pill)
        self.overlay.show_threat_arrow = _coerce_bool(self.overlay.show_threat_arrow, d_ov.show_threat_arrow)
        self.overlay.show_corner_brackets = _coerce_bool(
            self.overlay.show_corner_brackets, d_ov.show_corner_brackets
        )
        self.overlay.knight_l_arrows = _coerce_bool(self.overlay.knight_l_arrows, d_ov.knight_l_arrows)
        self.overlay.show_coordinates = _coerce_bool(self.overlay.show_coordinates, d_ov.show_coordinates)

        self.engine.depth = _coerce_int(self.engine.depth, d_eng.depth, DEPTH_MIN, DEPTH_MAX)
        self.engine.movetime_ms = _coerce_int(
            self.engine.movetime_ms, d_eng.movetime_ms, MOVETIME_MIN, MOVETIME_MAX
        )
        self.engine.use_movetime = _coerce_bool(self.engine.use_movetime, d_eng.use_movetime)
        self.engine.multipv = _coerce_int(self.engine.multipv, d_eng.multipv, MULTIPV_MIN, MULTIPV_MAX)
        self.engine.threads = _coerce_int(self.engine.threads, d_eng.threads, THREADS_MIN, THREADS_MAX)
        self.engine.hash_mb = _coerce_int(self.engine.hash_mb, d_eng.hash_mb, HASH_MIN, HASH_MAX)
        engine_path = self.engine.stockfish_path
        if not isinstance(engine_path, str):
            self.engine.stockfish_path = d_eng.stockfish_path
        elif not engine_path or not _is_engine_file(engine_path):
            self.engine.stockfish_path = d_eng.stockfish_path or engine_path

        self.vision.monitor_index = _coerce_int(self.vision.monitor_index, d_vis.monitor_index, 0, 32)
        self.vision.scan_interval_ms = _coerce_int(
            self.vision.scan_interval_ms, d_vis.scan_interval_ms, SCAN_INTERVAL_MIN, SCAN_INTERVAL_MAX
        )
        self.vision.stability_frames = _coerce_int(
            self.vision.stability_frames, d_vis.stability_frames, STABILITY_MIN, STABILITY_MAX
        )
        self.vision.min_piece_confidence = _coerce_float(
            self.vision.min_piece_confidence, d_vis.min_piece_confidence, MIN_CONF_MIN, MIN_CONF_MAX
        )
        if self.vision.orientation_mode not in ("auto", "white", "black"):
            self.vision.orientation_mode = d_vis.orientation_mode
        if self.vision.turn_mode not in ("auto", "w", "b"):
            self.vision.turn_mode = d_vis.turn_mode
        self.vision.use_calibration = _coerce_bool(self.vision.use_calibration, d_vis.use_calibration)
        self.vision.focus_detected_board = _coerce_bool(
            self.vision.focus_detected_board, d_vis.focus_detected_board
        )
        self.vision.auto_flip_board = _coerce_bool(self.vision.auto_flip_board, d_vis.auto_flip_board)
        self.vision.continuous_scanning = _coerce_bool(
            self.vision.continuous_scanning, d_vis.continuous_scanning
        )
        self.vision.ignore_mouse_cursor = _coerce_bool(
            self.vision.ignore_mouse_cursor, d_vis.ignore_mouse_cursor
        )

        mr = self.vision.manual_region
        if mr is not None:
            if (
                not isinstance(mr, list)
                or len(mr) != 4
                or any(
                    isinstance(v, bool) or not isinstance(v, (int, float)) or not -_COORD_LIMIT <= v <= _COORD_LIMIT
                    for v in mr
                )
                or mr[2] < 80
                or mr[3] < 80
            ):
                self.vision.manual_region = None
            else:
                self.vision.manual_region = [round(v) for v in mr]

        self.ui.always_on_top = _coerce_bool(self.ui.always_on_top, d_ui.always_on_top)
        self.ui.show_confidence_overlay = _coerce_bool(
            self.ui.show_confidence_overlay, d_ui.show_confidence_overlay
        )
        self.ui.compact_mode = _coerce_bool(self.ui.compact_mode, d_ui.compact_mode)
        if self.ui.speed_preset not in ("bullet", "blitz", "deep", "custom"):
            self.ui.speed_preset = d_ui.speed_preset
        if self.ui.speed_preset in SPEED_PRESETS:
            spec = SPEED_PRESETS[self.ui.speed_preset]
            if (
                self.vision.scan_interval_ms != int(spec["scan_interval_ms"])
                or self.vision.stability_frames != int(spec["stability_frames"])
                or self.engine.depth != int(spec["depth"])
                or self.engine.movetime_ms != int(spec["movetime_ms"])
                or self.engine.use_movetime != bool(spec["use_movetime"])
                or self.engine.multipv != int(spec["multipv"])
            ):
                self.ui.speed_preset = "custom"
        self.ui.play_for_win = _coerce_bool(self.ui.play_for_win, d_ui.play_for_win)
        self.ui.global_hotkeys = _coerce_bool(self.ui.global_hotkeys, d_ui.global_hotkeys)
        self.ui.window_x = _coerce_opt_int(self.ui.window_x)
        self.ui.window_y = _coerce_opt_int(self.ui.window_y)
        self.ui.launch_on_startup = _coerce_bool(self.ui.launch_on_startup, d_ui.launch_on_startup)
        self.ui.minimize_to_tray = _coerce_bool(self.ui.minimize_to_tray, d_ui.minimize_to_tray)
        self.ui.audio_notifications = _coerce_bool(self.ui.audio_notifications, d_ui.audio_notifications)
        self.ui.auto_save_studies = _coerce_bool(self.ui.auto_save_studies, d_ui.auto_save_studies)
        return self

    def save(self, path: Path | None = None) -> None:
        target = path or get_default_config_path()
        self.sanitize()
        target.parent.mkdir(parents=True, exist_ok=True)
        # Each writer needs its own sibling for atomic replacement. Close the
        # handle before renaming on Windows and clean up even on write failure.
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=target.parent, suffix=".tmp", delete_on_close=False
        ) as tmp:
            tmp.write(json.dumps(asdict(self), indent=2))
            tmp.close()
            _config_io(lambda: Path(tmp.name).replace(target))

    @classmethod
    def load(cls, path: Path | None = None) -> AppConfig:
        target = path or get_default_config_path()
        try:
            text = _config_io(lambda: target.read_text(encoding="utf-8-sig"))
            # All supported integers fit exactly in a float. Oversized JSON
            # integers become non-finite and are rejected field by field, so
            # Python's integer digit limit cannot reset unrelated preferences.
            raw: dict[str, Any] = json.loads(text, parse_int=float)
            if not isinstance(raw, dict):
                return cls().sanitize()
        except Exception:
            return cls().sanitize()

        def _merge(dc_cls: type, data: Any) -> Any:
            if not isinstance(data, dict):
                return dc_cls()
            valid_fields = set(dc_cls.__dataclass_fields__.keys())
            filtered = {k: v for k, v in data.items() if k in valid_fields}
            try:
                return dc_cls(**filtered)
            except Exception:
                return dc_cls()

        try:
            cfg = cls(
                overlay=_merge(OverlayConfig, raw.get("overlay")),
                engine=_merge(EngineConfig, raw.get("engine")),
                vision=_merge(VisionConfig, raw.get("vision")),
                ui=_merge(UiConfig, raw.get("ui")),
            )
            return cfg.sanitize()
        except Exception:
            return cls().sanitize()
