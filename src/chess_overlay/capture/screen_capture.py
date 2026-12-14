"""Fast screen capture via mss with 64-bit-safe Windows multi-monitor & HiDPI coordinate mapping."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import logging
import sys
import threading
import time
import weakref
from dataclasses import dataclass
from typing import Sequence

import cv2
import mss
import numpy as np
from mss.exception import ScreenShotError

from ..models import MonitorInfo

logger = logging.getLogger(__name__)


class _MONITORINFOEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
        ("szDevice", wintypes.WCHAR * 32),
    ]


_MONITORENUMPROC = ctypes.WINFUNCTYPE(
    wintypes.BOOL,
    wintypes.HMONITOR,
    wintypes.HDC,
    ctypes.POINTER(wintypes.RECT),
    wintypes.LPARAM,
)

# Dedicated typed 64-bit-safe Win32 user32 handle
_USER32 = None
if sys.platform == "win32":
    _USER32 = ctypes.WinDLL("user32", use_last_error=True)
    _USER32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.POINTER(_MONITORINFOEXW)]
    _USER32.GetMonitorInfoW.restype = wintypes.BOOL
    _USER32.EnumDisplayMonitors.argtypes = [
        wintypes.HDC,
        ctypes.POINTER(wintypes.RECT),
        _MONITORENUMPROC,
        wintypes.LPARAM,
    ]
    _USER32.EnumDisplayMonitors.restype = wintypes.BOOL


@dataclass(frozen=True)
class DisplayMapping:
    """Pairs a monitor's Win32 physical pixel rect with its Qt logical rect and DPR."""

    name: str
    phys_left: int
    phys_top: int
    phys_width: int
    phys_height: int
    logical_left: float
    logical_top: float
    logical_width: float
    logical_height: float
    dpr: float

    @property
    def phys_right(self) -> int:
        return self.phys_left + self.phys_width

    @property
    def phys_bottom(self) -> int:
        return self.phys_top + self.phys_height

    @property
    def logical_right(self) -> float:
        return self.logical_left + self.logical_width

    @property
    def logical_bottom(self) -> float:
        return self.logical_top + self.logical_height

    def contains_physical(self, px: float, py: float) -> bool:
        return self.phys_left <= px < self.phys_right and self.phys_top <= py < self.phys_bottom

    def contains_logical(self, lx: float, ly: float) -> bool:
        return self.logical_left <= lx < self.logical_right and self.logical_top <= ly < self.logical_bottom


def enumerate_win32_monitors() -> dict[str, tuple[int, int, int, int]]:
    """Return {device_name: (left, top, width, height)} in physical pixels on Windows."""
    if sys.platform != "win32" or _USER32 is None:
        return {}

    result: dict[str, tuple[int, int, int, int]] = {}

    def _cb(hmon, _hdc, _lprc, _data):
        info = _MONITORINFOEXW()
        info.cbSize = ctypes.sizeof(_MONITORINFOEXW)
        if _USER32.GetMonitorInfoW(hmon, ctypes.byref(info)):
            r = info.rcMonitor
            result[info.szDevice] = (r.left, r.top, r.right - r.left, r.bottom - r.top)
        return True

    cb_ref = _MONITORENUMPROC(_cb)
    _USER32.EnumDisplayMonitors(None, None, cb_ref, 0)
    return result


class ScreenCoordinateMapper:
    """Converts accurately between physical screen pixels (mss/Win32) and Qt logical pixels."""

    _cache_lock = threading.Lock()
    _cached_sig: tuple | None = None
    _cached_at: float = 0.0
    _cached_mapper: ScreenCoordinateMapper | None = None

    def __init__(self, mappings: Sequence[DisplayMapping]) -> None:
        self.mappings: tuple[DisplayMapping, ...] = tuple(mappings)

    @classmethod
    def invalidate_cache(cls) -> None:
        with cls._cache_lock:
            cls._cached_sig = None
            cls._cached_mapper = None

    @classmethod
    def from_qt_screens(cls, qt_screens: Sequence) -> ScreenCoordinateMapper:
        """Build (or reuse cached) monitor mappings pairing Qt QScreen instances with Win32 physical rects."""
        sig = tuple(
            (
                str(s.name()),
                int(s.geometry().x()),
                int(s.geometry().y()),
                int(s.geometry().width()),
                int(s.geometry().height()),
                round(float(s.devicePixelRatio()), 3),
            )
            for s in qt_screens
        )
        now = time.perf_counter()
        with cls._cache_lock:
            if cls._cached_mapper is not None and cls._cached_sig == sig and (now - cls._cached_at) < 2.5:
                return cls._cached_mapper

        def device_key(name: str) -> str:
            return name.removeprefix("\\\\.\\").casefold()

        win32_mons = {device_key(name): rect for name, rect in enumerate_win32_monitors().items()}
        mappings: list[DisplayMapping] = []

        for idx, screen in enumerate(qt_screens):
            name = str(screen.name())
            geo = screen.geometry()
            dpr = max(0.5, float(screen.devicePixelRatio()))

            native = win32_mons.get(device_key(name))
            if native is not None:
                pl, pt, pw, ph = native
            else:
                # Qt on Windows scales the screen size, but leaves its desktop origin in pixels.
                pl, pt = int(geo.x()), int(geo.y())
                pw = int(round(geo.width() * dpr))
                ph = int(round(geo.height() * dpr))

            mappings.append(
                DisplayMapping(
                    name=name or f"Screen{idx}",
                    phys_left=pl,
                    phys_top=pt,
                    phys_width=max(1, pw),
                    phys_height=max(1, ph),
                    logical_left=float(geo.x()),
                    logical_top=float(geo.y()),
                    logical_width=max(1.0, float(geo.width())),
                    logical_height=max(1.0, float(geo.height())),
                    dpr=dpr,
                )
            )
        mapper = cls(mappings)
        with cls._cache_lock:
            cls._cached_sig = sig
            cls._cached_at = now
            cls._cached_mapper = mapper
        return mapper

    def _find_for_physical(self, px: float, py: float) -> DisplayMapping | None:
        if not self.mappings:
            return None
        for m in self.mappings:
            if m.contains_physical(px, py):
                return m
        # In a gap use the nearest screen edge. A large display's center can
        # be far away even when it is the only screen intersecting the board.
        return min(
            self.mappings,
            key=lambda m: max(m.phys_left - px, 0, px - m.phys_right) ** 2
            + max(m.phys_top - py, 0, py - m.phys_bottom) ** 2,
        )

    def _find_for_logical(self, lx: float, ly: float) -> DisplayMapping | None:
        if not self.mappings:
            return None
        for m in self.mappings:
            if m.contains_logical(lx, ly):
                return m
        return min(
            self.mappings,
            key=lambda m: max(m.logical_left - lx, 0, lx - m.logical_right) ** 2
            + max(m.logical_top - ly, 0, ly - m.logical_bottom) ** 2,
        )

    def physical_to_logical_with_monitor(
        self, left: float, top: float, width: float, height: float
    ) -> tuple[float, float, float, float, float, DisplayMapping | None]:
        """Convert physical (left, top, width, height) -> (lx, ly, lw, lh, dpr, matched_monitor)."""
        cx = left + width * 0.5
        cy = top + height * 0.5
        m = self._find_for_physical(cx, cy)
        if m is None:
            return left, top, width, height, 1.0, None
        scale_x = m.logical_width / m.phys_width
        scale_y = m.logical_height / m.phys_height
        lx = m.logical_left + (left - m.phys_left) * scale_x
        ly = m.logical_top + (top - m.phys_top) * scale_y
        lw = width * scale_x
        lh = height * scale_y
        return lx, ly, lw, lh, m.dpr, m

    def physical_to_logical_rect(
        self, left: float, top: float, width: float, height: float
    ) -> tuple[float, float, float, float, float]:
        """Convert physical (left, top, width, height) -> logical (x, y, w, h, dpr)."""
        lx, ly, lw, lh, dpr, _ = self.physical_to_logical_with_monitor(left, top, width, height)
        return lx, ly, lw, lh, dpr

    def logical_to_physical_rect(
        self, left: float, top: float, width: float, height: float
    ) -> tuple[int, int, int, int]:
        """Convert Qt logical (left, top, width, height) -> physical (x, y, w, h)."""
        cx = left + width * 0.5
        cy = top + height * 0.5
        m = self._find_for_logical(cx, cy)
        if m is None:
            return int(round(left)), int(round(top)), int(round(width)), int(round(height))
        scale_x = m.phys_width / m.logical_width
        scale_y = m.phys_height / m.logical_height
        px = int(round(m.phys_left + (left - m.logical_left) * scale_x))
        py = int(round(m.phys_top + (top - m.logical_top) * scale_y))
        pw = max(1, int(round(width * scale_x)))
        ph = max(1, int(round(height * scale_y)))
        return px, py, pw, ph


_DXCAM_COM_PATCHED = False


def _patch_dxcam_com_double_release() -> None:
    """Fix a critical COM use-after-free double-release bug in dxcam 0.3.0.

    `comtypes._compointer_base.__del__` automatically invokes `IUnknown::Release()` when a COM
    pointer is dropped. dxcam 0.3.0 manually calls `self.texture.Release()` right before setting
    `self.texture = None; self.interface = None` (and `self.duplicator.Release()` before
    `self.duplicator = None`), decrementing the COM refcount twice and causing `0xC0000005`
    access violations inside `_ctypes.pyd`! Clearing references without manual `.Release()` lets
    comtypes release each COM interface exactly once.
    """
    global _DXCAM_COM_PATCHED
    if _DXCAM_COM_PATCHED:
        return
    try:
        from dxcam.core.dxgi_duplicator import DXGIDuplicator
        from dxcam.core.stagesurf import StageSurface

        def _safe_stagesurf_release(self) -> None:
            self.width = 0
            self.height = 0
            # Drop queried IDXGISurface first, then ID3D11Texture2D — comtypes calls Release() once each
            self.interface = None
            self.texture = None

        def _safe_duplicator_release(self) -> None:
            if self.duplicator is not None:
                try:
                    self.release_frame()
                except Exception:
                    pass
                self.texture = None
                self.duplicator = None

        StageSurface.release = _safe_stagesurf_release  # type: ignore[method-assign]
        DXGIDuplicator.release = _safe_duplicator_release  # type: ignore[method-assign]
        _DXCAM_COM_PATCHED = True
    except Exception:
        pass


class _DxgiRegionGrabber:
    """Windows DXGI Desktop Duplication grabber via dxcam (GPU compositor capture).

    - Always captures at the output's fixed native resolution and slices regions in NumPy so
      dxcam never destroys/recreates D3D11 staging textures between SCANNING_CLEAN & WATCHING_LOCKED.
    - Patches dxcam's comtypes double-release bug so COM refcounts are always exact (zero 0xC0000005).
    - Reuses recent frames on DXGI_ERROR_WAIT_TIMEOUT, returning independent BGR crops.
    """

    _RETRY_SECONDS = 5.0
    _MAX_CACHE_AGE = 1.0
    # DXcam returns one camera per adapter/output across the whole process.
    # Only its owning capture thread may grab from it or release it.
    _owners_lock = threading.Lock()
    _owners: weakref.WeakValueDictionary[tuple[int, int], _DxgiRegionGrabber] = weakref.WeakValueDictionary()

    def __init__(self) -> None:
        self._dxcam = None
        self._uninitialize_com = None
        self._outputs: list[tuple[int, int, int, int, int, int]] = []  # (dev, out, l, t, r, b)
        self._cameras: dict[tuple[int, int], object] = {}
        self._retry_after: dict[tuple[int, int], float] = {}
        self._last_frames: dict[tuple[int, int], tuple[float, np.ndarray]] = {}
        self._disabled = False
        self._logged_active = False
        self._frame_seq: int = 0
        self._last_was_new: bool = False

        if sys.platform != "win32":
            self._disabled = True
            return
        try:
            try:
                import comtypes

                try:
                    comtypes.CoInitializeEx(comtypes.COINIT_MULTITHREADED)
                except OSError:
                    comtypes.CoInitialize()
                self._uninitialize_com = comtypes.CoUninitialize
            except Exception:
                pass
            import dxcam

            _patch_dxcam_com_double_release()
            self._dxcam = dxcam
            self._refresh_outputs()
        except Exception as exc:
            logger.info("DXGI Desktop Duplication unavailable (%s); using mss GDI capture.", exc)
            self._disabled = True

    def _refresh_outputs(self) -> None:
        self._next_output_check = time.monotonic() + self._RETRY_SECONDS
        factory = getattr(self._dxcam, "__factory", None)
        outputs = []
        for dev_idx, outs in enumerate(getattr(factory, "outputs", ())):
            for out_idx, out in enumerate(outs):
                # A stale descriptor on one display need not disable the others.
                try:
                    out.update_desc()
                    if not getattr(out, "attached_to_desktop", True):
                        continue
                    c = out.desc.DesktopCoordinates
                    rect = int(c.left), int(c.top), int(c.right), int(c.bottom)
                except Exception:
                    continue
                outputs.append((dev_idx, out_idx, *rect))
        for entry in self._outputs:
            if entry not in outputs:
                self._release_camera(entry[:2])
        self._outputs = outputs

    @property
    def is_active(self) -> bool:
        return (not self._disabled) and bool(self._cameras)

    @property
    def frame_seq(self) -> int:
        return int(getattr(self, "_frame_seq", 0))

    @property
    def last_was_new(self) -> bool:
        return bool(getattr(self, "_last_was_new", False))

    def _find_output(self, x0: int, y0: int, x1: int, y1: int) -> tuple[int, int, int, int, int, int] | None:
        for entry in self._outputs:
            _, _, ol, ot, or_, ob = entry
            if ol <= x0 and ot <= y0 and x1 <= or_ and y1 <= ob:
                return entry
        return None

    @staticmethod
    def _output_lost() -> None:
        raise ScreenShotError("DXGI output lost")

    def _release_camera(self, key: tuple[int, int]) -> None:
        cam = self._cameras.pop(key, None)
        self._last_frames.pop(key, None)
        if cam is not None:
            try:
                cam.release()
            except Exception:
                pass
        with self._owners_lock:
            if self._owners.get(key) is self:
                del self._owners[key]

    def _get_camera(self, dev_idx: int, out_idx: int):
        key = (dev_idx, out_idx)
        cam = self._cameras.get(key)
        if cam is not None:
            return cam
        if self._dxcam is None or time.monotonic() < self._retry_after.get(key, 0.0):
            return None
        with self._owners_lock:
            if key in self._owners:
                return None
            self._owners[key] = self
        try:
            cam = self._dxcam.create(
                device_idx=dev_idx,
                output_idx=out_idx,
                output_color="BGR",
                backend="dxgi",
                processor_backend="cv2",
            )
            self._cameras[key] = cam
            # DXcam 0.3.0 calls _recover_output synchronously inside grab()
            # and can retry forever on a disconnected monitor. Keep recovery
            # on our normal per-output retry path so the worker can stop.
            if hasattr(cam, "_recover_output"):
                cam._recover_output = self._output_lost
            if not self._logged_active:
                self._logged_active = True
                logger.info(
                    "Capture backend active: DXGI Desktop Duplication (device=%d output=%d)",
                    dev_idx,
                    out_idx,
                )
            return cam
        except Exception as exc:
            self._release_camera(key)
            logger.info(
                "DXGI create failed for device=%d output=%d (%s); falling back to mss GDI.",
                dev_idx,
                out_idx,
                exc,
            )
            self._retry_after[key] = time.monotonic() + self._RETRY_SECONDS
            return None

    def grab_region(
        self,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        allow_cached: bool = True,
    ) -> np.ndarray | None:
        self._last_was_new = False
        if self._disabled:
            return None
        match = self._find_output(x0, y0, x1, y1)
        if match is None and self._dxcam is not None and time.monotonic() >= self._next_output_check:
            self._refresh_outputs()
            match = self._find_output(x0, y0, x1, y1)
        if match is None:
            return None
        dev_idx, out_idx, ol, ot, or_, ob = match
        cam = self._get_camera(dev_idx, out_idx)
        if cam is None:
            return None

        key = (dev_idx, out_idx)
        ow, oh = or_ - ol, ob - ot
        full_region = (0, 0, ow, oh)
        try:
            # Always grab fixed full-output rect so D3D11 StageSurface is NEVER destroyed/reallocated!
            frame = cam.grab(region=full_region, copy=True, new_frame_only=True)
            if frame is not None and (
                not isinstance(frame, np.ndarray) or frame.shape != (oh, ow, 3) or frame.dtype != np.uint8
            ):
                raise ValueError("Unexpected DXGI frame dimensions or format")
        except Exception as exc:
            logger.warning("DXGI grab error (%s); falling back to mss GDI.", exc)
            self._retry_after[key] = time.monotonic() + self._RETRY_SECONDS
            self._release_camera(key)
            return None

        now = time.monotonic()
        if frame is not None:
            self._last_frames[key] = now, frame
            self._frame_seq = int(getattr(self, "_frame_seq", 0)) + 1
            self._last_was_new = True
            full_bgr = frame
        elif allow_cached and key in self._last_frames:
            # Brief WAIT_TIMEOUTs are normal. Never keep returning pre-disconnect
            # pixels indefinitely if the driver stops producing frames.
            captured_at, full_bgr = self._last_frames[key]
            if now - captured_at >= self._MAX_CACHE_AGE:
                self._last_frames.pop(key)
                return None
        else:
            return None

        ll0, lt0, ll1, lt1 = x0 - ol, y0 - ot, x1 - ol, y1 - ot
        fh, fw = full_bgr.shape[:2]
        if ll0 < 0 or lt0 < 0 or ll1 > fw or lt1 > fh:
            return None
        # Even a contiguous full-width crop must not expose writable cached pixels.
        return full_bgr[lt0:lt1, ll0:ll1].copy()

    def invalidate_cache(self) -> None:
        """Drop cached full-output frames so post-clear captures cannot reuse pre-clear overlay pixels."""
        self._last_frames.clear()

    def discard_overlapping_frames(self, x0: int, y0: int, x1: int, y1: int) -> None:
        """Discard older output frames covered in whole or part by a fresh MSS grab."""
        if self._last_frames:
            for dev, out, left, top, right, bottom in self._outputs:
                if left < x1 and top < y1 and right > x0 and bottom > y0:
                    self._last_frames.pop((dev, out), None)

    def close(self) -> None:
        for key in list(self._cameras):
            self._release_camera(key)
        self._last_frames.clear()
        if getattr(self, "_uninitialize_com", None) is not None:
            uninitialize, self._uninitialize_com = self._uninitialize_com, None
            uninitialize()


def _new_mss():
    cls = getattr(mss, "MSS", mss.mss)
    return cls()


def _display_gaps(monitors) -> list[tuple[int, int, int, int]]:
    """Subtract physical displays from the desktop once per MSS snapshot."""
    if len(monitors) <= 2:
        return []
    desktop = monitors[0]
    x, y = desktop["left"], desktop["top"]
    gaps = [(x, y, x + desktop["width"], y + desktop["height"])]
    for m in monitors[1:]:
        remaining = []
        for left, top, right, bottom in gaps:
            x0, y0 = max(left, m["left"]), max(top, m["top"])
            x1 = min(right, m["left"] + m["width"])
            y1 = min(bottom, m["top"] + m["height"])
            if x1 <= x0 or y1 <= y0:
                remaining.append((left, top, right, bottom))
                continue
            if left < x0:
                remaining.append((left, top, x0, bottom))
            if x1 < right:
                remaining.append((x1, top, right, bottom))
            if top < y0:
                remaining.append((x0, top, x1, y0))
            if y1 < bottom:
                remaining.append((x0, y1, x1, bottom))
        gaps = remaining
    return gaps


class ScreenCapturer:
    """Thread-local fast screen capturer: DXGI Desktop Duplication on Windows with mss GDI fallback."""

    def __init__(self, use_dxgi: bool = True) -> None:
        self._local = threading.local()
        self._use_dxgi = use_dxgi and sys.platform == "win32"

    def _get_sct(self):
        # MSS caches its monitor snapshot for the handle's entire lifetime.
        # Poll lightweight Win32 geometry, keeping GDI and DXGI handles hot
        # until the actual display topology changes.
        now = time.monotonic()
        if getattr(self._local, "sct", None) is None or now >= getattr(self._local, "next_layout_check", 0):
            layout = tuple(enumerate_win32_monitors().items())
            if layout != getattr(self._local, "layout", layout):
                self.close_thread()
                ScreenCoordinateMapper.invalidate_cache()
            self._local.layout = layout
            self._local.next_layout_check = now + 1.0
        sct = getattr(self._local, "sct", None)
        if sct is None:
            try:
                sct = _new_mss()
            except OSError as exc:
                raise ScreenShotError(f"Cannot open desktop: {exc}") from exc
            self._local.sct = sct
        return sct

    def _monitors(self, sct):
        try:
            mons = sct.monitors
            if not mons or mons[0]["width"] <= 0 or mons[0]["height"] <= 0:
                raise ScreenShotError("No desktop available")
            if mons is not getattr(self._local, "monitor_snapshot", None):
                self._local.gaps = _display_gaps(mons)
                self._local.monitor_snapshot = mons
            return mons
        except Exception as exc:
            self.close_thread()
            if isinstance(exc, OSError):
                raise ScreenShotError(f"Cannot enumerate desktop: {exc}") from exc
            raise

    def _get_dxgi(self) -> _DxgiRegionGrabber | None:
        if not self._use_dxgi:
            return None
        dxgi = getattr(self._local, "dxgi", None)
        if dxgi is None:
            dxgi = _DxgiRegionGrabber()
            self._local.dxgi = dxgi
        return dxgi

    @property
    def active_backend(self) -> str:
        """The backend that supplied this thread's last frame."""
        return getattr(self._local, "backend", "mss")

    @property
    def supports_capture_exclusion(self) -> bool:
        """True on Windows 10 2004+ / Windows 11 where DWM honors WDA_EXCLUDEFROMCAPTURE."""
        if sys.platform != "win32":
            return False
        try:
            return int(getattr(sys.getwindowsversion(), "build", 0)) >= 19041
        except Exception:
            return False

    @property
    def frame_seq(self) -> int:
        """Monotonic counter incremented only when a genuinely new compositor/GDI frame arrives."""
        return getattr(self._local, "seq", 0)

    @property
    def last_frame_is_new(self) -> bool:
        return bool(getattr(self._local, "last_is_new", False))

    def invalidate_cache(self) -> None:
        """Invalidate thread-local DXGI frame cache (call on capture thread after clearing overlay)."""
        dxgi = getattr(self._local, "dxgi", None)
        if dxgi is not None:
            dxgi.invalidate_cache()

    def close_thread(self) -> None:
        self._local.last_is_new = False
        self._local.backend = "mss"
        self._local.monitor_snapshot = None
        dxgi = getattr(self._local, "dxgi", None)
        if dxgi is not None:
            try:
                dxgi.close()
            except Exception:
                pass
            self._local.dxgi = None
        sct = getattr(self._local, "sct", None)
        if sct is not None:
            try:
                sct.close()
            except Exception:
                pass
            self._local.sct = None

    def list_monitors(self) -> list[MonitorInfo]:
        """Return available monitors without leaking a persistent thread-local GDI handle."""
        existing = getattr(self._local, "sct", None)
        if existing is not None:
            mons = self._monitors(self._get_sct())
            return [
                MonitorInfo(
                    index=idx,
                    left=int(m["left"]),
                    top=int(m["top"]),
                    width=int(m["width"]),
                    height=int(m["height"]),
                )
                for idx, m in enumerate(mons)
            ]
        # Temporary handle when called from UI thread so zero GDI handles leak
        with _new_mss() as tmp_sct:
            return [
                MonitorInfo(
                    index=idx,
                    left=int(m["left"]),
                    top=int(m["top"]),
                    width=int(m["width"]),
                    height=int(m["height"]),
                )
                for idx, m in enumerate(tmp_sct.monitors)
            ]

    def _grab_pixels(self, sct, area: dict) -> np.ndarray:
        """Fetch BGR from DXGI or BGRA from MSS. Convert after any thumbnail resize."""
        left, top = area["left"], area["top"]
        width, height = area["width"], area["height"]
        dxgi = self._get_dxgi()
        pixels = dxgi.grab_region(left, top, left + width, top + height) if dxgi else None
        if pixels is not None:
            self._local.backend = "dxgi"
            self._local.last_is_new = dxgi.last_was_new
        else:
            try:
                shot = sct.grab(area)
                if shot is None or (shot.width, shot.height) != (width, height):
                    raise ScreenShotError("Desktop changed size during capture")
                # MSS exposes the underlying BGRA bytearray. Reading .bgra would
                # first allocate and copy the entire desktop to a bytes object.
                pixels = np.frombuffer(shot.raw, dtype=np.uint8).reshape(height, width, 4)
            except (ScreenShotError, OSError, RuntimeError, ValueError, TypeError, BufferError) as exc:
                # An invalid device context may never recover. Let the pipeline
                # wait for the desktop and open new handles on its next attempt.
                self.close_thread()
                if isinstance(exc, ScreenShotError):
                    raise
                raise ScreenShotError(f"Invalid desktop frame: {exc}") from exc
            # GDI need not supply black pixels for holes in a staggered layout.
            for gl, gt, gr, gb in self._local.gaps:
                x0, y0 = max(0, gl - left), max(0, gt - top)
                x1, y1 = min(width, gr - left), min(height, gb - top)
                if x0 < x1 and y0 < y1:
                    if not pixels.flags.writeable:
                        pixels = pixels.copy()
                    pixels[y0:y1, x0:x1] = 0
            if dxgi is not None:
                dxgi.discard_overlapping_frames(left, top, left + width, top + height)
            self._local.backend = "mss"
            self._local.last_is_new = True
        if self._local.last_is_new:
            self._local.seq = self.frame_seq + 1
        return pixels

    @staticmethod
    def _bgr(pixels: np.ndarray) -> np.ndarray:
        if pixels.shape[2] == 4:
            return cv2.cvtColor(pixels, cv2.COLOR_BGRA2BGR)
        return pixels

    def capture_monitor(self, monitor_index: int = 0) -> tuple[np.ndarray, MonitorInfo]:
        """Capture the selected monitor. Only index zero permits a whole-desktop capture."""
        sct = self._get_sct()
        mons = self._monitors(sct)
        if not 0 <= monitor_index < len(mons):
            self._local.last_is_new = False
            raise ScreenShotError(f"Monitor {monitor_index} unavailable")
        mon = mons[monitor_index]
        info = MonitorInfo(
            index=monitor_index,
            left=int(mon["left"]),
            top=int(mon["top"]),
            width=int(mon["width"]),
            height=int(mon["height"]),
        )
        if info.width <= 0 or info.height <= 0:
            self.close_thread()
            raise ScreenShotError(f"Monitor {monitor_index} has no drawable area")
        return self._bgr(self._grab_pixels(sct, mon)), info

    def _capture_rect(
        self, left: int, top: int, width: int, height: int, *, pad: bool
    ) -> tuple[np.ndarray, int, int]:
        sct = self._get_sct()
        mons = self._monitors(sct)
        virt = mons[0]
        v_left, v_top = int(virt["left"]), int(virt["top"])
        x0 = max(v_left, left)
        y0 = max(v_top, top)
        x1 = min(v_left + int(virt["width"]), left + width)
        y1 = min(v_top + int(virt["height"]), top + height)
        # A disconnected display can also leave an empty gap inside the
        # bounding rectangle of the remaining screens.
        if x1 <= x0 or y1 <= y0 or (len(mons) > 2 and not any(
            m["left"] < x1 and m["top"] < y1
            and m["left"] + m["width"] > x0 and m["top"] + m["height"] > y0
            for m in mons[1:]
        )):
            self._local.last_is_new = False
            raise ValueError(f"Capture region ({left}, {top}, {width}, {height}) is outside virtual screen")
        area = {"left": x0, "top": y0, "width": x1 - x0, "height": y1 - y0}
        pixels = self._grab_pixels(sct, area)
        if pad and (x1 - x0 != width or y1 - y0 != height):
            pixels = cv2.copyMakeBorder(
                pixels, y0 - top, top + height - y1, x0 - left, left + width - x1, cv2.BORDER_CONSTANT
            )
            return pixels, left, top
        return pixels, x0, y0

    def capture_region_with_origin(
        self, left: int, top: int, width: int, height: int
    ) -> tuple[np.ndarray, int, int]:
        """Return a clipped BGR image and its actual physical origin."""
        pixels, x0, y0 = self._capture_rect(int(left), int(top), int(width), int(height), pad=False)
        return self._bgr(pixels), x0, y0

    def capture_region(self, left: int, top: int, width: int, height: int) -> np.ndarray:
        """Zero-pad off-screen edges to preserve the board's exact grid alignment."""
        pixels, _, _ = self._capture_rect(int(left), int(top), max(1, int(width)), max(1, int(height)), pad=True)
        return self._bgr(pixels)

    def capture_region_thumb(
        self, left: int, top: int, width: int, height: int, thumb_size: int = 128
    ) -> np.ndarray:
        """Capture a padded board thumbnail, resizing before any BGRA conversion."""
        pixels, _, _ = self._capture_rect(int(left), int(top), max(1, int(width)), max(1, int(height)), pad=True)
        return self._bgr(cv2.resize(pixels, (thumb_size, thumb_size), interpolation=cv2.INTER_LINEAR))
