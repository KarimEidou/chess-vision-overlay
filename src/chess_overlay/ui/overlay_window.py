"""External transparent, always-on-top, click-through screen overlay rendered via Qt6 QPainter."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import math
import os
import sys

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRect, QRectF, Qt, QTimer
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QGuiApplication,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPainterPathStroker,
    QPen,
)
from PySide6.QtWidgets import QWidget

from ..capture.screen_capture import DisplayMapping, ScreenCoordinateMapper
from ..config import OverlayConfig
from .motion import EvaluationMotion
from ..models import AnalysisResult, BoardDetection, BoardRect, EngineLine, uci_to_grid_coords
from .theme import ARROW_RANK_COLORS, THREAT_ARROW_COLOR

GWL_EXSTYLE = -20
WS_EX_TOPMOST = 0x00000008
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000
GW_HWNDPREV = 3
SM_REMOTESESSION = 0x1000
WDA_NONE = 0x00000000
WDA_EXCLUDEFROMCAPTURE = 0x00000011
_TH32CS_SNAPPROCESS = 0x00000002
_REMOTE_STREAMER_PROCS = frozenset(
    {
        "shadowstreamer.exe",
        "shadowmanager.exe",
        "shadowsvsmanager.exe",
        "shadowprocessator.exe",
        "parsecd.exe",
        "sunshine.exe",
        "rustdesk.exe",
        "anydesk.exe",
        "teamviewer_service.exe",
    }
)

HWND_TOPMOST = ctypes.c_void_p(-1)
SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOZORDER = 0x0004
SWP_NOACTIVATE = 0x0010
SWP_FRAMECHANGED = 0x0020
SWP_NOOWNERZORDER = 0x0200

_CURRENT_PID = os.getpid()
# Cap board-interior composed layer opacity so overlapping arrows/glow/highlights never
# saturate to alpha=255, keeping underlying chess pieces visible to both human eyes and CV!
BOARD_INTERIOR_MAX_ALPHA = 0.80
_EVAL_WIDTH = 12.0
_EVAL_GAP = 8.0
_PILL_HEIGHT = 24.0
_PILL_GAP = 6.0

# Dedicated 64-bit-safe Win32 user32 signatures
_USER32 = None
_GET_WIN_LONG_PTR = None
_SET_WIN_LONG_PTR = None
_SUPPORTS_WDA_EXCLUDE = False
if sys.platform == "win32":
    try:
        _SUPPORTS_WDA_EXCLUDE = int(getattr(sys.getwindowsversion(), "build", 0)) >= 19041
    except Exception:
        _SUPPORTS_WDA_EXCLUDE = False
    _USER32 = ctypes.WinDLL("user32", use_last_error=True)
    _LONG_PTR = ctypes.c_ssize_t
    if hasattr(_USER32, "GetWindowLongPtrW"):
        _GET_WIN_LONG_PTR = _USER32.GetWindowLongPtrW
        _SET_WIN_LONG_PTR = _USER32.SetWindowLongPtrW
    else:
        _GET_WIN_LONG_PTR = _USER32.GetWindowLongW
        _SET_WIN_LONG_PTR = _USER32.SetWindowLongW
    _GET_WIN_LONG_PTR.argtypes = [wintypes.HWND, ctypes.c_int]
    _GET_WIN_LONG_PTR.restype = _LONG_PTR
    _SET_WIN_LONG_PTR.argtypes = [wintypes.HWND, ctypes.c_int, _LONG_PTR]
    _SET_WIN_LONG_PTR.restype = _LONG_PTR
    _USER32.SetWindowPos.argtypes = [
        wintypes.HWND,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.UINT,
    ]
    _USER32.SetWindowPos.restype = wintypes.BOOL
    _USER32.GetWindow.argtypes = [wintypes.HWND, wintypes.UINT]
    _USER32.GetWindow.restype = wintypes.HWND
    _USER32.IsWindowVisible.argtypes = [wintypes.HWND]
    _USER32.IsWindowVisible.restype = wintypes.BOOL
    _USER32.IsIconic.argtypes = [wintypes.HWND]
    _USER32.IsIconic.restype = wintypes.BOOL
    _USER32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    _USER32.GetWindowRect.restype = wintypes.BOOL
    _USER32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    _USER32.GetWindowThreadProcessId.restype = wintypes.DWORD
    _USER32.SetWindowDisplayAffinity.argtypes = [wintypes.HWND, wintypes.DWORD]
    _USER32.SetWindowDisplayAffinity.restype = wintypes.BOOL
    _USER32.GetWindowDisplayAffinity.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    _USER32.GetWindowDisplayAffinity.restype = wintypes.BOOL
    _USER32.GetSystemMetrics.argtypes = [ctypes.c_int]
    _USER32.GetSystemMetrics.restype = ctypes.c_int


class _PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("cntUsage", wintypes.DWORD),
        ("th32ProcessID", wintypes.DWORD),
        ("th32DefaultHeapID", ctypes.c_size_t),
        ("th32ModuleID", wintypes.DWORD),
        ("cntThreads", wintypes.DWORD),
        ("th32ParentProcessID", wintypes.DWORD),
        ("pcPriClassBase", ctypes.c_long),
        ("dwFlags", wintypes.DWORD),
        ("szExeFile", wintypes.WCHAR * 260),
    ]


def is_remote_or_streamed_desktop() -> bool:
    """Return True on Shadow PC, RDP, Parsec, Sunshine, or other remote-streamed desktops where
    Win32 WDA_EXCLUDEFROMCAPTURE triggers DRM/protected-content errors (e.g. Shadow Error S:102)
    and hides the overlay from the user's streamed display."""
    if sys.platform != "win32":
        return False
    if _USER32 is not None:
        try:
            if int(_USER32.GetSystemMetrics(SM_REMOTESESSION)) != 0:
                return True
        except Exception:
            pass
    if os.environ.get("SESSIONNAME", "").upper().startswith("RDP"):
        return True
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
        kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        kernel32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
        kernel32.Process32FirstW.restype = wintypes.BOOL
        kernel32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
        kernel32.Process32NextW.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        snap = kernel32.CreateToolhelp32Snapshot(_TH32CS_SNAPPROCESS, 0)
        if snap and int(snap) != ctypes.c_void_p(-1).value:
            try:
                pe = _PROCESSENTRY32W()
                pe.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
                ok = bool(kernel32.Process32FirstW(snap, ctypes.byref(pe)))
                while ok:
                    if str(pe.szExeFile).lower() in _REMOTE_STREAMER_PROCS:
                        return True
                    ok = bool(kernel32.Process32NextW(snap, ctypes.byref(pe)))
            finally:
                kernel32.CloseHandle(snap)
    except Exception:
        pass
    return False


def _apply_win32_capture_exclusion(hwnd: int, enable: bool = True) -> bool:
    """Apply Win32 WDA_EXCLUDEFROMCAPTURE when explicitly requested on a local desktop.

    Blocked automatically on Shadow PC / remote-streamed desktops so Windows DWM never raises
    protected-content / DRM errors (such as Shadow Error Code S:102)."""
    if sys.platform != "win32" or not hwnd or _USER32 is None:
        return False
    if not enable:
        try:
            _USER32.SetWindowDisplayAffinity(hwnd, WDA_NONE)
        except Exception:
            pass
        return False
    if not _SUPPORTS_WDA_EXCLUDE or is_remote_or_streamed_desktop():
        return False
    try:
        if not _USER32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE):
            return False
        aff = wintypes.DWORD(0)
        if not _USER32.GetWindowDisplayAffinity(hwnd, ctypes.byref(aff)):
            return False
        return int(aff.value) == WDA_EXCLUDEFROMCAPTURE
    except Exception:
        return False


def _apply_win32_click_through(hwnd: int) -> None:
    """Enforce 64-bit-safe Win32 click-through, no-focus, and HWND_TOPMOST without disturbing
    Qt6's native WA_TranslucentBackground layered-window state."""
    if sys.platform != "win32" or not hwnd or _GET_WIN_LONG_PTR is None or _SET_WIN_LONG_PTR is None:
        return
    try:
        style = _GET_WIN_LONG_PTR(hwnd, GWL_EXSTYLE)
        desired = style | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW
        flags = SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_NOOWNERZORDER
        if desired != style:
            _SET_WIN_LONG_PTR(hwnd, GWL_EXSTYLE, desired)
            flags |= SWP_FRAMECHANGED
        if _USER32 is not None:
            _USER32.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, flags)
    except Exception:
        pass


def _needs_win32_topmost_raise(hwnd: int) -> bool:
    """Return True only if hwnd lost WS_EX_TOPMOST or another app's visible window overlaps above it.

    Avoiding redundant SetWindowPos calls prevents DWM/MPO recomposition glitches over Direct3D games.
    """
    if sys.platform != "win32" or not hwnd or _USER32 is None or _GET_WIN_LONG_PTR is None:
        return False
    try:
        style = _GET_WIN_LONG_PTR(hwnd, GWL_EXSTYLE)
        if not (style & WS_EX_TOPMOST):
            return True
        self_rect = wintypes.RECT()
        if not _USER32.GetWindowRect(hwnd, ctypes.byref(self_rect)):
            return False
        if self_rect.right <= self_rect.left or self_rect.bottom <= self_rect.top:
            return False

        other_rect = wintypes.RECT()
        pid = wintypes.DWORD(0)
        cur = _USER32.GetWindow(hwnd, GW_HWNDPREV)
        steps = 0
        while cur and steps < 64:
            steps += 1
            if _USER32.IsWindowVisible(cur) and not _USER32.IsIconic(cur):
                _USER32.GetWindowThreadProcessId(cur, ctypes.byref(pid))
                if int(pid.value) != _CURRENT_PID:
                    if _USER32.GetWindowRect(cur, ctypes.byref(other_rect)):
                        ow = other_rect.right - other_rect.left
                        oh = other_rect.bottom - other_rect.top
                        if (
                            ow >= 16
                            and oh >= 16
                            and other_rect.left < self_rect.right
                            and other_rect.right > self_rect.left
                            and other_rect.top < self_rect.bottom
                            and other_rect.bottom > self_rect.top
                        ):
                            return True
            cur = _USER32.GetWindow(cur, GW_HWNDPREV)
        return False
    except Exception:
        return True


def _raise_win32_topmost(hwnd: int, force: bool = False) -> None:
    """Keep overlay reliably above borderless game windows (Roblox, Chrome, etc.) without stealing focus
    or triggering needless DWM/MPO z-order pokes when already cleanly on top."""
    if sys.platform != "win32" or not hwnd or _USER32 is None:
        return
    if not force and not _needs_win32_topmost_raise(hwnd):
        return
    try:
        _USER32.SetWindowPos(
            hwnd,
            HWND_TOPMOST,
            0,
            0,
            0,
            0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_NOOWNERZORDER,
        )
    except Exception:
        pass


class OverlayWindow(QWidget):
    """Click-through transparent external overlay aligned precisely over the detected chessboard."""

    def __init__(self, config: OverlayConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._config = config
        self._detection: BoardDetection | None = None
        self._analysis: AnalysisResult | None = None
        self._selected_rank: int = 1
        self._cleared_for_scan: bool = False
        self._paused_blank: bool = False
        self._eval_only = False
        # Disabled by default: WDA_EXCLUDEFROMCAPTURE marks the window as DRM/protected content
        # in Windows DWM, triggering Shadow PC Error Code S:102 and hiding the overlay in remote
        # desktops, cloud PCs, and screen capture/streaming tools (Shadow, Parsec, RDP, OBS).
        self._allow_capture_exclusion: bool = False
        self._capture_excluded: bool = False

        self._board_local = QRectF(0, 0, 0, 0)
        self._positioned_rect: BoardRect | None = None
        self._positioned_monitor: DisplayMapping | None = None
        self._eval_on_right = False
        self._pill_above: bool = True
        self._last_board_interior_sig: tuple | None = None
        self._cached_interior_key: tuple | None = None
        self._cached_interior_result: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._cached_paint_layer_key: tuple | None = None
        self._cached_paint_layer_img: QImage | None = None

        self._target_white_ratio: float = 0.5
        self._display_white_ratio: float = 0.5
        self._motion = EvaluationMotion()
        self._anim_timer = QTimer(self)
        self._anim_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._anim_timer.setInterval(16)
        self._anim_timer.timeout.connect(self._step_eval_anim)

        # Keep overlay reliably above borderless Direct3D / browser windows when clicked
        self._topmost_timer = QTimer(self)
        self._topmost_timer.setInterval(2500)
        self._topmost_timer.timeout.connect(self._keep_topmost)

        flags = (
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setWindowFlags(flags)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    @property
    def is_excluded_from_capture(self) -> bool:
        return self._capture_excluded

    def set_capture_exclusion_enabled(self, enabled: bool) -> bool:
        """Enable or disable WDA_EXCLUDEFROMCAPTURE dynamically (blocked on Shadow/remote desktops)."""
        self._allow_capture_exclusion = bool(
            enabled and _SUPPORTS_WDA_EXCLUDE and not is_remote_or_streamed_desktop()
        )
        if self.testAttribute(Qt.WidgetAttribute.WA_WState_Created) or self.isVisible():
            self._capture_excluded = _apply_win32_capture_exclusion(
                int(self.winId()), self._allow_capture_exclusion
            )
        else:
            self._capture_excluded = False
        return self._capture_excluded

    def showEvent(self, event) -> None:
        super().showEvent(event)
        hwnd = int(self.winId())
        _apply_win32_click_through(hwnd)
        if self._allow_capture_exclusion:
            self._capture_excluded = _apply_win32_capture_exclusion(hwnd, True)
        else:
            self._capture_excluded = False
        if not self._topmost_timer.isActive():
            self._topmost_timer.start()

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        self._topmost_timer.stop()
        self._finish_eval_animation()

    def _finish_eval_animation(self) -> None:
        self._anim_timer.stop()
        self._display_white_ratio = self._target_white_ratio
        self._motion.reset(self._target_white_ratio)

    def _keep_topmost(self) -> None:
        if self.isVisible() and not self._cleared_for_scan and self._config.enabled:
            _raise_win32_topmost(int(self.winId()))

    def set_eval_only(self, active: bool) -> None:
        """Keep the evaluation outside the board during autoplay."""
        self._eval_only = active
        self._last_board_interior_sig = self.board_interior_signature()
        self.repaint()

    def set_paused_blank(self, paused: bool) -> None:
        """Keep overlay blanked while paused even if user tweaks overlay settings sliders."""
        self._paused_blank = paused
        if paused:
            self._finish_eval_animation()
            self.clear_drawings()
        elif self._config.enabled and self._detection is not None:
            self._cleared_for_scan = False
            self._last_board_interior_sig = self.board_interior_signature()
            if not self.isVisible():
                self.show()
            self.update()

    def update_config(self, config: OverlayConfig) -> None:
        """Apply updated overlay settings immediately with zero geometry flicker."""
        self._config = config
        if not config.show_eval_bar or not config.enabled:
            self._finish_eval_animation()
        if not config.enabled:
            self._last_board_interior_sig = ("blank",)
            self.hide()
            return
        if self._detection is not None:
            # Ensure settings changes are visibly reflected immediately unless paused-blanked
            if not self._paused_blank:
                self._cleared_for_scan = False
            self._last_board_interior_sig = self.board_interior_signature()
            self._reposition_to_detection(self._detection)
            if not self.isVisible():
                self.show()
            elif not self._cleared_for_scan:
                _raise_win32_topmost(int(self.winId()))
            self.update()

    def set_selected_rank(self, rank: int) -> None:
        self._selected_rank = max(1, min(3, rank))
        self._last_board_interior_sig = self.board_interior_signature()
        if self.isVisible() and not self._cleared_for_scan:
            self.update()

    def board_interior_signature(self) -> tuple:
        """Signature of everything drawn strictly inside the 8x8 board (arrows & square highlights)."""
        cfg = self._config
        analysis = self._analysis
        if (
            self._cleared_for_scan
            or self._paused_blank
            or self._eval_only
            or not cfg.enabled
            or self._detection is None
            or analysis is None
            or not analysis.lines
        ):
            return ("blank",)
        primary = next((ln for ln in analysis.lines if ln.rank == self._selected_rank), analysis.lines[0])
        drawn: list[EngineLine] = [primary]
        for ln in analysis.lines:
            if ln.rank != primary.rank and len(drawn) < cfg.num_arrows:
                drawn.append(ln)
        ucis = tuple((ln.rank, ln.best_uci) for ln in drawn if ln.best_uci)
        ponder = primary.ponder_uci if cfg.show_threat_arrow else None
        return (
            "active",
            round(float(cfg.opacity), 3),
            cfg.arrow_style,
            cfg.num_arrows,
            cfg.show_square_highlights,
            cfg.show_threat_arrow,
            cfg.knight_l_arrows,
            analysis.white_at_bottom,
            self._selected_rank,
            ucis,
            ponder,
        )

    def _get_paint_layer_image(self, lw_px: int, lh_px: int, analysis: AnalysisResult) -> QImage:
        """Render or reuse the cached board-interior ARGB32_Premultiplied layer at exact physical size."""
        sig = self.board_interior_signature()
        layer_key = (lw_px, lh_px, sig)
        if self._cached_paint_layer_key == layer_key and self._cached_paint_layer_img is not None:
            return self._cached_paint_layer_img
        layer_img = QImage(lw_px, lh_px, QImage.Format.Format_ARGB32_Premultiplied)
        layer_img.fill(Qt.GlobalColor.transparent)
        lp = QPainter(layer_img)
        lp.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self._paint_board_interior(lp, QRectF(0.0, 0.0, float(lw_px), float(lh_px)), analysis)
        lp.end()
        self._cached_paint_layer_key = layer_key
        self._cached_paint_layer_img = layer_img
        return layer_img

    def render_board_interior_overlay(
        self, size: int = 0
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Render exact board-aligned overlay pixels matching `paintEvent` pixel-for-pixel.

        Reuses `_cached_paint_layer_img` at native physical board dimensions (or premultiplied-space
        downscales to `size x size` when `size > 0`), eliminating fixed-pen-width scaling mismatch
        and transparent-edge dark halos during direct alpha unblending.

        Returns `(alpha_u8, bgr_u8, touch_mask)`, or None when nothing is painted inside the 8x8 board.
        """
        sig = self.board_interior_signature()
        if sig == ("blank",):
            return None

        analysis = self._analysis
        if analysis is None or not analysis.lines:
            return None

        dpr = max(1.0, float(self.devicePixelRatioF()))
        if self._board_local.width() >= 32 and self._board_local.height() >= 32:
            lw_px = max(64, int(round(self._board_local.width() * dpr)))
            lh_px = max(64, int(round(self._board_local.height() * dpr)))
        else:
            fallback = max(64, (int(size) // 8) * 8) if size > 0 else 256
            lw_px = lh_px = fallback

        cache_key = (int(size), lw_px, lh_px, sig)
        if self._cached_interior_key == cache_key and self._cached_interior_result is not None:
            return self._cached_interior_result

        layer_img = self._get_paint_layer_image(lw_px, lh_px, analysis)
        # Format_ARGB32_Premultiplied on little-endian x86-64 is [B_pm, G_pm, R_pm, A]
        bgra_pm = np.frombuffer(layer_img.constBits(), dtype=np.uint8).reshape((lh_px, lw_px, 4))
        if size > 0:
            sz = max(64, (int(size) // 8) * 8)
            if (lh_px, lw_px) != (sz, sz):
                bgra_pm = cv2.resize(bgra_pm, (sz, sz), interpolation=cv2.INTER_AREA)

        eff_op = float(self._config.opacity) * BOARD_INTERIOR_MAX_ALPHA
        # Unpremultiply after resizing. OpenCV preserves color channel order here,
        # so Qt's BGRA stays BGRA without large float32 temporaries on the UI thread.
        alpha_u8 = cv2.convertScaleAbs(cv2.extractChannel(bgra_pm, 3), alpha=eff_op)
        bgra = cv2.cvtColor(bgra_pm, cv2.COLOR_mRGBA2RGBA)
        bgr_u8 = cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)

        # Dilate alpha mask (~4px at 512px) to cover HiDPI/bilinear spread so settle_untouched
        # never triggers on overlay pixels spilling near square borders.
        out_h, out_w = alpha_u8.shape[:2]
        k_sz = max(5, int(round(max(out_h, out_w) / 51.2)) | 1)
        kernel = np.ones((k_sz, k_sz), dtype=np.uint8)
        dilated = cv2.dilate((alpha_u8 > 5).astype(np.uint8), kernel, iterations=1)
        dil_256 = cv2.resize(dilated, (256, 256), interpolation=cv2.INTER_AREA)
        sq_cov = dil_256.reshape(8, 32, 8, 32).mean(axis=(1, 3))
        touch_mask = sq_cov >= 0.004

        result = (alpha_u8, bgr_u8, touch_mask)
        self._cached_interior_key = cache_key
        self._cached_interior_result = result
        return result

    def set_board_detection(self, detection: BoardDetection | None) -> None:
        was_none = self._detection is None
        self._detection = detection
        if detection is None:
            self._analysis = None
            self._last_board_interior_sig = ("blank",)
            self.hide()
            return
        if not self._config.enabled:
            # Preserve self._analysis so toggling Overlay OFF -> ON restores arrows immediately
            self.hide()
            return
        if was_none and not self._paused_blank:
            self._cleared_for_scan = False
            self._last_board_interior_sig = self.board_interior_signature()
        old_geo = self.geometry()
        old_local = QRectF(self._board_local)
        filter_jitter = not was_none and self.isVisible()
        self._reposition_to_detection(detection, filter_jitter)
        if not self.isVisible():
            self.show()
            self.update()
        elif was_none or self.geometry() != old_geo or self._board_local != old_local:
            self.update()

    def set_analysis(self, analysis: AnalysisResult | None, repaint_now: bool = False) -> bool:
        """Update displayed analysis atomically. Returns True if board-interior drawings changed."""
        prev_sig = self._last_board_interior_sig
        was_cleared = self._cleared_for_scan
        self._analysis = analysis
        line = analysis.best_line if analysis is not None else None
        if line is not None:
            self._target_white_ratio = max(0.03, min(0.97, line.win_probability_white()))
        can_anim = (
            line is not None
            and self._config.enabled
            and self._config.show_eval_bar
            and not self._paused_blank
            and self._detection is not None
        )
        if can_anim and self._display_white_ratio != self._target_white_ratio:
            self._motion.aim(self._display_white_ratio, self._target_white_ratio)
            if not self._anim_timer.isActive():
                self._anim_timer.start()
        else:
            self._finish_eval_animation()
        if self._paused_blank:
            return False
        self._cleared_for_scan = False
        new_sig = self.board_interior_signature()
        interior_changed = was_cleared or (new_sig != prev_sig)
        self._last_board_interior_sig = new_sig
        if self._config.enabled and self._detection is not None:
            if not self.isVisible():
                self.show()
            elif not interior_changed and (self._eval_only or not self._config.show_move_pill):
                # Score changes invalidate only the narrow eval strip.
                if self._config.show_eval_bar:
                    self.update(self._eval_bar_dirty_rect())
                return False
            else:
                _raise_win32_topmost(int(self.winId()))
            if repaint_now and self.isVisible():
                self.repaint()
            else:
                self.update()
        return interior_changed

    def clear_drawings(self) -> None:
        """Synchronously blank the overlay to pure alpha=0 for unobstructed clean screen capture."""
        self._cleared_for_scan = True
        self._last_board_interior_sig = ("blank",)
        if self.isVisible():
            self.repaint()

    def _eval_bar_rect(self, board: QRectF) -> QRectF:
        left = board.right() + _EVAL_GAP if self._eval_on_right else board.left() - _EVAL_GAP - _EVAL_WIDTH
        return QRectF(max(1.0, left), board.top(), _EVAL_WIDTH, board.height())

    def _eval_bar_dirty_rect(self) -> QRect:
        return self._eval_bar_rect(self._board_local).adjusted(-2, -2, 2, 2).toAlignedRect()

    def _step_eval_anim(self) -> None:
        if not self._config.show_eval_bar or not self._config.enabled or not self.isVisible():
            self._finish_eval_animation()
            return
        self._display_white_ratio = self._motion.sample()
        if self._display_white_ratio == self._target_white_ratio:
            self._anim_timer.stop()
        if not self._cleared_for_scan:
            self.update(self._eval_bar_dirty_rect())

    def _reposition_to_detection(self, det: BoardDetection, filter_jitter: bool = False) -> None:
        mapper = ScreenCoordinateMapper.from_qt_screens(QGuiApplication.screens())
        lx, ly, lw, lh, _dpr, mon = mapper.physical_to_logical_with_monitor(
            det.rect.left, det.rect.top, det.rect.width, det.rect.height
        )
        # Compare with the last applied bounds. Consecutive detections can drift by
        # less than the threshold on every frame, or the monitor scale can change.
        if (
            filter_jitter
            and self._positioned_rect is not None
            and self._positioned_monitor == mon
            and det.rect.is_close_to(self._positioned_rect, pos_tol=0.35, size_tol=0.35)
        ):
            return
        self._positioned_rect, self._positioned_monitor = det.rect, mon

        min_pill_w = 152.0 if self._config.show_move_pill else 0.0
        extra_horiz = max(0.0, (min_pill_w - lw) * 0.5)

        margin_left = max(26.0 if self._config.show_eval_bar else 10.0, 10.0 + extra_horiz)
        margin_right = max(10.0, 10.0 + extra_horiz)
        eval_space = _EVAL_GAP + _EVAL_WIDTH + 1.0  # Include the outer stroke.
        self._eval_on_right = (
            self._config.show_eval_bar
            and mon is not None
            and lx - mon.logical_left < eval_space
            and mon.logical_right - (lx + lw) >= eval_space
        )
        if self._eval_on_right:
            margin_left, margin_right = margin_right, margin_left
        pill_h = 34.0 if self._config.show_move_pill else 10.0

        if mon is not None:
            mon_top = mon.logical_top
        elif QGuiApplication.primaryScreen() is not None:
            mon_top = float(QGuiApplication.primaryScreen().geometry().top())
        else:
            mon_top = 0.0
        self._pill_above = (ly - mon_top) >= pill_h + 4.0
        pill_space = _PILL_HEIGHT + _PILL_GAP + 1.0
        if mon is not None and self._config.show_move_pill and mon.logical_bottom - (ly + lh) < pill_space:
            self._pill_above = (ly - mon_top) >= pill_space

        margin_top = pill_h if self._pill_above else 10.0
        margin_bottom = 10.0 if self._pill_above else pill_h

        win_x = int(math.floor(lx - margin_left))
        win_y = int(math.floor(ly - margin_top))
        win_w = max(32, int(math.ceil(lw + margin_left + margin_right + (lx - margin_left - win_x))))
        win_h = max(32, int(math.ceil(lh + margin_top + margin_bottom + (ly - margin_top - win_y))))

        self._board_local = QRectF(lx - win_x, ly - win_y, lw, lh)
        target_geo = QRect(win_x, win_y, win_w, win_h)
        if self.geometry() != target_geo:
            self.setGeometry(target_geo)

    def _paint_board_interior(self, painter: QPainter, brect: QRectF, analysis: AnalysisResult) -> None:
        """Render square highlights, threat reply arrow, and best move arrows inside `brect`."""
        sw = brect.width() / 8.0
        sh = brect.height() / 8.0
        white_at_bottom = analysis.white_at_bottom
        primary = next((ln for ln in analysis.lines if ln.rank == self._selected_rank), analysis.lines[0])
        lines: list[EngineLine] = [primary]
        for ln in analysis.lines:
            if ln.rank != primary.rank and len(lines) < self._config.num_arrows:
                lines.append(ln)

        if self._config.show_square_highlights and primary.best_uci:
            try:
                (fr, fc), (tr, tc) = uci_to_grid_coords(primary.best_uci, white_at_bottom)
                p_rgb = ARROW_RANK_COLORS[min(primary.rank - 1, len(ARROW_RANK_COLORS) - 1)]
                self._draw_square_highlight(
                    painter,
                    QRectF(brect.left() + fc * sw, brect.top() + fr * sh, sw, sh),
                    p_rgb,
                    is_dest=False,
                )
                self._draw_square_highlight(
                    painter,
                    QRectF(brect.left() + tc * sw, brect.top() + tr * sh, sw, sh),
                    p_rgb,
                    is_dest=True,
                )
            except ValueError:
                pass

        if self._config.show_threat_arrow and primary.ponder_uci:
            try:
                (fr, fc), (tr, tc) = uci_to_grid_coords(primary.ponder_uci, white_at_bottom)
                self._draw_move_arrow(
                    painter,
                    brect,
                    (fr, fc),
                    (tr, tc),
                    rgb=THREAT_ARROW_COLOR,
                    thickness=min(sw, sh) * 0.12,
                    alpha_scale=0.72,
                    dashed=False,
                    with_glow=False,
                    use_knight_l=self._config.knight_l_arrows,
                    classic_style=(self._config.arrow_style == "classic"),
                )
            except ValueError:
                pass

        draw_order = sorted(lines, key=lambda ln: (ln.rank == primary.rank, -ln.rank))
        for line in draw_order:
            if not line.best_uci:
                continue
            try:
                (fr, fc), (tr, tc) = uci_to_grid_coords(line.best_uci, white_at_bottom)
            except ValueError:
                continue
            is_top = line.rank == primary.rank
            rgb = ARROW_RANK_COLORS[min(line.rank - 1, len(ARROW_RANK_COLORS) - 1)]
            thickness = min(sw, sh) * (0.18 if is_top else 0.125)
            alpha_scale = 0.94 if is_top else 0.62
            self._draw_move_arrow(
                painter,
                brect,
                (fr, fc),
                (tr, tc),
                rgb=rgb,
                thickness=thickness,
                alpha_scale=alpha_scale,
                dashed=False,
                with_glow=(self._config.arrow_style == "glow" and is_top),
                use_knight_l=self._config.knight_l_arrows,
                classic_style=(self._config.arrow_style == "classic"),
            )

    def paintEvent(self, _event) -> None:
        if self._cleared_for_scan or not self._config.enabled or self._detection is None:
            return
        if self._board_local.width() < 32 or self._board_local.height() < 32:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        painter.setOpacity(self._config.opacity)

        brect = self._board_local

        if self._eval_only:
            analysis = self._analysis
            if self._config.show_eval_bar and analysis and analysis.lines:
                self._draw_docked_eval_bar(painter, brect, analysis.lines[0], analysis.white_at_bottom)
            painter.end()
            return

        if self._config.show_corner_brackets:
            self._draw_corner_brackets(painter, brect)

        analysis = self._analysis
        if analysis is not None and analysis.lines:
            white_at_bottom = analysis.white_at_bottom
            primary = next((ln for ln in analysis.lines if ln.rank == self._selected_rank), analysis.lines[0])

            # Render all board-interior graphics onto a single cached offscreen layer blitted at
            # (opacity * BOARD_INTERIOR_MAX_ALPHA) so overlapping arrows/glow/highlights never
            # stack to alpha=255 and underlying chess pieces always remain crisp & unblendable!
            dpr = max(1.0, float(self.devicePixelRatioF()))
            lw_px = max(64, int(round(brect.width() * dpr)))
            lh_px = max(64, int(round(brect.height() * dpr)))
            layer_img = self._get_paint_layer_image(lw_px, lh_px, analysis)

            painter.save()
            painter.setOpacity(self._config.opacity * BOARD_INTERIOR_MAX_ALPHA)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            painter.drawImage(brect, layer_img)
            painter.restore()

            if self._config.show_eval_bar:
                self._draw_docked_eval_bar(painter, brect, analysis.lines[0], white_at_bottom)

            if self._config.show_move_pill:
                self._draw_move_pill(painter, brect, primary, analysis.depth)

        painter.end()

    def _draw_corner_brackets(self, painter: QPainter, brect: QRectF) -> None:
        arm = max(10.0, min(22.0, brect.width() * 0.045))
        # Keep brackets strictly outside brect (pad=3.5 > half pen width 2.1) so corner squares stay 100% clean
        pad = 3.5
        l, t, r, b = brect.left() - pad, brect.top() - pad, brect.right() + pad, brect.bottom() + pad

        for col, width in ((QColor(0, 0, 0, 120), 4.2), (QColor(16, 185, 129, 215), 2.2)):
            pen = QPen(col, width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            painter.drawLine(QPointF(l, t + arm), QPointF(l, t))
            painter.drawLine(QPointF(l, t), QPointF(l + arm, t))
            painter.drawLine(QPointF(r - arm, t), QPointF(r, t))
            painter.drawLine(QPointF(r, t), QPointF(r, t + arm))
            painter.drawLine(QPointF(l, b - arm), QPointF(l, b))
            painter.drawLine(QPointF(l, b), QPointF(l + arm, b))
            painter.drawLine(QPointF(r - arm, b), QPointF(r, b))
            painter.drawLine(QPointF(r, b), QPointF(r, b - arm))

    def _draw_square_highlight(
        self,
        painter: QPainter,
        cell: QRectF,
        rgb: tuple[int, int, int],
        is_dest: bool,
    ) -> None:
        inset = max(1.5, min(cell.width(), cell.height()) * 0.045)
        inner = cell.adjusted(inset, inset, -inset, -inset)
        radius = max(3.0, min(cell.width(), cell.height()) * 0.10)

        fill_alpha = 42 if is_dest else 28
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(rgb[0], rgb[1], rgb[2], fill_alpha))
        painter.drawRoundedRect(inner, radius, radius)

        if self._config.arrow_style == "glow":
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(rgb[0], rgb[1], rgb[2], 70), 5.5))
            painter.drawRoundedRect(inner, radius, radius)

        border_w = 3.0 if is_dest else 2.2
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(rgb[0], rgb[1], rgb[2], 235 if is_dest else 185), border_w))
        painter.drawRoundedRect(inner, radius, radius)

    @staticmethod
    def _build_straight_arrow_path(p0: QPointF, end: QPointF, thickness: float) -> QPainterPath:
        """Build ONE unified, smooth closed arrow silhouette (rounded Bezier tail + shaft + head)
        with zero overlapping seams or alpha-stacking between shaft and arrowhead."""
        dx = end.x() - p0.x()
        dy = end.y() - p0.y()
        dist = math.hypot(dx, dy)
        if dist < 4.0:
            return QPainterPath()
        ux, uy = dx / dist, dy / dist
        px, py = -uy, ux
        hw = thickness * 0.5
        head_len = max(thickness * 2.1, min(dist * 0.42, thickness * 2.6))
        head_hw = thickness * 1.38
        neck_depth = min(head_len * 0.84, max(0.0, dist - hw * 0.5))
        kappa = 0.5522847498

        tip = end
        left_w = QPointF(end.x() - ux * head_len + px * head_hw, end.y() - uy * head_len + py * head_hw)
        right_w = QPointF(end.x() - ux * head_len - px * head_hw, end.y() - uy * head_len - py * head_hw)
        neck_l = QPointF(end.x() - ux * neck_depth + px * hw, end.y() - uy * neck_depth + py * hw)
        neck_r = QPointF(end.x() - ux * neck_depth - px * hw, end.y() - uy * neck_depth - py * hw)
        tail_l = QPointF(p0.x() + px * hw, p0.y() + py * hw)
        tail_r = QPointF(p0.x() - px * hw, p0.y() - py * hw)
        tail_tip = QPointF(p0.x() - ux * hw, p0.y() - uy * hw)

        path = QPainterPath()
        path.moveTo(tip)
        path.lineTo(left_w)
        path.lineTo(neck_l)
        path.lineTo(tail_l)
        # C2-smooth cubic Bezier semicircular tail cap at any orientation
        path.cubicTo(
            QPointF(tail_l.x() - ux * hw * kappa, tail_l.y() - uy * hw * kappa),
            QPointF(tail_tip.x() + px * hw * kappa, tail_tip.y() + py * hw * kappa),
            tail_tip,
        )
        path.cubicTo(
            QPointF(tail_tip.x() - px * hw * kappa, tail_tip.y() - py * hw * kappa),
            QPointF(tail_r.x() - ux * hw * kappa, tail_r.y() - uy * hw * kappa),
            tail_r,
        )
        path.lineTo(neck_r)
        path.lineTo(right_w)
        path.closeSubpath()
        return path

    @classmethod
    def _build_bent_arrow_path(
        cls, p0: QPointF, elbow: QPointF, end: QPointF, thickness: float
    ) -> QPainterPath:
        """Build ONE unified, smooth rounded-bend Knight L-arrow silhouette with zero seams."""
        dx1, dy1 = elbow.x() - p0.x(), elbow.y() - p0.y()
        d1 = math.hypot(dx1, dy1)
        dx2, dy2 = end.x() - elbow.x(), end.y() - elbow.y()
        d2 = math.hypot(dx2, dy2)
        if d1 < 2.0 or d2 < 4.0:
            return cls._build_straight_arrow_path(p0, end, thickness)
        ux1, uy1 = dx1 / d1, dy1 / d1
        ux2, uy2 = dx2 / d2, dy2 / d2
        px2, py2 = -uy2, ux2
        hw = thickness * 0.5
        head_len = max(thickness * 2.0, min(d2 * 0.55, thickness * 2.45))
        head_hw = thickness * 1.38
        neck_depth = head_len * 0.84
        bend_r = min(thickness * 0.95, d1 * 0.38, max(0.0, d2 - neck_depth) * 0.50)

        center = QPainterPath()
        center.moveTo(p0)
        if bend_r >= 2.0:
            eb1 = QPointF(elbow.x() - ux1 * bend_r, elbow.y() - uy1 * bend_r)
            eb2 = QPointF(elbow.x() + ux2 * bend_r, elbow.y() + uy2 * bend_r)
            center.lineTo(eb1)
            center.quadTo(elbow, eb2)
        else:
            center.lineTo(elbow)
        center.lineTo(QPointF(end.x() - ux2 * (head_len * 0.72), end.y() - uy2 * (head_len * 0.72)))

        stroker = QPainterPathStroker()
        stroker.setWidth(thickness)
        stroker.setCapStyle(Qt.PenCapStyle.FlatCap)
        stroker.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        shaft = stroker.createStroke(center)

        tail_cap = QPainterPath()
        tail_cap.addEllipse(p0, hw, hw)

        head = QPainterPath()
        head.moveTo(end)
        head.lineTo(QPointF(end.x() - ux2 * head_len + px2 * head_hw, end.y() - uy2 * head_len + py2 * head_hw))
        head.lineTo(QPointF(end.x() - ux2 * neck_depth, end.y() - uy2 * neck_depth))
        head.lineTo(QPointF(end.x() - ux2 * head_len - px2 * head_hw, end.y() - uy2 * head_len - py2 * head_hw))
        head.closeSubpath()

        return shaft.united(tail_cap).united(head).simplified()

    @staticmethod
    def _paint_unified_arrow(
        painter: QPainter,
        arrow_path: QPainterPath,
        p0: QPointF,
        end: QPointF,
        rgb: tuple[int, int, int],
        alpha_scale: float,
        with_glow: bool,
        classic_style: bool,
    ) -> None:
        """Paint a unified arrow path with exterior-only glow/shadow and zero internal seams."""
        if arrow_path.isEmpty():
            return
        a_main = min(194, int(round((178 if classic_style else 198) * alpha_scale)))
        painter.setPen(Qt.PenStyle.NoPen)

        if with_glow:
            # Feathered two-step exterior halo strictly outside the unified silhouette
            for halo_w, halo_a in ((9.5, 22), (4.8, 38)):
                gs = QPainterPathStroker()
                gs.setWidth(halo_w)
                gs.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                gs.setCapStyle(Qt.PenCapStyle.RoundCap)
                glow_out = gs.createStroke(arrow_path).subtracted(arrow_path)
                painter.setBrush(QColor(rgb[0], rgb[1], rgb[2], int(halo_a * alpha_scale)))
                painter.drawPath(glow_out)

        if not classic_style:
            shadow = QPainterPath(arrow_path)
            shadow.translate(0.0, 1.5)
            shadow_out = shadow.subtracted(arrow_path)
            painter.setBrush(QColor(6, 10, 18, int((48 if with_glow else 68) * alpha_scale)))
            painter.drawPath(shadow_out)

        if not classic_style:
            grad = QLinearGradient(p0, end)
            grad.setColorAt(0.0, QColor(rgb[0], rgb[1], rgb[2], int(a_main * 0.78)))
            grad.setColorAt(1.0, QColor(rgb[0], rgb[1], rgb[2], a_main))
            painter.setBrush(QBrush(grad))
        else:
            painter.setBrush(QColor(rgb[0], rgb[1], rgb[2], a_main))
        painter.drawPath(arrow_path)

    def _draw_move_arrow(
        self,
        painter: QPainter,
        brect: QRectF,
        from_rc: tuple[int, int],
        to_rc: tuple[int, int],
        rgb: tuple[int, int, int],
        thickness: float,
        alpha_scale: float = 0.92,
        dashed: bool = False,
        with_glow: bool = True,
        use_knight_l: bool = True,
        classic_style: bool = False,
    ) -> None:
        sw = brect.width() / 8.0
        sh = brect.height() / 8.0
        fr, fc = from_rc
        tr, tc = to_rc
        start = QPointF(brect.left() + (fc + 0.5) * sw, brect.top() + (fr + 0.5) * sh)
        end = QPointF(brect.left() + (tc + 0.5) * sw, brect.top() + (tr + 0.5) * sh)
        tail_inset = min(sw, sh) * 0.16

        dr = tr - fr
        dc = tc - fc
        is_knight = (abs(dr) == 2 and abs(dc) == 1) or (abs(dr) == 1 and abs(dc) == 2)

        if is_knight and use_knight_l:
            elbow = QPointF(start.x(), end.y()) if abs(dr) == 2 else QPointF(end.x(), start.y())
            self._draw_bent_arrow(
                painter, start, elbow, end, tail_inset, rgb, thickness, alpha_scale, dashed, with_glow, classic_style
            )
            return

        dx = end.x() - start.x()
        dy = end.y() - start.y()
        dist = math.hypot(dx, dy)
        if dist < 4.0:
            return
        ux, uy = dx / dist, dy / dist
        p0 = QPointF(start.x() + ux * tail_inset, start.y() + uy * tail_inset)

        arrow_path = self._build_straight_arrow_path(p0, end, thickness)
        self._paint_unified_arrow(
            painter,
            arrow_path,
            p0,
            end,
            rgb=rgb,
            alpha_scale=alpha_scale,
            with_glow=(with_glow and not dashed),
            classic_style=classic_style,
        )

    def _draw_bent_arrow(
        self,
        painter: QPainter,
        start: QPointF,
        elbow: QPointF,
        end: QPointF,
        tail_inset: float,
        rgb: tuple[int, int, int],
        thickness: float,
        alpha_scale: float,
        dashed: bool,
        with_glow: bool,
        classic_style: bool,
    ) -> None:
        dx1 = elbow.x() - start.x()
        dy1 = elbow.y() - start.y()
        d1 = math.hypot(dx1, dy1)
        p0 = (
            QPointF(start.x() + (dx1 / d1) * tail_inset, start.y() + (dy1 / d1) * tail_inset)
            if d1 > tail_inset + 2.0
            else start
        )
        arrow_path = self._build_bent_arrow_path(p0, elbow, end, thickness)
        self._paint_unified_arrow(
            painter,
            arrow_path,
            p0,
            end,
            rgb=rgb,
            alpha_scale=alpha_scale,
            with_glow=(with_glow and not dashed),
            classic_style=classic_style,
        )

    def _draw_docked_eval_bar(
        self,
        painter: QPainter,
        brect: QRectF,
        line: EngineLine,
        white_at_bottom: bool,
    ) -> None:
        bar_rect = self._eval_bar_rect(brect)

        painter.save()
        clip = QPainterPath()
        clip.addRoundedRect(bar_rect, 5.0, 5.0)
        painter.setClipPath(clip)

        painter.fillRect(bar_rect, QColor(22, 27, 38, 235))
        white_h = bar_rect.height() * self._display_white_ratio
        if white_at_bottom:
            w_rect = QRectF(bar_rect.left(), bar_rect.bottom() - white_h, bar_rect.width(), white_h)
        else:
            w_rect = QRectF(bar_rect.left(), bar_rect.top(), bar_rect.width(), white_h)
        painter.fillRect(w_rect, QColor(240, 244, 248, 240))

        mid_y = bar_rect.center().y()
        painter.setPen(QPen(QColor(16, 185, 129, 200), 1.5))
        painter.drawLine(QPointF(bar_rect.left(), mid_y), QPointF(bar_rect.right(), mid_y))
        painter.restore()

        painter.setPen(QPen(QColor(15, 20, 30, 210), 1.2))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(bar_rect, 5.0, 5.0)

    def _draw_move_pill(
        self,
        painter: QPainter,
        brect: QRectF,
        line: EngineLine,
        depth: int,
    ) -> None:
        score_str = line.format_score()
        font = QFont("Segoe UI", 9 if brect.width() >= 180 else 8)
        font.setBold(True)
        painter.setFont(font)
        fm = painter.fontMetrics()

        full_text = f"{line.best_san}   {score_str}   d{depth}"
        max_avail = max(120.0, float(self.width()) - 8.0)
        text = full_text
        if float(fm.horizontalAdvance(text)) + 30.0 > max_avail:
            text = f"{line.best_san}  {score_str}"

        pill_w = min(max_avail, max(116.0, float(fm.horizontalAdvance(text)) + 32.0))
        px = max(4.0, min(float(self.width()) - pill_w - 4.0, brect.left() + (brect.width() - pill_w) * 0.5))
        py = brect.top() - _PILL_HEIGHT - _PILL_GAP if self._pill_above else brect.bottom() + _PILL_GAP
        pill_rect = QRectF(px, py, pill_w, _PILL_HEIGHT)

        painter.setPen(QPen(QColor(16, 185, 129, 195), 1.2))
        painter.setBrush(QColor(13, 18, 28, 232))
        painter.drawRoundedRect(pill_rect, 12.0, 12.0)

        dot_rgb = ARROW_RANK_COLORS[min(line.rank - 1, len(ARROW_RANK_COLORS) - 1)]
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(*dot_rgb, 245))
        painter.drawEllipse(QPointF(pill_rect.left() + 12.0, pill_rect.center().y()), 4.0, 4.0)

        painter.setPen(QColor(244, 247, 252))
        text_rect = pill_rect.adjusted(18.0, 0.0, -6.0, 0.0)
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignCenter, text)
