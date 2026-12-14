"""64-bit-safe Windows global hotkey listener backed by RegisterHotKey + Qt native event filter."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import logging
import sys

from PySide6.QtCore import QAbstractNativeEventFilter, QObject, QThread, Qt, Signal
from PySide6.QtWidgets import QApplication, QWidget

logger = logging.getLogger(__name__)

WM_HOTKEY = 0x0312
MOD_ALT = 0x0001
MOD_NOREPEAT = 0x4000

HOTKEY_TOGGLE_HUD = 101      # Alt + H
HOTKEY_TOGGLE_OVERLAY = 102  # Alt + O
HOTKEY_TOGGLE_COMPACT = 103  # Alt + M
HOTKEY_TOGGLE_PAUSE = 104    # Alt + P
HOTKEY_AUTOPLAY = 106
HOTKEY_FORCE_RESCAN = 105    # Alt + R

_HOTKEY_SPECS: tuple[tuple[int, int, int, str], ...] = (
    (HOTKEY_TOGGLE_HUD, MOD_ALT | MOD_NOREPEAT, ord("H"), "Alt+H"),
    (HOTKEY_TOGGLE_OVERLAY, MOD_ALT | MOD_NOREPEAT, ord("O"), "Alt+O"),
    (HOTKEY_TOGGLE_COMPACT, MOD_ALT | MOD_NOREPEAT, ord("M"), "Alt+M"),
    (HOTKEY_TOGGLE_PAUSE, MOD_ALT | MOD_NOREPEAT, ord("P"), "Alt+P"),
    (HOTKEY_AUTOPLAY, MOD_ALT | MOD_NOREPEAT, ord("A"), "Alt+A"),
    (HOTKEY_FORCE_RESCAN, MOD_ALT | MOD_NOREPEAT, ord("R"), "Alt+R"),
)
# WM_HOTKEY carries the virtual key in the high word and modifiers in the low word.
_HOTKEY_PARAMS = {hk_id: (vk << 16) | (mods & ~MOD_NOREPEAT) for hk_id, mods, vk, _ in _HOTKEY_SPECS}

_USER32 = None
if sys.platform == "win32":
    _USER32 = ctypes.WinDLL("user32", use_last_error=True)
    _USER32.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
    _USER32.RegisterHotKey.restype = wintypes.BOOL
    _USER32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
    _USER32.UnregisterHotKey.restype = wintypes.BOOL


class _WinHotKeyFilter(QAbstractNativeEventFilter):
    def __init__(self, on_hotkey_id) -> None:
        super().__init__()
        self._on_hotkey_id = on_hotkey_id

    def nativeEventFilter(self, event_type, message):
        if sys.platform != "win32":
            return False, 0
        try:
            et = bytes(event_type)
        except Exception:
            et = b""
        if et not in (b"windows_generic_MSG", b"windows_dispatcher_MSG"):
            return False, 0
        try:
            addr = int(message)
            if addr == 0:
                return False, 0
            msg = ctypes.cast(addr, ctypes.POINTER(wintypes.MSG)).contents
            if msg.message == WM_HOTKEY:
                hk_id = int(msg.wParam)
                if _HOTKEY_PARAMS.get(hk_id) == (int(msg.lParam) & ~MOD_NOREPEAT):
                    return self._on_hotkey_id(msg.hWnd, hk_id), 0
        except Exception:
            pass
        return False, 0


class GlobalHotkeyManager(QObject):
    """Registers system-wide Windows hotkeys on a dedicated hidden HWND so WM_HOTKEY
    remains reliable even during modal UI loops (tray menus, drags, dialogs)."""

    toggle_hud = Signal()
    toggle_overlay = Signal()
    toggle_compact = Signal()
    toggle_pause = Signal()
    force_rescan = Signal()
    toggle_autoplay = Signal()

    def __init__(self, app, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._app = app
        self._registered_ids: list[int] = []
        self._filter = _WinHotKeyFilter(self._dispatch)
        self._installed = False
        self._hotkey_sink: QWidget | None = None
        self._sink_hwnd: int | None = None

    @property
    def sink_hwnd(self) -> int | None:
        return self._sink_hwnd

    def _ensure_sink_hwnd(self) -> int | None:
        if self._hotkey_sink is None and QApplication.instance() is not None:
            sink = QWidget()
            sink.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
            sink.setWindowTitle("ChessVisionHotkeySink")
            self._hotkey_sink = sink
        if self._hotkey_sink is not None:
            try:
                hwnd = int(self._hotkey_sink.winId())
                self._sink_hwnd = hwnd if hwnd != 0 else None
            except Exception:
                self._sink_hwnd = None
        return self._sink_hwnd

    def register_all(self, autoplay: bool = False) -> list[str]:
        """Register all hotkeys against a dedicated hidden HWND. Returns registered labels."""
        if sys.platform != "win32" or _USER32 is None:
            return []
        self.unregister_all()
        if self._app is None:
            return []
        try:
            hwnd = self._ensure_sink_hwnd()
            # Passing NULL to RegisterHotKey would bind shortcuts to the entire thread.
            if not hwnd:
                self.unregister_all()
                return []
            self._app.installNativeEventFilter(self._filter)
            self._installed = True
        except RuntimeError as exc:
            logger.warning("Failed to initialize global hotkeys: %s", exc)
            self.unregister_all()
            return []

        active: list[str] = []
        for hk_id, mods, vk, label in _HOTKEY_SPECS:
            if hk_id == HOTKEY_AUTOPLAY and not autoplay:
                continue
            try:
                ok = bool(_USER32.RegisterHotKey(hwnd, hk_id, mods, vk))
                if ok:
                    self._registered_ids.append(hk_id)
                    active.append(label)
                else:
                    err = ctypes.get_last_error()
                    logger.warning("Global hotkey %s could not be registered (Win32 error %d).", label, err)
            except Exception as exc:
                logger.warning("Failed to register hotkey %s: %s", label, exc)
        return active

    def unregister_all(self) -> None:
        # register_all also comes through here before creating or changing the sink.
        if QThread.currentThread() != self.thread():
            raise RuntimeError("Manage hotkeys on the owning Qt thread")
        if sys.platform == "win32" and _USER32 is not None:
            for hk_id in self._registered_ids:
                try:
                    _USER32.UnregisterHotKey(self._sink_hwnd, hk_id)
                except Exception:
                    pass
        self._registered_ids.clear()
        if self._installed and self._app is not None:
            try:
                self._app.removeNativeEventFilter(self._filter)
            except Exception:
                pass
            self._installed = False
        if self._hotkey_sink is not None:
            try:
                self._hotkey_sink.close()
                self._hotkey_sink.deleteLater()
            except Exception:
                pass
            self._hotkey_sink = None
        self._sink_hwnd = None

    def _dispatch(self, hwnd: int | None, hk_id: int) -> bool:
        # The native event filter sees messages for every window on the UI thread.
        # A reused ID, a registration failure or a queued old event must never start autoplay.
        if not hwnd or hwnd != self._sink_hwnd or hk_id not in self._registered_ids:
            return False
        if hk_id == HOTKEY_TOGGLE_HUD:
            self.toggle_hud.emit()
        elif hk_id == HOTKEY_TOGGLE_OVERLAY:
            self.toggle_overlay.emit()
        elif hk_id == HOTKEY_TOGGLE_COMPACT:
            self.toggle_compact.emit()
        elif hk_id == HOTKEY_TOGGLE_PAUSE:
            self.toggle_pause.emit()
        elif hk_id == HOTKEY_AUTOPLAY:
            self.toggle_autoplay.emit()
        elif hk_id == HOTKEY_FORCE_RESCAN:
            self.force_rescan.emit()
        return True
