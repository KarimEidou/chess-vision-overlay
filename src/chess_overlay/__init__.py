"""Chess Vision Overlay — Real-time external screen chessboard analyzer and visual overlay."""

from __future__ import annotations

import os
import sys
from pathlib import Path

__version__ = "1.4.0"

_DLL_DIR_HANDLES: list[object] = []


def ensure_windows_dll_paths() -> None:
    """Register venv DLL directories on Windows so onnxruntime/native extensions load
    reliably even when imported standalone (before PySide6)."""
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return
    if _DLL_DIR_HANDLES:
        return
    prefix = Path(sys.prefix)
    for candidate in (prefix, prefix / "Scripts", prefix / "DLLs"):
        if candidate.is_dir():
            try:
                _DLL_DIR_HANDLES.append(os.add_dll_directory(str(candidate)))
            except OSError:
                pass


ensure_windows_dll_paths()
