"""Modern PySide6 desktop dashboard and transparent click-through screen overlay."""

from .eval_bar import EvalBarWidget
from .hotkeys import GlobalHotkeyManager
from .main_window import MainWindow
from .mini_board import MiniBoardWidget
from .overlay_window import OverlayWindow
from .region_selector import RegionSelectorOverlay

__all__ = [
    "EvalBarWidget",
    "GlobalHotkeyManager",
    "MainWindow",
    "MiniBoardWidget",
    "OverlayWindow",
    "RegionSelectorOverlay",
]
