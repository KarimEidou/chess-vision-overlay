"""Application entry point for Chess Vision Overlay with file logging and crash dialogs."""

from __future__ import annotations

import ctypes
import faulthandler
import logging
import sys
import threading
import traceback
from contextlib import ExitStack
from logging.handlers import RotatingFileHandler
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication, QMessageBox

from . import __version__
from .capture.screen_capture import ScreenCapturer
from .config import AppConfig, get_default_model_path, get_project_root
from .engine.stockfish_engine import StockfishEngine
from .pipeline.controller import PipelineController
from .ui.main_window import MainWindow
from .vision.board_detector import BoardDetector
from .vision.piece_classifier import PieceClassifier

logger = logging.getLogger(__name__)


def _setup_logging(cleanup: ExitStack) -> Path:
    log_path = get_project_root() / "chess_overlay.log"
    root = logging.getLogger()
    if root.handlers:
        return log_path
    handlers: list[logging.Handler] = []
    if sys.stderr is not None:
        handlers.append(logging.StreamHandler(sys.stderr))
    try:
        handlers.append(RotatingFileHandler(str(log_path), maxBytes=1_000_000, backupCount=2, encoding="utf-8"))
    except OSError:
        pass
    if not handlers:
        handlers.append(logging.NullHandler())
    cleanup.callback(root.setLevel, root.level)
    for handler in handlers:
        cleanup.callback(handler.close)
        cleanup.callback(root.removeHandler, handler)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
    )
    return log_path


def _show_fatal_dialog(title: str, message: str) -> None:
    app = QApplication.instance()
    if app is not None:
        try:
            QMessageBox.critical(None, title, message)
            return
        except Exception:
            pass
    if sys.platform == "win32":
        try:
            ctypes.windll.user32.MessageBoxW(0, message, title, 0x10)
        except Exception:
            pass


def main() -> int:
    # Keep logging active through the final exception handler, then release the
    # rotating file on Windows even when the host Python process stays alive.
    with ExitStack() as logging_cleanup:
        return _run_with_diagnostics(_setup_logging(logging_cleanup))


def _run_with_diagnostics(log_path: Path) -> int:

    def _excepthook(exc_type, exc_val, exc_tb) -> None:
        tb = "".join(traceback.format_exception(exc_type, exc_val, exc_tb))
        logger.critical("Unhandled exception:\n%s", tb)
        _show_fatal_dialog(
            "ChessVision Overlay Error",
            f"An unexpected error occurred:\n{exc_val}\n\nDetails were logged to:\n{log_path}",
        )

    def _thread_excepthook(args: threading.ExceptHookArgs) -> None:
        tb = "".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback))
        logger.critical("Unhandled thread exception (%s):\n%s", args.thread.name if args.thread else "?", tb)

    try:
        with ExitStack() as cleanup:
            # Keep the crash log open until the handler is disabled, including
            # early startup returns. Leave an existing host handler untouched.
            if not faulthandler.is_enabled():
                try:
                    crash_fh = open(get_project_root() / "chess_overlay_crash.log", "a", encoding="utf-8")
                    cleanup.callback(crash_fh.close)
                    faulthandler.enable(file=crash_fh, all_threads=True)
                    cleanup.callback(faulthandler.disable)
                except Exception:
                    logger.warning("Could not enable crash logging", exc_info=True)

            cleanup.callback(setattr, sys, "excepthook", sys.excepthook)
            cleanup.callback(setattr, threading, "excepthook", threading.excepthook)
            sys.excepthook = _excepthook
            threading.excepthook = _thread_excepthook
            return _run_application(cleanup)
    except Exception as exc:
        _excepthook(type(exc), exc, exc.__traceback__)
        return 1


def _run_application(cleanup: ExitStack) -> int:
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    if sys.platform == "win32":
        # Give the overlay its own taskbar group when launched by pythonw.exe.
        try:
            ct_shell = ctypes.OleDLL("shell32")
            ct_shell.SetCurrentProcessExplicitAppUserModelID(ctypes.c_wchar_p("ChessVision.Overlay"))
        except OSError:
            logger.warning("Could not set the taskbar application ID", exc_info=True)
    app = QApplication(sys.argv)
    app.setApplicationName("ChessVision Overlay")
    app.setApplicationVersion(__version__)
    app.setOrganizationName("ChessVision")
    logger.info("Starting ChessVision Overlay v%s", __version__)
    app.setFont(QFont("Segoe UI", 9))
    # Keep app running in System Tray when the user hides the HUD (Alt+H)
    app.setQuitOnLastWindowClosed(False)

    config = AppConfig.load()
    model_path = Path(get_default_model_path())
    if not model_path.exists():
        _show_fatal_dialog(
            "Model Not Found",
            f"Piece classification model not found at:\n{model_path}\n\n"
            "Run scripts/train_piece_model.py to build the ONNX model.",
        )
        return 1

    try:
        classifier = PieceClassifier(model_path=model_path)
    except Exception as exc:
        logger.exception("Failed to load piece classifier")
        _show_fatal_dialog("Classifier Error", f"Failed to load ONNX classifier:\n{exc}")
        return 1

    capturer = ScreenCapturer()
    cleanup.callback(capturer.close_thread)
    detector = BoardDetector(min_board_px=160)
    engine = StockfishEngine(config.engine)
    cleanup.callback(engine.close)
    controller = PipelineController(
        config=config,
        capturer=capturer,
        detector=detector,
        classifier=classifier,
        engine=engine,
    )
    cleanup.callback(controller.stop)

    window = MainWindow(
        config=config,
        capturer=capturer,
        controller=controller,
        engine=engine,
    )
    try:
        window.show()
        controller.start()
        return int(app.exec())
    except BaseException:
        # A failed start or interrupted event loop bypasses the normal
        # close event that unregisters global shortcuts and hides the tray.
        window.close()
        raise


if __name__ == "__main__":
    sys.exit(main())
