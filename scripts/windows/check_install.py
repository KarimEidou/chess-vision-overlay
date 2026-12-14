"""Exercise the installed GUI, classifier and engine without touching a live board."""

import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import traceback


def check() -> None:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["QT_QPA_FONTDIR"] = str(Path(os.environ["WINDIR"]) / "Fonts")
    from chess_overlay import main
    from chess_overlay.config import get_default_pieces_dir
    from PySide6.QtSvg import QSvgRenderer
    import dxcam  # noqa: F401 - verify that the optional Windows backend loads
    import numpy as np

    root = Path(sys.executable).parent
    assert main.get_project_root() == root and sys.flags.isolated
    assert all(Path(entry).is_relative_to(root) for entry in sys.path)
    app = main.QApplication([])
    pieces = list(get_default_pieces_dir().glob("*.svg"))
    assert len(pieces) == 12 and all(QSvgRenderer(str(p)).isValid() for p in pieces)
    classifier = main.PieceClassifier(model_path=Path(main.get_default_model_path()))
    result = classifier.classify_board(np.zeros((256, 256, 3), dtype=np.uint8))
    assert len(result.grid) == 8 and len(result.grid[0]) == 8
    config = main.AppConfig()
    config.engine.use_movetime = False
    config.engine.depth = 10
    config.engine.multipv = 1
    config.vision.use_calibration = False
    with main.ExitStack() as cleanup:
        temp = cleanup.enter_context(TemporaryDirectory())
        engine = main.StockfishEngine(config.engine)
        cleanup.callback(engine.close)
        analysis = engine.analyze_sync("4kb1r/p2n1ppp/4q3/4p1B1/4P3/1Q6/PPP2PPP/2KR4 w k - 0 16")
        assert analysis.best_line and analysis.best_line.san_moves[:3] == ("Qb8+", "Nxb8", "Rd8#"), analysis
        capture = main.ScreenCapturer()
        cleanup.callback(capture.close_thread)
        controller = main.PipelineController(config, capture, main.BoardDetector(), classifier, engine)
        cleanup.callback(controller.stop)
        window = main.MainWindow(config, capture, controller, engine, Path(temp) / "config.json",
                                 enable_system_integrations=False)
        cleanup.callback(window.close)
        window.show()
        app.processEvents()
        assert not window.grab().isNull()


if __name__ == "__main__":
    try:
        check()
    except Exception:
        (Path(sys.executable).parent / "check-install.log").write_text(traceback.format_exc(), encoding="utf-8")
        sys.exit(1)
