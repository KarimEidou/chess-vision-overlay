"""Settings recovery and application lifetime checks isolated from the desktop."""

from contextlib import ExitStack
import logging
from pathlib import Path
from unittest.mock import Mock

import pytest

from chess_overlay import main as entry
from chess_overlay.config import AppConfig
from chess_overlay.models import EngineLine


def test_logging_releases_the_file_without_closing_host_handlers(tmp_path, monkeypatch):
    monkeypatch.setattr(entry, "get_project_root", lambda: tmp_path)
    monkeypatch.setattr(logging.root, "handlers", [])
    original_level = logging.root.level
    with ExitStack() as cleanup:
        log = entry._setup_logging(cleanup)
        handler = next(h for h in logging.root.handlers if isinstance(h, logging.FileHandler))
        stream = handler.stream
        assert not stream.closed
    assert stream.closed and not logging.root.handlers and logging.root.level == original_level
    log.unlink()

    host = logging.NullHandler()
    logging.root.addHandler(host)
    with ExitStack() as cleanup:
        entry._setup_logging(cleanup)
    assert logging.root.handlers == [host] and not log.exists()


@pytest.mark.parametrize("field", ["depth", "unknown"])
def test_oversized_json_integer_does_not_reset_other_preferences(tmp_path, field):
    path = tmp_path / "settings.json"
    path.write_text(
        '{"ui":{"global_hotkeys":false,"window_y":-77},"engine":{"' + field + '":' + "9" * 5000 + "}}",
        encoding="utf-8",
    )
    config = AppConfig.load(path)
    assert config.ui.global_hotkeys is False
    assert config.ui.window_y == -77
    assert config.engine.depth == AppConfig().engine.depth


@pytest.mark.parametrize("blocked, expected", [("custom.exe", "stockfish.exe"), ("stockfish.exe", "custom.exe")])
def test_inaccessible_engine_does_not_reset_settings(tmp_path, monkeypatch, blocked, expected):
    path = tmp_path / "settings.json"
    path.write_text('{"engine":{"stockfish_path":"custom.exe"},"ui":{"global_hotkeys":false}}', encoding="utf-8")
    is_file = Path.is_file

    def check_file(candidate):
        if candidate.name == blocked:
            raise PermissionError("denied")
        return candidate.name == expected or is_file(candidate)

    monkeypatch.setattr(Path, "is_file", check_file)
    config = AppConfig.load(path)
    assert config.ui.global_hotkeys is False
    assert Path(config.engine.stockfish_path).name == expected


@pytest.mark.parametrize("score, label", [(10**309, ">+999"), (-(10**309), "<-999"), (1234, "+12.3")])
def test_extreme_engine_scores_have_bounded_labels(score, label):
    line = EngineLine(1, ("e2e4",), ("e4",), score, None, 4)
    assert line.format_score() == label
    assert line.score_cp == score


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    """Replace process globals, Qt and every system-facing component."""
    mocks = Mock()
    for name in (
        "sys", "threading", "ctypes", "faulthandler", "_setup_logging", "_show_fatal_dialog",
        "QApplication", "QFont", "AppConfig", "PieceClassifier", "ScreenCapturer",
        "BoardDetector", "StockfishEngine", "PipelineController", "MainWindow",
    ):
        monkeypatch.setattr(entry, name, getattr(mocks, name))
    mocks.sys.platform = "win32"
    mocks.sys.argv = ["chessvision"]
    mocks.faulthandler.is_enabled.return_value = False
    mocks.QApplication.return_value.exec.return_value = 7
    model = tmp_path / "model.onnx"
    model.touch()
    monkeypatch.setattr(entry, "get_project_root", lambda: tmp_path)
    monkeypatch.setattr(entry, "get_default_model_path", lambda: str(model))
    return mocks


@pytest.mark.parametrize("missing", [True, False])
def test_early_exit_restores_handlers_and_closes_crash_log(runtime, tmp_path, missing):
    original_hooks = runtime.sys.excepthook, runtime.threading.excepthook
    if missing:
        (tmp_path / "model.onnx").unlink()
    else:
        runtime.PieceClassifier.side_effect = RuntimeError("invalid model")

    assert entry.main() == 1
    runtime._show_fatal_dialog.assert_called_once()
    runtime.ScreenCapturer.assert_not_called()
    assert (runtime.sys.excepthook, runtime.threading.excepthook) == original_hooks
    runtime.faulthandler.disable.assert_called_once_with()
    assert runtime.faulthandler.enable.call_args.kwargs["file"].closed


@pytest.mark.parametrize("failure", ["controller", "start", "exec", "stop", None])
def test_application_releases_acquired_resources_even_on_failure(runtime, failure):
    controller = runtime.PipelineController.return_value
    if failure:
        stages = {
            "controller": runtime.PipelineController,
            "start": controller.start,
            "exec": runtime.QApplication.return_value.exec,
            "stop": controller.stop,
        }
        stages[failure].side_effect = RuntimeError(failure)

    assert entry.main() == (1 if failure else 7)
    assert runtime._show_fatal_dialog.call_count == int(bool(failure))
    assert controller.stop.call_count == int(failure != "controller")
    runtime.StockfishEngine.return_value.close.assert_called_once_with()
    runtime.ScreenCapturer.return_value.close_thread.assert_called_once_with()
    assert runtime.MainWindow.return_value.close.call_count == int(failure in ("start", "exec"))
    runtime.faulthandler.disable.assert_called_once_with()
    assert runtime.faulthandler.enable.call_args.kwargs["file"].closed


def test_keyboard_interrupt_triggers_cleanup_and_propagates(runtime):
    runtime.QApplication.return_value.exec.side_effect = KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        entry.main()
    runtime._show_fatal_dialog.assert_not_called()
    runtime.MainWindow.return_value.close.assert_called_once_with()
    runtime.PipelineController.return_value.stop.assert_called_once_with()
    runtime.StockfishEngine.return_value.close.assert_called_once_with()
    runtime.ScreenCapturer.return_value.close_thread.assert_called_once_with()


def test_unavailable_fault_handler_does_not_leak_file_or_prevent_start(runtime):
    runtime.faulthandler.enable.side_effect = RuntimeError("unavailable")
    assert entry.main() == 7
    runtime.faulthandler.disable.assert_not_called()
    assert runtime.faulthandler.enable.call_args.kwargs["file"].closed


def test_existing_fault_handler_is_left_alone(runtime):
    runtime.faulthandler.is_enabled.return_value = True
    assert entry.main() == 7
    runtime.faulthandler.enable.assert_not_called()
    runtime.faulthandler.disable.assert_not_called()
