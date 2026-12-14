"""Offscreen regressions for overlay updates and per-monitor region selection."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QPointF, QRect, Qt
from PySide6.QtGui import QImage, QRegion
from PySide6.QtWidgets import QWidget

from chess_overlay.capture.screen_capture import DisplayMapping, ScreenCoordinateMapper
from chess_overlay.config import OverlayConfig
from chess_overlay.models import AnalysisResult, BoardDetection, BoardRect, EngineLine
from chess_overlay.ui import motion, overlay_window, region_selector
from chess_overlay.ui.eval_bar import EvalBarWidget
from chess_overlay.ui.mini_board import MiniBoardWidget


DETECTION = BoardDetection(BoardRect(80, 80, 256, 256), 1, (255,) * 3, (0,) * 3)
LINE = EngineLine(1, ("e2e4",), ("e4",), 200, None, 12)
ANALYSIS = AnalysisResult("", "w", True, (LINE,))


@pytest.fixture
def overlay(qapp, monkeypatch):
    monkeypatch.setattr(overlay_window, "_GET_WIN_LONG_PTR", None)
    monkeypatch.setattr(overlay_window, "_USER32", None)
    monkeypatch.setattr(overlay_window, "QGuiApplication", SimpleNamespace(screens=list, primaryScreen=lambda: None))
    monkeypatch.setattr(ScreenCoordinateMapper, "from_qt_screens", lambda _: ScreenCoordinateMapper([]))
    widget = overlay_window.OverlayWindow(OverlayConfig(show_move_pill=False))
    widget.set_board_detection(DETECTION)
    try:
        yield widget
    finally:
        widget.close()


def test_subpixel_motion_cannot_accumulate_into_alignment_drift(overlay):
    for i in range(1, 81):
        expected = replace(DETECTION.rect, left=80 + i / 4, width=256 - i / 4)
        overlay.set_board_detection(replace(DETECTION, rect=expected))
        actual_x = overlay.geometry().left() + overlay._board_local.left()
        assert actual_x == pytest.approx(expected.left, abs=0.35)
        assert overlay._board_local.width() == pytest.approx(expected.width, abs=0.35)


def test_fixed_bounds_follow_dpi_changes_and_leave_eval_visible(overlay, monkeypatch):
    monitor = DisplayMapping("left", -1920, 0, 1920, 1080, -1920, 0, 1920, 1080, 1)
    monkeypatch.setattr(ScreenCoordinateMapper, "from_qt_screens", lambda _: ScreenCoordinateMapper([monitor]))
    detection = replace(DETECTION, rect=BoardRect(-1920, 100, 480, 480))
    for scale in (1, 1.25, 1.5, 2):
        monitor = replace(monitor, logical_width=1920 / scale, logical_height=1080 / scale, dpr=scale)
        overlay.set_board_detection(detection)
        board = overlay._board_local
        assert board.width() == pytest.approx(480 / scale)
        dirty = overlay._eval_bar_dirty_rect()
        assert dirty.left() > board.right() and overlay.rect().contains(dirty)
    monitor = replace(monitor, logical_width=1920, logical_height=1080, dpr=1)
    overlay.update_config(OverlayConfig(show_move_pill=True))
    overlay.set_board_detection(replace(detection, rect=BoardRect(-1770, 37, 1043, 1043)))
    assert overlay._pill_above


@pytest.mark.parametrize("before_detection", [False, True])
def test_restored_arrows_are_invalidated_by_an_empty_result(overlay, before_detection):
    if before_detection:
        overlay.set_board_detection(None)
        overlay.set_analysis(ANALYSIS)
        overlay.set_board_detection(DETECTION)
    else:
        overlay.set_analysis(ANALYSIS)
        overlay.set_paused_blank(True)
        overlay.set_paused_blank(False)
        assert overlay._display_white_ratio == LINE.win_probability_white()
    assert overlay.render_board_interior_overlay() is not None
    assert overlay.set_analysis(None)
    assert overlay.render_board_interior_overlay() is None
    assert not overlay.set_analysis(None)


def test_evaluations_restart_from_the_last_hidden_score(overlay, monkeypatch):
    now = 0.0
    monkeypatch.setattr(motion, "time", SimpleNamespace(perf_counter=lambda: now))
    bar = EvalBarWidget()
    bar.show()
    try:
        overlay.set_analysis(ANALYSIS)
        bar.set_evaluation(LINE)
        overlay.set_board_detection(None)
        bar.hide()
        hidden = replace(LINE, score_cp=-LINE.score_cp)
        overlay.set_analysis(replace(ANALYSIS, lines=(hidden,)))
        bar.set_evaluation(hidden)
        now += 1
        overlay.set_board_detection(DETECTION)
        bar.show()
        overlay.set_analysis(ANALYSIS)
        bar.set_evaluation(LINE)
        now += motion.EvaluationMotion.duration / 2
        for widget in (bar, overlay):
            widget._anim_timer.timeout.emit()
            assert widget._display_white_ratio == pytest.approx(0.5)
            assert widget._anim_timer.isActive()
        overlay.set_analysis(None)
        assert not overlay._anim_timer.isActive()
    finally:
        bar.close()


def test_analysis_only_preview_uses_black_orientation_without_translucent_seams(qapp, monkeypatch):
    board = MiniBoardWidget()
    board.resize(320, 420)
    board.set_display_options(show_coordinates=False)
    board.set_analysis(replace(ANALYSIS, white_at_bottom=False))
    draw = Mock()
    monkeypatch.setattr(board, "_draw_move_arrow", draw)
    image = QImage(board.size(), QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(0)
    board.render(image, QPoint(), QRegion(), QWidget.RenderFlag.DrawChildren)
    assert draw.call_args.args[2:4] == ((1, 3), (3, 3))
    pixels = np.frombuffer(image.constBits(), np.uint8).reshape(420, 320, 4)
    assert pixels[62:358, 12:308, 3].min() == 255
    board.close()


@pytest.fixture
def selector(qapp, monkeypatch):
    screens = [SimpleNamespace(geometry=lambda x=x: QRect(x, 0, 400, 320)) for x in (0, -400)]
    gui = SimpleNamespace(screens=lambda: screens, primaryScreen=lambda: screens[0])
    monkeypatch.setattr(region_selector, "QGuiApplication", gui)
    monkeypatch.setattr(ScreenCoordinateMapper, "from_qt_screens", lambda _: ScreenCoordinateMapper([]))
    widget = region_selector.RegionSelectorOverlay()
    widget.begin_selection()
    try:
        yield widget
    finally:
        widget.close()


def _left_click(x, y):
    return SimpleNamespace(button=lambda: Qt.MouseButton.LeftButton, position=lambda: QPointF(x, y))


@pytest.mark.parametrize("secondary", [False, True])
def test_closing_a_selector_cancels_once_and_discards_drag(selector, secondary):
    pane = selector._extra_panes[0] if secondary else selector
    events = []
    selector.cancelled.connect(lambda: events.append("cancelled"))
    selector.region_selected.connect(events.append)
    pane.mousePressEvent(_left_click(0, 0))
    pane.close()
    pane.mouseReleaseEvent(_left_click(200, 200))
    assert events == ["cancelled"]
    assert not selector.isVisible() and not pane.isVisible() and not selector._extra_panes


@pytest.mark.parametrize("start,end", [(20, 131), (131, 20)])
def test_drag_direction_preserves_inclusive_region_at_minimum_size(selector, start, end):
    selected = []
    selector.region_selected.connect(selected.append)
    selector.mousePressEvent(_left_click(start, start))
    selector.mouseReleaseEvent(_left_click(end, end))
    assert selected == [[20, 20, 112, 112]]


def test_cross_monitor_drag_keeps_the_originating_panes_scale(selector, monkeypatch):
    mapper = ScreenCoordinateMapper([
        DisplayMapping("primary", 0, 0, 400, 320, 0, 0, 400, 320, 1),
        DisplayMapping("left", -800, 0, 800, 640, -400, 0, 400, 320, 2),
    ])
    monkeypatch.setattr(ScreenCoordinateMapper, "from_qt_screens", lambda _: mapper)
    selected = []
    selector.region_selected.connect(selected.append)
    pane = selector._extra_panes[0]
    pane.mousePressEvent(_left_click(200, 100))
    pane.mouseReleaseEvent(_left_click(650, 360))
    assert selected == [[-400, 200, 400, 440]]


def test_restart_discards_late_input_from_previous_pane(selector):
    events = []
    selector.cancelled.connect(lambda: events.append("cancelled"))
    selector.region_selected.connect(events.append)
    stale = selector._extra_panes[0]
    stale.mousePressEvent(_left_click(5, 5))
    selector.begin_selection()
    stale.mouseReleaseEvent(_left_click(200, 200))
    selector.mousePressEvent(_left_click(20, 20))
    selector.keyPressEvent(SimpleNamespace(key=lambda: Qt.Key.Key_Escape))
    selector.mouseReleaseEvent(_left_click(200, 200))
    assert events == ["cancelled"]
