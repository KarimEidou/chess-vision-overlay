"""Synthetic Windows display layouts and independent, mocked capture backends."""

import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock

import numpy as np
import pytest
from mss.exception import ScreenShotError
from mss.screenshot import ScreenShot

from chess_overlay.capture import screen_capture as capture


@pytest.mark.parametrize("native", [None, r"\\.\display2"])
def test_secondary_dpi_keeps_windows_desktop_origin(monkeypatch, native):
    geometry = SimpleNamespace(x=lambda: -2560, y=lambda: -300, width=lambda: 853, height=lambda: 480)
    screen = SimpleNamespace(name=lambda: "DISPLAY2", geometry=lambda: geometry, devicePixelRatio=lambda: 3)
    monitors = {native: (-2560, -300, 2560, 1440)} if native else {}
    monkeypatch.setattr(capture, "enumerate_win32_monitors", lambda: monitors)
    mapper_cls = capture.ScreenCoordinateMapper
    mapper_cls.invalidate_cache()
    try:
        mapper = mapper_cls.from_qt_screens([screen])
        # Prefer the exact native width when Qt's scaled width lost a pixel.
        physical = (-2560, -300, 2560 if native else 2559, 1440)
        logical = (-2560, -300, 853, 480)
        assert mapper.logical_to_physical_rect(*logical) == physical
        assert mapper.physical_to_logical_rect(*physical) == pytest.approx((*logical, 3))
    finally:
        mapper_cls.invalidate_cache()


def test_center_in_gap_uses_nearest_monitor_edge():
    large = capture.DisplayMapping("large", 0, 0, 3840, 2160, 0, 0, 3840, 2160, 1)
    small = capture.DisplayMapping("small", 3840, 0, 1280, 1024, 3840, 0, 640, 512, 2)
    mapper = capture.ScreenCoordinateMapper([large, small])
    rect = (3600, 1200, 500, 500)  # Extends into the gap below the smaller display.
    assert mapper.physical_to_logical_with_monitor(*rect)[-1] is large
    assert mapper.logical_to_physical_rect(*rect) == rect


@pytest.fixture
def desktop(monkeypatch):
    """Two staggered displays, one DXGI output and a uniform MSS fallback."""
    monitors = [
        dict(left=-8, top=-2, width=16, height=8),
        dict(left=-8, top=-2, width=8, height=6),
        dict(left=0, top=0, width=8, height=6),
    ]
    coords = SimpleNamespace(left=-8, top=-2, right=0, bottom=4)
    output = SimpleNamespace(update_desc=Mock(), desc=SimpleNamespace(DesktopCoordinates=coords))
    factory = SimpleNamespace(outputs=[[output]])
    camera = Mock()
    image = np.full((6, 8, 3), 77, np.uint8)
    camera.grab.return_value = image
    state = SimpleNamespace(
        now=1.0, camera=camera, output=output, factory=factory, image=image, monitors=monitors, handles=[]
    )

    def gdi_grab(area):
        return ScreenShot(bytearray([23]) * (area["width"] * area["height"] * 4), area)

    def open_mss():
        handle = Mock(monitors=list(state.monitors), grab=Mock(side_effect=gdi_grab))
        state.handles.append(handle)
        return handle

    def layout():
        return {str(i): tuple(m.values()) for i, m in enumerate(state.monitors[1:])}

    dxcam = SimpleNamespace(create=Mock(return_value=camera), __factory=factory)
    monkeypatch.setitem(sys.modules, "comtypes", Mock())
    monkeypatch.setitem(sys.modules, "dxcam", dxcam)
    monkeypatch.setattr(capture, "_patch_dxcam_com_double_release", lambda: None)
    monkeypatch.setattr(capture, "_new_mss", open_mss)
    monkeypatch.setattr(capture, "enumerate_win32_monitors", layout)
    monkeypatch.setattr(capture, "time", SimpleNamespace(monotonic=lambda: state.now))
    state.cap = capture.ScreenCapturer()
    yield state
    state.cap.close_thread()


def test_dxgi_cache_survives_in_place_masking(desktop):
    cap = desktop.cap
    desktop.camera.grab.side_effect = [desktop.image, None, None]
    full, _ = cap.capture_monitor(1)
    full[:] = 0
    row = cap.capture_region(-6, -1, 3, 1)
    assert np.all(row == 77)
    row[:] = 0
    assert np.all(cap.capture_monitor(1)[0] == 77)
    assert cap.frame_seq == 1 and not cap.last_frame_is_new


def test_spanning_mss_grab_supersedes_older_dxgi_cache(desktop):
    cap = desktop.cap
    desktop.camera.grab.side_effect = [desktop.image, None]
    assert np.all(cap.capture_monitor(1)[0] == 77)
    assert np.all(cap.capture_region(-2, 0, 4, 2) == 23)
    assert np.all(cap.capture_region(-2, 0, 2, 2) == 23)
    assert cap.active_backend == "mss" and cap.frame_seq == 3


def test_mss_grab_on_other_monitor_preserves_unrelated_dxgi_cache(desktop):
    cap = desktop.cap
    desktop.camera.grab.side_effect = [desktop.image, None]
    assert np.all(cap.capture_monitor(1)[0] == 77)
    assert np.all(cap.capture_monitor(2)[0] == 23)
    assert np.all(cap.capture_monitor(1)[0] == 77)
    assert cap.active_backend == "dxgi" and not cap.last_frame_is_new
    assert cap.frame_seq == 2


def test_partial_display_gaps_are_zeroed_before_resizing(desktop):
    cap = desktop.cap
    expected = np.full((2, 2, 3), 23, np.uint8)
    expected[0, 1] = 0
    np.testing.assert_array_equal(cap.capture_region(-1, -1, 2, 2), expected)
    clipped, x, y = cap.capture_region_with_origin(-1, -1, 2, 2)
    assert (x, y) == (-1, -1)
    np.testing.assert_array_equal(clipped, expected)
    assert np.all(cap.capture_region_thumb(-1, -1, 2, 2, 1) == 17)


def test_reopened_mss_tracks_a_temporary_monitor_reorder(desktop):
    cap = desktop.cap
    cap._use_dxgi = False
    assert cap.capture_monitor(1)[1].left == -8
    desktop.monitors[1:] = reversed(desktop.monitors[1:])
    desktop.now += 0.1
    desktop.handles[0].grab.side_effect = OSError("lost desktop")
    with pytest.raises(ScreenShotError):
        cap.capture_monitor(1)
    # Reopen inside the original handle's one-second polling interval.
    assert cap.capture_monitor(1)[1].left == 0
    desktop.monitors[1:] = reversed(desktop.monitors[1:])
    desktop.now += 2
    assert cap.capture_monitor(1)[1].left == -8
    desktop.handles[1].close.assert_called_once()


@pytest.mark.parametrize("failure", ["missing", "no-buffer", "strided", "runtime"])
def test_bad_mss_buffers_drop_the_handle_and_reset_freshness(desktop, failure):
    cap = desktop.cap
    cap.capture_monitor(2)
    handle = desktop.handles[-1]
    raw = memoryview(bytearray(8 * 6 * 8))[::2] if failure == "strided" else None
    handle.grab.side_effect = RuntimeError("lost desktop") if failure == "runtime" else None
    handle.grab.return_value = None if failure == "missing" else ScreenShot(raw, desktop.monitors[2])
    with pytest.raises(ScreenShotError):
        cap.capture_monitor(2)
    handle.close.assert_called_once()
    assert not cap.last_frame_is_new and cap.frame_seq == 1
    assert np.all(cap.capture_monitor(2)[0] == 23)
    assert cap.frame_seq == 2


@pytest.mark.parametrize("failure", ["open", "enumeration", "empty-screen"])
def test_mss_monitor_errors_recover_without_advancing_frame_seq(desktop, failure, monkeypatch):
    cap = desktop.cap
    cap.capture_monitor(2)
    handle = desktop.handles[-1]
    if failure == "open":
        cap.close_thread()
        replacement = capture._new_mss()
        monkeypatch.setattr(capture, "_new_mss", Mock(side_effect=[OSError("no desktop"), replacement]))
    elif failure == "enumeration":
        type(handle).monitors = PropertyMock(side_effect=OSError("layout unavailable"))
    else:
        handle.monitors[2] = dict(handle.monitors[2], width=0)
    with pytest.raises(ScreenShotError):
        cap.capture_monitor(2)
    handle.close.assert_called_once()
    assert not cap.last_frame_is_new and cap.frame_seq == 1
    assert np.all(cap.capture_monitor(2)[0] == 23)


def test_transient_output_discovery_failure_recovers_after_cooldown(desktop):
    desktop.output.update_desc.side_effect = [OSError("busy"), None]
    for _ in range(30):
        assert np.all(desktop.cap.capture_monitor(1)[0] == 23)
    desktop.output.update_desc.assert_called_once()
    desktop.now += 5
    assert np.all(desktop.cap.capture_monitor(1)[0] == 77)
    assert desktop.output.update_desc.call_count == 2


def test_malformed_secondary_output_keeps_primary_available(desktop):
    desktop.factory.outputs[0].append(SimpleNamespace(update_desc=Mock(), desc=None))
    assert np.all(desktop.cap.capture_monitor(1)[0] == 77)


def test_closing_another_thread_does_not_release_active_dxcam_singleton(desktop):
    cap = desktop.cap
    assert np.all(cap.capture_monitor(1)[0] == 77)

    def other_reader():
        try:
            return cap.capture_monitor(1)[0]
        finally:
            cap.close_thread()

    with ThreadPoolExecutor(max_workers=1) as pool:
        other = pool.submit(other_reader).result(timeout=5)
    desktop.camera.release.assert_not_called()
    assert np.all(other == 23)
    assert np.all(cap.capture_monitor(1)[0] == 77)
    cap.close_thread()
    desktop.camera.release.assert_called_once()
