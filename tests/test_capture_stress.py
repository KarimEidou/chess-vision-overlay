"""Fault injection for the actual capture stack, without desktop access."""

import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from mss.exception import ScreenShotError
from mss.screenshot import ScreenShot

from chess_overlay.capture import screen_capture as capture


def _rect(left, top, width, height):
    return dict(left=left, top=top, width=width, height=height)


class _Screen:
    """MSS snapshots the monitor list once when opened."""

    def __init__(self, layout):
        self.monitors = list(layout)
        self.close = Mock()
        self.grab = Mock(side_effect=self._grab)

    def _grab(self, rect):
        h, w = rect["height"], rect["width"]
        pixels = np.empty((h, w, 4), np.uint8)
        pixels[:] = (23, 67, 127, 255)
        return ScreenShot(bytearray(pixels), rect)


@pytest.fixture
def desktop(monkeypatch):
    display = _rect(0, 0, 64, 48)
    state = SimpleNamespace(time=1.0, layout=[display, display], handles=[])

    def open_screen():
        handle = _Screen(state.layout)
        state.handles.append(handle)
        return handle

    def layout():
        return {str(i): tuple(rect.values()) for i, rect in enumerate(state.layout[1:])}

    monkeypatch.setattr(capture, "_new_mss", open_screen)
    monkeypatch.setattr(capture, "enumerate_win32_monitors", layout)
    monkeypatch.setattr(capture, "time", SimpleNamespace(monotonic=lambda: state.time))
    # Exercise actual DXGI setup and cleanup without loading Windows capture libraries.
    output = SimpleNamespace(
        attached_to_desktop=True, update_desc=Mock(),
        desc=SimpleNamespace(DesktopCoordinates=SimpleNamespace(left=0, top=0, right=64, bottom=48)),
    )
    state.dxcam = SimpleNamespace(create=Mock(), __factory=SimpleNamespace(outputs=[[output]]))
    state.com = Mock()
    monkeypatch.setitem(sys.modules, "comtypes", state.com)
    monkeypatch.setitem(sys.modules, "dxcam", state.dxcam)
    monkeypatch.setattr(capture, "_patch_dxcam_com_double_release", lambda: None)
    state.cap = capture.ScreenCapturer(use_dxgi=False)
    yield state
    state.cap.close_thread()


def _add_camera(desktop, *outcomes):
    """Install an isolated camera without importing DXcam or invoking COM."""
    desktop.dxcam.create.return_value.grab.side_effect = list(outcomes)
    desktop.cap._use_dxgi = True
    return desktop.dxcam


def test_monitor_disconnect_never_silently_broadens_selection(desktop):
    cap = desktop.cap
    connected = [_rect(-32, 0, 96, 48), desktop.layout[1], _rect(-32, 0, 32, 48)]
    desktop.layout = connected
    assert cap.capture_monitor(2)[1].left == -32
    original = desktop.handles[0]
    desktop.layout = [connected[1], connected[1]]
    desktop.time += 3
    with pytest.raises(ScreenShotError):
        cap.capture_monitor(2)
    original.close.assert_called_once()
    assert original.grab.call_count == 1
    desktop.handles[-1].grab.assert_not_called()
    with pytest.raises(ValueError):
        cap.capture_region_thumb(-24, 0, 16, 16)
    desktop.layout = connected
    desktop.time += 3
    assert cap.list_monitors()[2].left == -32
    assert cap.capture_monitor(2)[1].index == 2
    assert cap.frame_seq == 2


@pytest.mark.parametrize("api", ["monitor", "region", "thumb"])
def test_broken_mss_handle_reopens_after_desktop_returns(desktop, api):
    cap = desktop.cap
    grab = {
        "monitor": lambda: cap.capture_monitor(1)[0],
        "region": lambda: cap.capture_region(2, 3, 20, 20),
        "thumb": lambda: cap.capture_region_thumb(2, 3, 20, 20),
    }[api]
    first = grab()
    failed = desktop.handles[-1]
    failed.grab.side_effect = ScreenShotError("lost desktop")
    with pytest.raises(ScreenShotError):
        grab()
    failed.close.assert_called_once()
    assert not cap.last_frame_is_new
    assert cap.frame_seq == 1
    np.testing.assert_array_equal(grab(), first)
    assert cap.frame_seq == 2
    assert len(desktop.handles) == 2


def test_timeout_cache_expires_and_dxgi_recovers(desktop):
    cap = desktop.cap
    image = np.full((48, 64, 3), 77, np.uint8)
    _add_camera(desktop, image, None, None, image + 1)
    assert cap.capture_monitor()[0][0, 0, 0] == 77
    assert cap.active_backend == "dxgi" and cap.last_frame_is_new
    desktop.time += 0.025
    assert cap.capture_region(2, 2, 20, 20)[0, 0, 0] == 77
    assert not cap.last_frame_is_new and cap.frame_seq == 1
    desktop.time += 3
    assert cap.capture_region_thumb(2, 2, 20, 20)[0, 0, 0] == 23
    assert cap.active_backend == "mss" and cap.last_frame_is_new
    assert cap.frame_seq == 2
    assert cap.capture_monitor()[0][0, 0, 0] == 78
    assert cap.active_backend == "dxgi" and cap.frame_seq == 3
    cap.close_thread()
    assert cap.frame_seq == 3


@pytest.mark.parametrize("error", [
    RuntimeError("display mode switched"),
    np.zeros((48, 64, 4), np.uint8),
    np.zeros((48, 64, 3), np.float32),
    np.zeros((24, 32, 3), np.uint8),
])
def test_bad_dxgi_frame_falls_back_and_retries_after_cooldown(desktop, error):
    cap = desktop.cap
    good = np.full((48, 64, 3), 77, np.uint8)
    dxcam = _add_camera(desktop, good, error, good + 1)
    assert cap.capture_region(0, 0, 12, 12)[0, 0, 0] == 77
    for _ in range(100):
        region = cap.capture_region(0, 0, 12, 12)
        assert region.shape == (12, 12, 3) and region.dtype == np.uint8
        assert region[0, 0, 0] == 23 and cap.active_backend == "mss"
    dxcam.create.return_value.release.assert_called_once()
    assert dxcam.create.call_count == 1
    desktop.time += 10
    assert cap.capture_region(0, 0, 12, 12)[0, 0, 0] == 78
    assert dxcam.create.call_count == 2 and cap.frame_seq == 102


def test_random_clipping_keeps_thumbnail_aligned(desktop):
    cap = desktop.cap
    display = _rect(-32, -24, 64, 48)
    desktop.layout = [display, display]
    rng = np.random.default_rng(315)
    for _ in range(1000):
        x, y, w, h = map(int, rng.integers([-52, -45, 8, 8], [32, 24, 68, 60]))
        if x + w <= -32 or y + h <= -24:
            with pytest.raises(ValueError):
                cap.capture_region_thumb(x, y, w, h, 16)
            continue
        expected = np.zeros((h, w, 3), np.uint8)
        expected[max(-24 - y, 0):24 - y, max(-32 - x, 0):32 - x] = (23, 67, 127)
        np.testing.assert_array_equal(cap.capture_region(x, y, w, h), expected)
        small = cap.capture_region_thumb(x, y, w, h, 16)
        np.testing.assert_array_equal(small, cv2.resize(expected, (16, 16)))
    assert len(desktop.handles) == 1


def test_dxcam_output_loss_never_waits_in_the_driver_recovery_loop(desktop):
    dxcam = _add_camera(desktop)
    camera = dxcam.create.return_value
    blocking_recovery = Mock()
    camera._recover_output = blocking_recovery
    camera.grab.side_effect = lambda **kwargs: camera._recover_output()
    assert desktop.cap.capture_region(2, 2, 20, 20)[0, 0, 0] == 23
    blocking_recovery.assert_not_called()
    camera.release.assert_called_once()


def test_camera_creation_failure_retries_and_com_is_balanced(desktop):
    cap = desktop.cap
    dxcam = _add_camera(desktop, np.full((48, 64, 3), 77, np.uint8))
    dxcam.create.side_effect = [OSError("adapter busy"), dxcam.create.return_value]
    assert cap.capture_monitor()[0][0, 0, 0] == 23
    desktop.time += 10
    assert cap.capture_monitor()[0][0, 0, 0] == 77
    cap.close_thread()
    cap.close_thread()
    desktop.com.CoInitializeEx.assert_called_once()
    desktop.com.CoUninitialize.assert_called_once()
    dxcam.create.return_value.release.assert_called_once()


def test_display_gap_and_clipped_origin(desktop):
    cap = desktop.cap
    desktop.layout = [_rect(-96, 0, 160, 48), desktop.layout[1], _rect(-96, 0, 32, 48)]
    with pytest.raises(ValueError):
        cap.capture_region(-48, 8, 16, 16)
    desktop.handles[0].grab.assert_not_called()
    pixels, x, y = cap.capture_region_with_origin(-105, -12, 32, 24)
    assert (x, y) == (-96, 0) and pixels.shape == (12, 23, 3)


def test_unavailable_desktop_and_incomplete_frames_recover(desktop):
    layout = desktop.layout
    desktop.layout = []
    cap = desktop.cap
    with pytest.raises(ScreenShotError):
        cap.capture_monitor()
    desktop.handles[0].close.assert_called_once()
    desktop.layout = layout
    desktop.time += 10
    assert cap.capture_monitor()[1].width == 64
    failed = desktop.handles[-1]
    failed.grab.side_effect = None
    failed.grab.return_value = ScreenShot(bytearray(12), layout[0])
    with pytest.raises(ScreenShotError):
        cap.capture_monitor()
    failed.close.assert_called_once()
    assert cap.capture_monitor()[1].width == 64 and cap.frame_seq == 2


def test_concurrent_consumers_have_isolated_frame_metadata_and_handles(desktop):
    cap = desktop.cap
    barrier = Barrier(4, timeout=10)

    def worker(count):
        barrier.wait()
        for _ in range(count):
            cap.capture_region_thumb(10, 10, 16, 16, 8)
        cap.close_thread()
        return cap.frame_seq

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(worker, [500, 501, 502, 503])) == [500, 501, 502, 503]
    assert cap.frame_seq == 0 and len(desktop.handles) == 4
    for handle in desktop.handles:
        handle.close.assert_called_once()
