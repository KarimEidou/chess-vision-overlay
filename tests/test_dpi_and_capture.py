"""Tests for Windows multi-monitor HiDPI coordinate conversion and live screen capture."""

from __future__ import annotations

import pytest

from chess_overlay.capture.screen_capture import (
    DisplayMapping,
    ScreenCapturer,
    ScreenCoordinateMapper,
)


@pytest.mark.parametrize("dpr", [1.0, 1.25, 1.5, 1.75, 2.0])
def test_single_monitor_dpi_roundtrip(dpr: float):
    phys_w, phys_h = 1920, 1080
    mapping = DisplayMapping(
        name=r"\\.\DISPLAY1",
        phys_left=0,
        phys_top=0,
        phys_width=phys_w,
        phys_height=phys_h,
        logical_left=0.0,
        logical_top=0.0,
        logical_width=phys_w / dpr,
        logical_height=phys_h / dpr,
        dpr=dpr,
    )
    mapper = ScreenCoordinateMapper([mapping])

    lx, ly, lw, lh, got_dpr = mapper.physical_to_logical_rect(400.0, 200.0, 640.0, 640.0)
    assert got_dpr == pytest.approx(dpr)
    assert lx == pytest.approx(400.0 / dpr, abs=0.5)
    assert ly == pytest.approx(200.0 / dpr, abs=0.5)
    assert lw == pytest.approx(640.0 / dpr, abs=0.5)
    assert lh == pytest.approx(640.0 / dpr, abs=0.5)

    px, py, pw, ph = mapper.logical_to_physical_rect(lx, ly, lw, lh)
    assert abs(px - 400) <= 1
    assert abs(py - 200) <= 1
    assert abs(pw - 640) <= 1
    assert abs(ph - 640) <= 1


def test_dual_monitor_mixed_dpi_and_negative_coordinates():
    # Monitor 2 on the LEFT (-1920..0) at 100%, Primary on the RIGHT (0..2560) at 150%
    left_mon = DisplayMapping(
        name=r"\\.\DISPLAY2",
        phys_left=-1920,
        phys_top=0,
        phys_width=1920,
        phys_height=1080,
        logical_left=-1920.0,
        logical_top=0.0,
        logical_width=1920.0,
        logical_height=1080.0,
        dpr=1.0,
    )
    primary_mon = DisplayMapping(
        name=r"\\.\DISPLAY1",
        phys_left=0,
        phys_top=0,
        phys_width=2560,
        phys_height=1440,
        logical_left=0.0,
        logical_top=0.0,
        logical_width=2560.0 / 1.5,
        logical_height=1440.0 / 1.5,
        dpr=1.5,
    )
    mapper = ScreenCoordinateMapper([primary_mon, left_mon])

    # Board located on LEFT monitor at physical (-1400, 180, 520, 520)
    lx, ly, lw, lh, dpr = mapper.physical_to_logical_rect(-1400.0, 180.0, 520.0, 520.0)
    assert dpr == pytest.approx(1.0)
    assert (lx, ly, lw, lh) == pytest.approx((-1400.0, 180.0, 520.0, 520.0), abs=0.5)
    assert mapper.logical_to_physical_rect(lx, ly, lw, lh) == (-1400, 180, 520, 520)

    # Board located on PRIMARY monitor at physical (600, 300, 600, 600)
    lx2, ly2, lw2, lh2, dpr2 = mapper.physical_to_logical_rect(600.0, 300.0, 600.0, 600.0)
    assert dpr2 == pytest.approx(1.5)
    assert (lx2, ly2, lw2, lh2) == pytest.approx((400.0, 200.0, 400.0, 400.0), abs=0.5)
    px2, py2, pw2, ph2 = mapper.logical_to_physical_rect(lx2, ly2, lw2, lh2)
    assert abs(px2 - 600) <= 1 and abs(py2 - 300) <= 1 and abs(pw2 - 600) <= 1 and abs(ph2 - 600) <= 1


@pytest.mark.live_capture
def test_live_screen_capturer_smoke():
    import mss.exception

    cap = ScreenCapturer()
    try:
        mons = cap.list_monitors()
        assert len(mons) >= 2  # index 0 = virtual desktop, index 1+ = physical monitor(s)
        virt = mons[0]
        assert virt.width > 0 and virt.height > 0
        try:
            patch = cap.capture_region(virt.left, virt.top, min(128, virt.width), min(128, virt.height))
        except mss.exception.ScreenShotError:
            pytest.skip("BitBlt unavailable in non-interactive/locked Windows session")
        assert patch.ndim == 3 and patch.shape[2] == 3
        assert patch.shape[0] > 0 and patch.shape[1] > 0
    finally:
        cap.close_thread()
