"""Exercise settings recovery and atomic saves without using live preferences."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import pytest

from chess_overlay.config import AppConfig


@pytest.mark.parametrize(
    "value", [10**340, -(10**340), 2**31 - 1, -1e100, float("inf"), float("nan"), True]
)
def test_invalid_geometry_never_reaches_qt_or_resets_other_preferences(tmp_path, value):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({
        "ui": {"window_x": value, "window_y": -80, "global_hotkeys": False},
        "vision": {"manual_region": [0, 0, value, 500]},
        "engine": {"depth": 10**340},
        "overlay": {"opacity": 10**340},
    }), encoding="utf-8")
    cfg = AppConfig.load(path)
    assert cfg.ui.window_x is None
    assert cfg.ui.window_y == -80
    assert cfg.ui.global_hotkeys is False
    assert cfg.vision.manual_region is None
    assert cfg.engine.depth == AppConfig().engine.depth
    assert cfg.overlay.opacity == AppConfig().overlay.opacity


def test_bom_invalid_preset_and_negative_monitor_coordinates_round_trip(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({
        "ui": {"speed_preset": "invalid", "window_x": "-1600", "window_y": -600},
        "vision": {"manual_region": [-1550.1, -585, 415.8, 416]},
        "engine": {"depth": 19},
    }), encoding="utf-8-sig")
    cfg = AppConfig.load(path)
    assert cfg.ui.speed_preset == "custom"
    assert (cfg.ui.window_x, cfg.ui.window_y) == (-1600, -600)
    assert cfg.vision.manual_region == [-1550, -585, 416, 416]
    snapshot = asdict(cfg)
    cfg.save(path)
    assert asdict(AppConfig.load(path)) == snapshot


def test_failed_replace_preserves_old_file_and_unrelated_neighbor(tmp_path, monkeypatch):
    path = tmp_path / "settings.json"
    neighbor = path.with_suffix(".tmp")
    neighbor.write_bytes(b"unrelated")
    cfg = AppConfig()
    cfg.save(path)
    before = path.read_bytes()
    cfg.ui.play_for_win = True

    def fail_replace(self, target):
        raise OSError("replace failed")

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        cfg.save(path)
    assert path.read_bytes() == before
    assert neighbor.read_bytes() == b"unrelated"
    assert set(tmp_path.iterdir()) == {path, neighbor}


@pytest.mark.skipif(os.name != "nt", reason="Windows file sharing conflicts")
def test_transient_sharing_conflict_does_not_lose_save(tmp_path, monkeypatch):
    path = tmp_path / "settings.json"
    replace = Path.replace
    attempts = []

    def held_once(self, target):
        attempts.append(self)
        if len(attempts) == 1:
            raise PermissionError("another process is reading")
        return replace(self, target)

    monkeypatch.setattr(Path, "replace", held_once)
    cfg = AppConfig()
    cfg.ui.play_for_win = True
    cfg.save(path)
    assert len(attempts) == 2
    assert AppConfig.load(path).ui.play_for_win


def test_concurrent_saves_and_loads_read_only_complete_snapshots(tmp_path):
    path = tmp_path / "settings.json"

    def write_and_read(index):
        cfg = AppConfig()
        cfg.ui.window_x = index
        cfg.ui.window_y = -index
        cfg.save(path)
        loaded = AppConfig.load(path)
        assert loaded.ui.window_x is not None
        assert loaded.ui.window_y == -loaded.ui.window_x

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(write_and_read, range(128)))
    assert list(tmp_path.iterdir()) == [path]
