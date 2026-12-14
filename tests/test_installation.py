"""Offline first-install and repair checks. No downloads or desktop changes."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
import subprocess
import sys
import tomllib
from unittest.mock import Mock
from urllib.error import URLError
from zipfile import ZipFile

import pytest

import chess_overlay
from scripts import download_piece_sets as pieces
from scripts import install_engine as engine


def test_fixture_downloader_entrypoint():
    help_text = subprocess.check_output(
        [sys.executable, pieces.__file__, "--help"], timeout=15, text=True
    )
    assert "--tests-only" in help_text


def test_source_version_and_pieces():
    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert chess_overlay.__version__ == project["version"]
    for piece in pieces.PIECES:
        assert pieces._is_svg((root / "assets" / "pieces" / f"{piece}.svg").read_bytes())


def test_interrupted_piece_download_is_repaired_then_cached(tmp_path, monkeypatch):
    target = tmp_path / "wK.svg"
    target.write_bytes(b"<svg><broken")
    svg = b'<svg xmlns="http://www.w3.org/2000/svg"><path d="M0 0"/></svg>'
    get = Mock(side_effect=[URLError("offline"), BytesIO(svg)])
    monkeypatch.setattr(pieces.urllib.request, "urlopen", get)
    monkeypatch.setattr(pieces.time, "sleep", lambda _: None)
    assert pieces._download_one("cburnett", "wK", target)[2]
    assert target.read_bytes() == svg
    assert pieces._download_one("cburnett", "wK", target)[3] == "cached"
    assert get.call_count == 2


@pytest.mark.parametrize("bad", [b"", b"<svg><g>", b"<html><svg/></html>"])
def test_bad_download_is_not_installed(tmp_path, monkeypatch, bad):
    target = tmp_path / "wP.svg"
    monkeypatch.setattr(pieces.urllib.request, "urlopen", Mock(return_value=BytesIO(bad)))
    assert not pieces._download_one("cburnett", "wP", target)[2]
    assert not target.exists()


def test_engine_checksum_precedes_install_and_existing_binary_wins(tmp_path, monkeypatch):
    target = tmp_path / "engine" / "stockfish.exe"
    stream = BytesIO()
    with ZipFile(stream, "w") as payload:
        payload.writestr("stockfish/test.exe", b"fixture only")
    data = stream.getvalue()
    get = Mock(side_effect=[BytesIO(data[:-1]), BytesIO(data)])
    monkeypatch.setattr(engine, "urlopen", get)
    monkeypatch.setattr(engine, "DIGEST", sha256(data).hexdigest())
    with pytest.raises(ValueError, match="SHA-256"):
        engine.install(target)
    assert not target.exists()
    engine.install(target)
    assert target.read_bytes() == b"fixture only"
    assert list(target.parent.iterdir()) == [target]
    target.write_bytes(b"custom engine")
    engine.install(target)
    assert target.read_bytes() == b"custom engine"
    assert get.call_count == 2
