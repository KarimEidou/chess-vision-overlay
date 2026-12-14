"""Download open-source SVG chess piece sets from lichess-org/lila for training,
out-of-distribution evaluation, and UI rendering."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory

PIECES = ["wP", "wN", "wB", "wR", "wQ", "wK", "bP", "bN", "bB", "bR", "bQ", "bK"]

# Piece styles recorded in assets/models/model_meta.json
TRAIN_SETS = [
    "cburnett",
    "merida",
    "alpha",
    "california",
    "cardinal",
    "caliente",
    "chess7",
    "chessnut",
    "companion",
    "cooke",
    "dubrovny",
    "governor",
    "icpieces",
    "kiwen-suwi",
    "kosal",
    "leipzig",
    "maestro",
    "minimal-warmth",
    "mpchess",
    "pirouetti",
    "reillycraig",
    "riohacha",
    "spatial",
    "staunty",
]

# 4 distinct real-world styles strictly held out for out-of-distribution testing
TEST_SETS = [
    "fresca",
    "gioco",
    "tatiana",
    "celtic",
]

REVISION = "63d3e5025b18497003f2590959d7f00e48ebbd89"
BASE_URL = f"https://raw.githubusercontent.com/lichess-org/lila/{REVISION}/public/piece/{{style}}/{{piece}}.svg"
TEST_FIXTURES = ["cburnett", "merida", "kosal", "maestro", "staunty", "caliente"]


def _is_svg(data: bytes) -> bool:
    try:
        return ET.fromstring(data).tag in {"svg", "{http://www.w3.org/2000/svg}svg"}
    except (ET.ParseError, ValueError, LookupError):
        return False


def _download_one(style: str, piece: str, out_path: Path) -> tuple[str, str, bool, str]:
    if out_path.is_file() and _is_svg(out_path.read_bytes()):
        return style, piece, True, "cached"
    url = BASE_URL.format(style=style, piece=piece)
    req = urllib.request.Request(url, headers={"User-Agent": "ChessVisionOverlay/1.0"})
    try:
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=20) as resp:
                    data = resp.read()
                break
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                if attempt == 2 or (isinstance(exc, urllib.error.HTTPError) and exc.code < 500 and exc.code != 429):
                    raise
                time.sleep(0.5 * 2**attempt)
        if not _is_svg(data):
            return style, piece, False, "not valid svg"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out_path.parent) as temp:
            download = Path(temp) / out_path.name
            download.write_bytes(data)
            download.replace(out_path)
        return style, piece, True, f"{len(data)}B"
    except Exception as exc:
        return style, piece, False, str(exc)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tests-only", action="store_true", help="Fetch only test fixtures")
    args = parser.parse_args()
    proj_root = Path(__file__).resolve().parent.parent
    train_root = proj_root / "assets" / "training_sets"
    train_root.mkdir(parents=True, exist_ok=True)

    styles = TEST_FIXTURES if args.tests_only else TRAIN_SETS
    all_styles = [(s, "train") for s in styles] + [(s, "test") for s in TEST_SETS]
    tasks = []
    for style, split in all_styles:
        for piece in PIECES:
            out_path = train_root / split / style / f"{piece}.svg"
            tasks.append((style, piece, out_path))

    print(f"Downloading {len(tasks)} SVG files across {len(all_styles)} piece sets...")
    ok_count = 0
    failed: list[tuple[str, str, str]] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        futs = [pool.submit(_download_one, s, p, path) for s, p, path in tasks]
        for fut in concurrent.futures.as_completed(futs):
            style, piece, ok, info = fut.result()
            if ok:
                ok_count += 1
            else:
                failed.append((style, piece, info))

    if failed:
        print(f"Failed ({len(failed)}): {failed[:5]}")
        return 1
    if args.tests_only:
        print(f"Ready: {ok_count} test assets.")
        return 0

    # Verify which sets are complete (all 12 pieces present)
    manifest = {"train": [], "test": [], "failed": failed}
    for style, split in all_styles:
        style_dir = train_root / split / style
        present = [p for p in PIECES if (style_dir / f"{p}.svg").exists()]
        if len(present) == 12:
            manifest[split].append(style)
        else:
            print(f"WARNING: incomplete set {split}/{style}: {len(present)}/12")

    manifest_path = train_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"Done: {ok_count}/{len(tasks)} files ready. "
        f"Complete sets: {len(manifest['train'])} train, {len(manifest['test'])} held-out test."
    )
    return 0 if len(manifest["train"]) == len(TRAIN_SETS) and len(manifest["test"]) == len(TEST_SETS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
