"""Build the offline x64 installer from a Git checkout with Python 3.12 and MSVC."""

import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import tomllib
from urllib.request import urlopen
from zipfile import ZipFile

from scripts import install_engine

ROOT = Path(__file__).resolve().parents[1]
WINDOWS = ROOT / "scripts" / "windows"
ASSET = "ChessVision-Setup-x64.exe"
PYTHON = (
    "https://github.com/astral-sh/python-build-standalone/releases/download/20261201/"
    "cpython-3.12.16%2B20261201-x86_64-pc-windows-msvc-install_only_stripped.tar.gz"
)
PYTHON_SHA = "952f83b16f7e8023bac5e1c48dba9e4c1b9a14d63341eb5433c05869093acb97"
LGPL = "https://raw.githubusercontent.com/qt/qtbase/v6.12.1/LICENSES/LGPL-3.0-only.txt"
LGPL_SHA = "da7eabb7bafdf7d3ae5e9f223aa5bdc1eece45ac569dc21b3b037520b4464768"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(url: str, digest: str, name: str) -> Path:
    dest = ROOT / "build" / "downloads" / name
    dest.parent.mkdir(exist_ok=True, parents=True)
    if dest.is_file() and sha256(dest) == digest:
        return dest
    print(f"Downloading {name}", flush=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        part = Path(temp) / name
        with urlopen(url, timeout=120) as response, part.open("wb") as out:
            shutil.copyfileobj(response, out)
        if sha256(part) != digest:
            raise ValueError(f"SHA-256 mismatch for {name}")
        part.replace(dest)
    return dest


def add_application(app: Path) -> None:
    # Only tracked program files, never local settings, engines or calibration data.
    tracked = subprocess.check_output([
        "git", "ls-files", "-z", "--", "src/chess_overlay/*.py", "assets/pieces/*.svg",
        "assets/models/model_meta.json", "assets/models/piece_classifier.onnx",
        "LICENSE", "THIRD_PARTY.md",
    ], cwd=ROOT)
    for path in tracked.decode("utf-8").strip("\0").split("\0"):
        dest = app / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / path, dest)
    shutil.copyfile(WINDOWS / "check_install.py", app / "src" / "check_install.py")
    shutil.copyfile(fetch(LGPL, LGPL_SHA, "LGPL-3.0-only.txt"), app / "LGPL-3.0-only.txt")
    engine = app / "assets" / "engine"
    engine.mkdir()
    # Keep the upstream source, compilation scripts, author list and license with the engine.
    with ZipFile(fetch(install_engine.URL, install_engine.DIGEST, install_engine.URL.split("/")[-1])) as z:
        z.extractall(engine)
    binary, = (engine / "stockfish").glob("*.exe")
    binary.rename(engine / "stockfish.exe")


def add_runtime(stage: Path, app: Path) -> None:
    with tarfile.open(fetch(PYTHON, PYTHON_SHA, "python.tar.gz")) as runtime:
        runtime.extractall(stage, filter="data")
    python = stage / "python"
    for path in ("python312.dll", "python3.dll", "LICENSE.txt"):
        shutil.copyfile(python / path, app / ("PYTHON-LICENSE.txt" if path == "LICENSE.txt" else path))
    shutil.copytree(python / "DLLs", app / "DLLs", ignore=shutil.ignore_patterns("*test*", "*tk*", "tcl*"))
    shutil.copytree(python / "Lib", app / "Lib", ignore=shutil.ignore_patterns(
        "site-packages", "test", "tests", "venv", "ensurepip", "tkinter", "idlelib", "turtledemo", "__pycache__",
    ))
    # Keep nested package notices within Windows path limits under long profile names.
    (app / "python312._pth").write_text("Lib\nDLLs\ndeps\nsrc\n", encoding="ascii")

    deps = stage / "deps"
    uv = ROOT / ".tools" / "uv.exe"
    subprocess.run([
        str(uv) if uv.exists() else "uv", "--no-config", "pip", "install",
        "--require-hashes", "--python", sys.executable, "--target", deps, "--link-mode", "copy",
        "-r", WINDOWS / "requirements.txt",
    ], check=True)
    for dll in (deps / "Scripts").glob("*.dll"):
        shutil.copyfile(dll, app / dll.name)
    packages = app / "deps"
    shutil.copytree(deps, packages, ignore=shutil.ignore_patterns(
        "PySide6", "Scripts", "bin", ".lock", "*.exe", "tests", "test", "__pycache__",
        "opencv_videoio_ffmpeg*.dll", "*.pyi", "*.lib", "*.pdb", "sboms",
        "ort_format_model",  # Developer utilities for converting ONNX models.
    ))
    # Only ship Qt widgets, SVG support and the Windows/offscreen platform plugins.
    qt = deps / "PySide6"
    for path in (
        "__init__.py", "_config.py", "_git_pyside_version.py",
        "pyside6.abi3.dll", "QtCore.pyd", "QtGui.pyd", "QtWidgets.pyd", "QtSvg.pyd",
        "Qt6Core.dll", "Qt6Gui.dll", "Qt6Widgets.dll", "Qt6Svg.dll",
        "plugins/platforms/qwindows.dll", "plugins/platforms/qoffscreen.dll",
        "plugins/styles/qmodernwindowsstyle.dll", "plugins/iconengines/qsvgicon.dll",
        "plugins/imageformats/qico.dll", "plugins/imageformats/qsvg.dll",
    ):
        target = packages / "PySide6" / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(qt / path, target)


def compile_branding(stage: Path) -> None:
    """Use the README knight for both executables, the shortcut and the wizard."""
    from PySide6.QtCore import QRectF, Qt
    from PySide6.QtGui import QImage, QPainter, QColor
    from PySide6.QtSvg import QSvgRenderer
    from PIL import Image

    logo = QSvgRenderer(str(ROOT / "docs" / "download-windows.svg"))
    if not logo.elementExists("knight"):
        raise ValueError("Missing knight in download-windows.svg")
    icon = QImage(256, 256, QImage.Format.Format_ARGB32)
    icon.fill(Qt.GlobalColor.transparent)
    with QPainter(icon) as painter:
        logo.render(painter, "knight", QRectF(0, 0, 256, 256))
    icon.save(str(stage / "icon.png"))
    with Image.open(stage / "icon.png") as image:
        image.save(stage / "ChessVision.ico", sizes=[(n, n) for n in (16, 24, 32, 48, 64, 128, 256)])
    icon.fill(Qt.GlobalColor.transparent)
    with QPainter(icon) as painter:
        logo.render(painter, "knight", QRectF(44, 44, 168, 168))
    icon.save(str(stage / "knight.png"))
    sidebar = QImage(328, 628, QImage.Format.Format_RGB32)
    sidebar.fill(QColor("#112827"))
    with QPainter(sidebar) as painter:
        for row in range(8):
            for col in range(row % 2, 4, 2):
                painter.fillRect(82 * col, 82 * row - 14, 82, 82, QColor("#1d3937"))
        logo.render(painter, "knight", QRectF(82, 232, 164, 164))
    sidebar.save(str(stage / "sidebar.png"))


def build(out: Path, iscc: str) -> None:
    if sys.platform != "win32" or sys.version_info[:2] != (3, 12) or sys.maxsize < 2**32:
        raise SystemExit("Use Python 3.12 x64 on Windows.")
    version = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]["version"]
    out.mkdir(exist_ok=True, parents=True)
    (ROOT / "build").mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT / "build") as temp:
        stage = Path(temp)
        app = stage / "app"
        add_application(app)
        compile_branding(stage)
        add_runtime(stage, app)
        subprocess.run([WINDOWS / "compile.bat", version], cwd=stage, check=True)
        check = subprocess.run([app / "ChessVision.exe", "--check-install"], cwd=stage, timeout=90)
        if check.returncode:
            log = app / "check-install.log"
            raise RuntimeError(log.read_text("utf-8") if log.exists() else f"Check failed: {check.returncode}")
        print("Verified the offline app, HUD, ONNX model and Stockfish mate in two.", flush=True)
        subprocess.run([
            iscc, "/Q", f"/DAppVersion={version}", f"/DStage={stage}", f"/O{out}",
            WINDOWS / "ChessVision.iss",
        ], check=True)
    digest = f"{sha256(out / ASSET)}  {ASSET}\n"
    (out / (ASSET + ".sha256")).write_text(digest, encoding="ascii", newline="\n")
    print(digest, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "dist")
    parser.add_argument("--iscc", default=str(ROOT / ".tools" / "inno" / "ISCC.exe"))
    args = parser.parse_args()
    build(args.out.resolve(), args.iscc)
