"""Build the first-run Windows ZIP from a committed tree, excluding local state."""

import argparse
import hashlib
from io import BytesIO
from pathlib import Path
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
ASSET = "ChessVision-Windows-x64.zip"
START = "Start ChessVision.bat"


def build(ref: str, out: Path) -> Path:
    revision = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", ref + "^{tree}"], cwd=ROOT, text=True
    ).strip()
    tracked = subprocess.check_output(
        [
            "git", "archive", "--format=zip", revision, "--",
            "LICENSE", "README.md", "THIRD_PARTY.md", "VALIDATION.md", "BENCHMARKS.md",
            "pyproject.toml", "install.bat", "install.ps1", "launch.bat", "launch.ps1",
            "assets/models/model_meta.json", "assets/models/piece_classifier.onnx",
            "assets/pieces/*.svg", "src/*.py", "scripts/*.py", f"scripts/windows/{START}",
            "tests/*.py", "docs/*.svg", "docs/hud.png",
        ],
        cwd=ROOT,
    )
    out.mkdir(parents=True, exist_ok=True)
    dest = out / ASSET
    with ZipFile(BytesIO(tracked)) as source, ZipFile(dest, "w") as bundle:
        for name in sorted(source.namelist()):
            if name.endswith("/"):
                continue
            data = source.read(name)
            target = START if name == f"scripts/windows/{START}" else f"app/{name}"
            if name.endswith((".bat", ".ps1")):
                data = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
            info = ZipInfo(target)
            info.create_system = 0
            info.external_attr = 0x20
            bundle.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    with ZipFile(dest) as bundle:
        for name in (START, "app/launch.bat", "app/install.ps1", "app/assets/models/piece_classifier.onnx",
                     "app/src/chess_overlay/main.py", "app/scripts/install_engine.py", "app/LICENSE"):
            bundle.getinfo(name)
        if bad := bundle.testzip():
            raise ValueError(f"Corrupt ZIP member: {bad}")
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    check = f"{digest}  {ASSET}\n"
    (out / "SHA256SUMS.txt").write_text(check, encoding="ascii", newline="\n")
    print(check, end="")
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", default="HEAD")
    parser.add_argument("--out", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    build(args.ref, args.out)
