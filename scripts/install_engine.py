"""Fetch the pinned upstream Windows x64 build for source checkouts."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

URL = ("https://github.com/official-stockfish/Stockfish/releases/download/"
       "sf_19/stockfish-windows-x86-64-universal.zip")
DIGEST = "3c8bf1f9ea66a09350a40df4f632288285ac206d99f33ab5842c408fc30b48a7"
DEST = Path(__file__).resolve().parents[1] / "assets" / "engine" / "stockfish.exe"


def install(target: Path = DEST) -> None:
    if target.is_file():
        return
    print("Fetching Stockfish 19 from the official release...")
    with urlopen(URL, timeout=90) as response:
        data = response.read(160 * 1024 * 1024)
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError("Stockfish download failed SHA-256 verification")
    with ZipFile(BytesIO(data)) as archive:
        member, = [n for n in archive.namelist() if n.lower().endswith(".exe")]
        binary = archive.read(member)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        staged = Path(temp) / "stockfish.exe"
        staged.write_bytes(binary)
        # On Windows rename refuses to overwrite an engine installed concurrently.
        try:
            staged.rename(target)
        except FileExistsError:
            if not target.is_file():
                raise


if __name__ == "__main__":
    install()
