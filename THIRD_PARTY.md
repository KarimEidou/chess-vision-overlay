# Components and artwork

## Files in this checkout

- `assets/pieces/*.svg` contains the 12 **cburnett** chess pieces by Colin M. L. Burnett. The files match the [Lichess cburnett set](https://github.com/lichess-org/lila/tree/63d3e5025b18497003f2590959d7f00e48ebbd89/public/piece/cburnett) byte for byte. [Lichess credits the author under GPL version 2 or later](https://github.com/lichess-org/lila/blob/63d3e5025b18497003f2590959d7f00e48ebbd89/COPYING.md). The [GPL version 3 text](LICENSE) is included.
- `assets/models/piece_classifier.onnx` is the project's 13-class square classifier. [Model metadata](assets/models/model_meta.json) lists the input format, 24 training styles and four validation styles. [Training code](scripts/train_piece_model.py) renders synthetic squares and exports the model. The project license covers the original code and weights to the extent the project authors hold those rights. It does not change the licenses of the source art.

## Offline Windows installer

- The installer uses [Inno Setup 6.7.4](https://github.com/jrsoftware/issrc/releases/tag/is-6_7_4). The [native launcher and installer source](https://github.com/KarimEidou/chess-vision-overlay/tree/main/scripts/windows) and [build script](https://github.com/KarimEidou/chess-vision-overlay/blob/main/scripts/build_installer.py) are part of this project.
- The installed `src` folder contains the application code. A private [CPython 3.12.16 runtime](https://github.com/astral-sh/python-build-standalone/releases/tag/20261201) includes its license in `PYTHON-LICENSE.txt`. See [CPython source](https://github.com/python/cpython/tree/v3.12.16). The [Windows package list](scripts/windows/requirements.txt) records versions and hashes. Libraries and package notices are under `Lib\site-packages`.
- Stockfish 19 runs as a separate process. The installer includes the official, unmodified x64 engine and the accompanying source, scripts, authors and GPL v3 license in `assets\engine\stockfish`. See [Stockfish 19](https://github.com/official-stockfish/Stockfish/tree/sf_19) and [the network files](https://github.com/official-stockfish/networks).
- Qt, PySide6 Essentials and Shiboken 6.12.1 are provided as separate, replaceable libraries under the GNU LGPL v3. The installer includes `LGPL-3.0-only.txt` and `LICENSE`. Matching source archives are available for [Qt Base](https://download.qt.io/archive/qt/6.12/6.12.1/submodules/qtbase-everywhere-src-6.12.1.tar.xz), [Qt SVG](https://download.qt.io/archive/qt/6.12/6.12.1/submodules/qtsvg-everywhere-src-6.12.1.tar.xz) and [PySide and Shiboken](https://download.qt.io/official_releases/QtForPython/pyside6/PySide6-6.12.1-src/pyside-setup-everywhere-src-6.12.1.tar.xz). See [Qt third-party code](https://doc.qt.io/qt-6/licenses-used-in-qt.html).
- [python-chess](https://pypi.org/project/chess/1.11.2/) is included as Python source under GPL version 3 or later. The Visual C++ runtime DLLs are provided with the [runtime package](https://pypi.org/project/msvc-runtime/14.51.36231/) and accompanying notices.

## ZIP and source setup

- The Windows ZIP downloads [uv 0.13.15](https://github.com/astral-sh/uv/releases/tag/0.13.15) from Astral on first launch to manage Python 3.12 and the local environment. See the [uv project](https://github.com/astral-sh/uv/tree/0.13.15) for source and license notices.
- Source setup fetches the [official Stockfish 19 Windows x64 universal release](https://github.com/official-stockfish/Stockfish/releases/tag/sf_19) if there is no local engine. [Stockfish source at the release tag](https://github.com/official-stockfish/Stockfish/tree/sf_19) and its [GPL license](https://github.com/official-stockfish/Stockfish/blob/sf_19/Copying.txt) are available upstream. An existing engine may have a different version and source. This source tree excludes engine executables.
- [python-chess](https://github.com/niklasf/python-chess) is used for move validation and engine communication under GPL version 3 or later. [PySide6](https://doc.qt.io/qtforpython-6/licenses.html) provides the Qt interface. Python dependencies and optional training tools are listed in [pyproject.toml](pyproject.toml). Their installed distributions include their own notices.
- Tests and training download additional SVGs from a fixed [Lichess revision](https://github.com/lichess-org/lila/tree/63d3e5025b18497003f2590959d7f00e48ebbd89/public/piece). Authorship and terms vary by style. See [the artwork credits](https://github.com/lichess-org/lila/blob/63d3e5025b18497003f2590959d7f00e48ebbd89/COPYING.md) before reusing any set. The test and training downloads stay outside version control.

## Showcase

The practice board in the README video uses the bundled cburnett pieces by Colin M. L. Burnett with adjusted colors and shadows. The video shows ChessVision 1.4.0 and a local Stockfish development build. The moves, timing and pointer animations were edited for the demonstration.
