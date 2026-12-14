<a href="https://github.com/KarimEidou/chess-vision-overlay/releases/latest/download/ChessVision-Setup-x64.exe">
  <picture>
    <source media="(max-width: 760px)" srcset="docs/download-mobile.svg">
    <img src="docs/download-windows.svg" width="100%" alt="ChessVision Overlay — Download the Windows x64 installer (.exe)">
  </picture>
</a>

https://github.com/user-attachments/assets/f1a705a7-5eb2-4974-bd89-1597a54955a1

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#keyboard-shortcuts">Shortcuts</a> ·
  <a href="https://github.com/KarimEidou/chess-vision-overlay/releases/latest">Releases</a> ·
  <a href="VALIDATION.md">Tests</a>
</p>

**ChessVision Overlay** reads a chessboard on your screen and draws Stockfish’s suggestions directly over the pieces. Compare up to three lines, preview the next reply, or switch to a compact move display. Piece recognition and analysis run locally on Windows.

## Quick start

1. [**Download the Windows installer**](https://github.com/KarimEidou/chess-vision-overlay/releases/latest/download/ChessVision-Setup-x64.exe) for Windows 10 or 11 x64. The 143 MB download includes Stockfish 19, Python and the board recognition model.
2. Open **ChessVision-Setup-x64.exe**, click **Install**, then **Finish**. ChessVision opens automatically. You can launch it again from **Start → ChessVision Overlay**.
3. Open a practice board. When ChessVision finds it, the best move appears as a green arrow. If you see several boards, click **Region** and select the one you want.

> [!IMPORTANT]
> Use engine assistance only where the rules allow it. Autoplay is optional and moves your real pointer. The 29-second demo uses a local practice board with simulated input.

<details>
<summary>Setup, updates and removal</summary>

Setup installs into `%LOCALAPPDATA%\Programs\ChessVision Overlay` for your Windows account. Installation and first launch work offline. No administrator access or separate Python installation is required. You can select a different compatible UCI engine in **Setup**.

The installer is unsigned, so Windows may show an unknown-publisher warning. Download it from [GitHub Releases](https://github.com/KarimEidou/chess-vision-overlay/releases/latest). To verify your download, compare the result of `Get-FileHash .\ChessVision-Setup-x64.exe` in PowerShell with the [published SHA-256 checksum](https://github.com/KarimEidou/chess-vision-overlay/releases/latest/download/ChessVision-Setup-x64.exe.sha256).

To update, close ChessVision and run the new installer. To uninstall, open **Windows Settings → Apps**, select **ChessVision Overlay** and choose **Uninstall**. Settings, studies, calibration and logs stay in the installation folder. The installer keeps any earlier ZIP or source installations separate.

</details>

<details>
<summary>Install from source</summary>

1. Install [Python 3.12 for Windows](https://www.python.org/downloads/windows/) or [uv](https://docs.astral.sh/uv/getting-started/installation/). Use a 64-bit installation. The installer can use uv to fetch Python 3.12.
2. Clone the repository or extract the full source into a writable folder. Keep the `assets`, `src`, and `scripts` folders together.
3. Double-click **install.bat**. First setup needs internet access for Python packages and Stockfish. It creates a local `.venv`, verifies the model, checks the engine's UCI response, and leaves any existing engine in place.
4. Double-click **launch.bat**. The launcher can also run setup on first use. Keep the checkout in its original location or rerun setup in a fresh checkout after moving.

PowerShell users can run `.\install.ps1` and `.\launch.ps1`. Add `-BootstrapUv` to download a local copy of uv or `-CreateDesktopShortcut` to create a shortcut during installation.

</details>

## Analyze a position

<img src="docs/hud.png" width="33%" align="right" alt="ChessVision showing Nf3, an evaluation of +0.38 and the arrow controls">

Keep the board unobstructed and aim for at least 320 pixels across. In **Board**, choose a monitor and check the orientation. If the position changes without an update, click **Rescan**.

Choose a preset, then select an **Engine Lines** row to highlight its move. Turn on **Reply Arrow** under **Overlay** to see Stockfish’s predicted response.

| Preset | Search limit | Lines |
|---|---|---|
| Bullet | Depth 12 or 140 ms | 1 |
| Blitz | Depth 15 or 300 ms | 2 |
| Deep | Depth 18 | 3 |

All three presets request 60 scans per second. Actual throughput varies with capture, recognition and system load. See [validation results](VALIDATION.md) for measurements and limits.

The HUD shows the move, evaluation from White's perspective, and side to move. A question mark means the turn is uncertain. The vision percentage is the average confidence over 64 squares. Hover over it for the least certain square and the latest tracking note. A high confidence score can still accompany a recognition error.

<br clear="right">

## Keyboard shortcuts

| Shortcut | Action |
|---|---|
| Alt+A | Start or stop autoplay |
| Alt+H | Hide or restore the HUD |
| Alt+M | Toggle compact view |
| Alt+O | Show or hide arrows |
| Alt+P | Pause or resume scanning |
| Alt+R | Rescan the board |

## Autoplay on a practice board

1. Enable global hotkeys and automatic turn tracking. Focus the practice board. Press **Alt+A** and release the keys. **AUTO** indicates that the feature is on. The arrows disappear, and the evaluation bar remains available if enabled.
2. ChessVision plays the bottom side. It waits for a confirmed turn and a final engine result, then checks the visible board before acting. On an ambiguous midgame board, make a manual move or wait for the opponent to move. Restart with **Alt+A** if the initial search times out.
3. Keep the pointer free during the move. The app verifies the resulting placement, including an immediate legal reply. A missed click can trigger one drag retry after fresh checks. For a promotion, select the piece if prompted. The app waits up to 30 seconds for confirmation and never drags through the picker.
4. Use **Alt+A** to stop. Pausing or rescanning also stops autoplay. Temporary focus loss can suspend it and trigger a fresh board check on return. Stop it explicitly before switching activities.

**Play for win** can choose another sound line to avoid revisiting a position. History starts when autoplay locks onto the board. The feature cannot guarantee a win or reconstruct unobserved move history. Automatic end-of-game detection uses the verified position and supported result panels. Arbitrary site dialogs may require manual intervention.

## Local data

Settings, logs, optional calibration data and saved positions (`studies.jsonl`) stay in the installation folder, or the checkout folder when running from source. Logs and studies may contain positions and local paths. Review any diagnostics before sharing them.

## Development and verification

From the checkout root, install test dependencies and 120 SVG fixtures, then run the checks.

```powershell
.\install.ps1 -IncludeDev -NoPause
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m scripts.replay_checks
.\.venv\Scripts\python.exe -m scripts.validation_positions
.\.venv\Scripts\python.exe -m scripts.validation_positions --small
.\.venv\Scripts\python.exe -m scripts.stress_overlay --games 6 --plies 80
.\.venv\Scripts\python.exe -m scripts.benchmark_overlay
.\.venv\Scripts\python.exe -m scripts.release_checks reports/render
```

The default tests use offscreen Qt, synthetic boards, mocked shortcuts and simulated input. To run the separate live capture smoke test on an interactive desktop, use `.\.venv\Scripts\python.exe -m pytest -q -m live_capture`. It reads a small area of the screen in memory.

For model development, use a separate checkout. Install the `train` extra, run `python -m scripts.download_piece_sets` there to fetch all art and generate a manifest, then run `python -m scripts.train_piece_model`. Training replaces the model and its metadata.

### Build the Windows installer

Use a Git checkout of this revision, x64 Python 3.12 and Visual Studio Build Tools with the x64 C++ toolchain and Windows SDK. The following commands prepare a local copy of uv, the Python dependencies and a portable Inno Setup compiler, then write the offline installer and its SHA-256 checksum to `dist`.

```powershell
.\install.ps1 -BootstrapUv -NoPause
.\scripts\windows\install_compiler.ps1
.\.venv\Scripts\python.exe -m scripts.build_installer
```

The build runs an offscreen check with the bundled runtime. On a clean Windows test account, `.\scripts\windows\test_installer.ps1` also checks installation, Start menu registration, reinstallation, settings preservation and removal. To build the optional first-run ZIP from a committed tree, run `python -m scripts.build_windows`.

## License

The original project is offered under the [GNU General Public License, version 3 or later](LICENSE). See [component notices and artwork credits](THIRD_PARTY.md) for the bundled pieces, model and external dependencies.
