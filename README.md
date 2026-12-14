<a href="https://github.com/KarimEidou/chess-vision-overlay/releases/latest/download/ChessVision-Windows-x64.zip">
  <picture>
    <source media="(max-width: 760px)" srcset="docs/download-mobile.svg">
    <img src="docs/download-windows.svg" width="100%" alt="ChessVision Overlay — Download for Windows x64 (ZIP)">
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

1. [**Download ChessVision for Windows x64**](https://github.com/KarimEidou/chess-vision-overlay/releases/latest/download/ChessVision-Windows-x64.zip) and choose **Extract All**. Pick a writable folder where you want to keep the app.
2. Double-click **Start ChessVision.bat** beside the `app` folder. First launch needs internet access to set up Python 3.12, dependencies and Stockfish 19. No separate Python installation is required.
3. Open a practice board. When ChessVision finds it, the best move appears as a green arrow. If you see several boards, click **Region** and select the one you want.

> [!IMPORTANT]
> Use engine assistance only where the rules allow it. Autoplay is optional and moves your real pointer. The 29-second demo uses a local practice board with simulated input.

<details>
<summary>Setup, updates and removal</summary>

Keep **Start ChessVision.bat** and the `app` folder together. Launch from the extracted folder each time. The first run downloads [uv](https://github.com/astral-sh/uv/releases/tag/0.13.15) and the [official Stockfish 19 Windows x64 build](https://github.com/official-stockfish/Stockfish/releases/tag/sf_19). The installer verifies both archives against pinned SHA-256 hashes. You can select a different compatible local UCI engine in **Setup**.

To update, close the app and extract the next release into a fresh folder. To remove it, disable **Launch on Startup**, exit ChessVision, and remove the extracted folder and any shortcut you created. Save any studies you want to keep first.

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

Settings, logs, optional calibration data, and optional saved positions (`studies.jsonl`) stay in the project folder and are excluded from Git. Logs and studies may contain positions and local paths. Review any diagnostics before sharing them.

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

To build the Windows download from a Git checkout, run `python -m scripts.build_windows`. The command packages the committed files at `HEAD` and writes the ZIP and `SHA256SUMS.txt` to `dist`. Use `--ref v1.4.0` to build that release.

## License

The original project is offered under the [GNU General Public License, version 3 or later](LICENSE). See [component notices and artwork credits](THIRD_PARTY.md) for the bundled pieces, model and external dependencies.
