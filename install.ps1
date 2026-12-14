param(
    [switch]$IncludeDev,
    [switch]$BootstrapUv,
    [switch]$CreateDesktopShortcut,
    [switch]$NoPause
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot

function Install-ProjectUv {
    # Only the Windows download opts into fetching uv. Keep it beside the app.
    $url = "https://github.com/astral-sh/uv/releases/download/0.13.15/uv-x86_64-pc-windows-msvc.zip"
    $sha256 = "acd56d3aa1f34368c52f7f5d3230abdf3e17f43247c396c0096821f5219b5c6c"
    $tools = Join-Path $Root ".tools"
    [System.IO.Directory]::CreateDirectory($tools) | Out-Null
    $download = Join-Path $tools ([guid]::NewGuid().ToString() + ".zip")
    $staged = $download + ".tmp"
    $ProgressPreference = "SilentlyContinue"
    try {
        Write-Host "Downloading uv to set up Python 3.12..." -ForegroundColor Yellow
        Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $download -TimeoutSec 120
        $hasher = [System.Security.Cryptography.SHA256]::Create()
        $stream = [System.IO.File]::OpenRead($download)
        try {
            $digest = [BitConverter]::ToString($hasher.ComputeHash($stream)).Replace("-", "")
        } finally {
            $stream.Dispose()
            $hasher.Dispose()
        }
        if ($digest -ne $sha256) {
            throw "The uv download failed SHA-256 verification."
        }
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        $archive = [System.IO.Compression.ZipFile]::OpenRead($download)
        try {
            $entry = $archive.GetEntry("uv.exe")
            if (-not $entry) { throw "The uv archive is missing uv.exe." }
            [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $staged)
        } finally {
            $archive.Dispose()
        }
        [System.IO.File]::Move($staged, (Join-Path $tools "uv.exe"))
    } finally {
        Remove-Item -LiteralPath $download, $staged -Force -ErrorAction SilentlyContinue
    }
}

Write-Host ""
Write-Host "==================================================" -ForegroundColor Cyan
Write-Host "  ChessVision Overlay - Clean Windows Installer" -ForegroundColor Cyan
Write-Host "==================================================" -ForegroundColor Cyan
Write-Host "Install folder: $Root"
Write-Host ""

Push-Location -LiteralPath $Root
try {
    Write-Host "[1/4] Checking project files and assets..." -ForegroundColor Yellow

    $requiredFiles = @(
        "pyproject.toml",
        "src\chess_overlay\main.py",
        "assets\models\piece_classifier.onnx",
        "assets\models\model_meta.json",
        "scripts\install_engine.py"
    )
    if ($IncludeDev) { $requiredFiles += "scripts\download_piece_sets.py" }
    foreach ($color in "b", "w") {
        foreach ($piece in "P", "R", "N", "B", "Q", "K") {
            $requiredFiles += "assets\pieces\$color$piece.svg"
        }
    }
    foreach ($rel in $requiredFiles) {
        $full = Join-Path $Root $rel
        if (-not (Test-Path -LiteralPath $full -PathType Leaf)) {
            throw "Required file missing: $rel. Check the source checkout."
        }
    }

    # Prefer an existing local uv installation, then uv on PATH or Python.
    $bundledUv = Join-Path $Root ".tools\uv.exe"
    $uvExe = $null
    if ($BootstrapUv -and -not (Test-Path -LiteralPath $bundledUv -PathType Leaf)) {
        Install-ProjectUv
    }
    if (Test-Path -LiteralPath $bundledUv) {
        $uvExe = $bundledUv
    } else {
        $cmdUv = Get-Command uv -CommandType Application -ErrorAction SilentlyContinue
        if ($cmdUv) {
            $uvExe = $cmdUv.Source
        }
    }

    $venvDir = Join-Path $Root ".venv"
    $venvPy = Join-Path $venvDir "Scripts\python.exe"
    $installTarget = if ($IncludeDev) { ".[dev]" } else { "." }

    if ($uvExe) {
        Write-Host "[2/4] Creating isolated Python 3.12 virtual environment via uv..." -ForegroundColor Yellow
        Write-Host "      (If Python 3.12 is not installed on this PC, uv will download it automatically.)"
        if (-not (Test-Path -LiteralPath $venvPy)) {
            & $uvExe venv --python 3.12 $venvDir
            if ($LASTEXITCODE -ne 0) {
                throw "uv venv failed with exit code $LASTEXITCODE."
            }
        }

        Write-Host "[3/4] Installing dependencies into .venv..." -ForegroundColor Yellow
        & $uvExe pip install --python $venvPy -e $installTarget
        if ($LASTEXITCODE -ne 0) {
            throw "uv pip install failed with exit code $LASTEXITCODE."
        }
    } else {
        Write-Host "[2/4] Checking for a Python 3.12+ environment..." -ForegroundColor Yellow
        if (-not (Test-Path -LiteralPath $venvPy)) {
            $sysPy = $null
            $checkPython = "import sys; sys.exit(sys.version_info < (3, 12) or sys.maxsize < 2**32)"
            foreach ($candidate in "py -3.12", "python", "py -3") {
                $name, $arg = $candidate.Split(" ")
                if (-not (Get-Command $name -CommandType Application -ErrorAction SilentlyContinue)) { continue }
                $pyArgs = @()
                if ($arg) { $pyArgs += $arg }
                # Windows PowerShell treats a missing launcher version on stderr
                # as a terminating error when ErrorActionPreference is Stop.
                try { & $name @pyArgs -c $checkPython 2>$null } catch { continue }
                if ($LASTEXITCODE -eq 0) {
                    $sysPy = $name
                    break
                }
            }
            if (-not $sysPy) {
                throw "Install 64-bit Python 3.12 from python.org or install uv, then try again."
            }
            & $sysPy @pyArgs -m venv $venvDir
            if ($LASTEXITCODE -ne 0) {
                throw "python -m venv failed with exit code $LASTEXITCODE."
            }
        }

        Write-Host "[3/4] Installing dependencies into .venv via pip..." -ForegroundColor Yellow
        & $venvPy -I -m ensurepip --upgrade
        if ($LASTEXITCODE -ne 0) { throw "Could not initialize pip." }
        & $venvPy -I -m pip install -e $installTarget
        if ($LASTEXITCODE -ne 0) {
            throw "pip install failed with exit code $LASTEXITCODE."
        }
    }

    # Register .venv DLL directories automatically at Python startup so native extensions
    # like onnxruntime always find msvc-runtime DLLs even on fresh PCs without VC++ Redistributable.
    $sitePackages = Join-Path $venvDir "Lib\site-packages"
    if (Test-Path -LiteralPath $sitePackages) {
        $pthPath = Join-Path $sitePackages "_chess_overlay_dll_paths.pth"
        $pthLine = 'import os, pathlib, sys; _p = pathlib.Path(sys.prefix); sys._chess_overlay_dll_handles = [os.add_dll_directory(str(d)) for d in (_p, _p / "Scripts", _p / "DLLs") if d.is_dir()] if hasattr(os, "add_dll_directory") else []'
        [System.IO.File]::WriteAllText($pthPath, $pthLine + "`r`n", (New-Object System.Text.UTF8Encoding($false)))
    }

    # 4. Keep local engines intact. Bootstrap missing assets in a source checkout.
    & $venvPy (Join-Path $Root "scripts\install_engine.py")
    if ($LASTEXITCODE -ne 0) { throw "Could not install Stockfish." }
    if ($IncludeDev) {
        & $venvPy (Join-Path $Root "scripts\download_piece_sets.py") --tests-only
        if ($LASTEXITCODE -ne 0) { throw "Could not install the test piece sets." }
    }
    Write-Host "[4/4] Verifying installation (imports, ONNX model, Stockfish)..." -ForegroundColor Yellow
    $verifyScript = @'
import subprocess
from importlib.metadata import version
from pathlib import Path

import chess_overlay
import chess
import cv2
import dxcam
import mss
import numpy as np
import onnxruntime
import PIL
import PySide6

from chess_overlay.config import get_default_model_path, get_default_stockfish_path, get_project_root
from chess_overlay.vision.piece_classifier import PieceClassifier

installed_version = version("chess-vision-overlay")
assert installed_version == chess_overlay.__version__, (
    f"Installed version {installed_version} differs from source {chess_overlay.__version__}"
)
assert get_project_root().resolve() == Path.cwd().resolve(), (
    f"Unexpected project root: {get_project_root()} != {Path.cwd()}"
)

model_path = Path(get_default_model_path())
assert model_path.is_file(), f"Missing model: {model_path}"
clf = PieceClassifier(model_path=model_path)
res = clf.classify_board(np.zeros((256, 256, 3), dtype=np.uint8))
assert len(res.grid) == 8 and len(res.grid[0]) == 8, "Unexpected classifier output shape"

sf_path = Path(get_default_stockfish_path())
assert sf_path.is_file(), f"Missing Stockfish: {sf_path}"
res = subprocess.run(
    [str(sf_path)],
    input="uci\nquit\n",
    capture_output=True,
    text=True,
    timeout=10,
    check=False,
)
assert res.returncode == 0 and "uciok" in res.stdout.splitlines(), (
    f"Stockfish UCI check failed for {sf_path}: {res.stderr or res.stdout}"
)
print(f"Verified ChessVision Overlay v{chess_overlay.__version__} (ONNX + Stockfish OK)")
'@
    $verifyScript | & $venvPy -I -
    if ($LASTEXITCODE -ne 0) {
        throw "Post-install verification failed."
    }

    Set-Content -LiteralPath (Join-Path $venvDir ".chessvision-ready") -Value "verified" -Encoding ASCII
    if ($CreateDesktopShortcut) {
        $desktop = [Environment]::GetFolderPath("Desktop")
        $shortcutPath = Join-Path $desktop "ChessVision Overlay.lnk"
        $wsh = New-Object -ComObject WScript.Shell
        $sc = $wsh.CreateShortcut($shortcutPath)
        $sc.TargetPath = Join-Path $Root "launch.bat"
        $sc.WorkingDirectory = $Root
        $sc.Description = "Launch ChessVision Overlay"
        $sc.Save()
        Write-Host "Created Desktop shortcut: $shortcutPath" -ForegroundColor Green
    }

    Write-Host ""
    Write-Host "==================================================" -ForegroundColor Green
    Write-Host "  Installation complete!" -ForegroundColor Green
    Write-Host "==================================================" -ForegroundColor Green
    Write-Host "Double-click 'launch.bat' (or run '.\launch.ps1') to start ChessVision Overlay."
    Write-Host ""
}
finally {
    Pop-Location
}
