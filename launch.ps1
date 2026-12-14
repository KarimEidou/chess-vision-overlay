$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

$ready = (Test-Path -LiteralPath $py) -and (Test-Path -LiteralPath "assets\engine\stockfish.exe")
if ($ready -and -not (Test-Path -LiteralPath ".venv\.chessvision-ready")) {
    try {
        & $py -c "import chess_overlay, PySide6, cv2, onnxruntime, chess, dxcam, mss" 2>$null
        $ready = $LASTEXITCODE -eq 0
    } catch {
        $ready = $false
    }
}
if (-not $ready) {
    Write-Host "Virtual environment not found. Running first-time setup..." -ForegroundColor Yellow
    & (Join-Path $PSScriptRoot "install.ps1") -NoPause
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}

$env:PYTHONPATH = Join-Path $PSScriptRoot "src"
& $py -m chess_overlay.main
exit $LASTEXITCODE
