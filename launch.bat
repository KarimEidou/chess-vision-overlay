@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" goto setup
if not exist "assets\engine\stockfish.exe" goto setup
if not exist ".venv\.chessvision-ready" (
    ".venv\Scripts\python.exe" -c "import chess_overlay, PySide6, cv2, onnxruntime, chess, dxcam, mss" >nul 2>&1
    if errorlevel 1 goto setup
)
goto launch
:setup
    echo Virtual environment not found. Running first-time setup...
    echo.
    call "%~dp0install.bat" -NoPause
    if errorlevel 1 (
        echo.
        echo [ERROR] First-time setup failed. See error details above.
        pause
        exit /b 1
    )
:launch
set "PYTHONPATH=%~dp0src"
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" -m chess_overlay.main
) else (
    ".venv\Scripts\python.exe" -m chess_overlay.main
    if errorlevel 1 pause
)
