@echo off
setlocal
cd /d "%~dp0app" || goto missing
if not exist install.ps1 goto missing
if not exist ".venv\Scripts\python.exe" goto setup
if not exist ".venv\.chessvision-ready" goto setup
if not exist "assets\engine\stockfish.exe" goto setup
goto ready

:setup
echo First launch needs internet access for Python, the app libraries and Stockfish.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\install.ps1" -BootstrapUv -NoPause
if errorlevel 1 goto failed

:ready
if /i "%~1"=="--setup-only" exit /b 0
call ".\launch.bat"
exit /b %errorlevel%

:missing
echo Choose Extract All on the ZIP and keep the app folder beside this launcher.
goto error
:failed
echo Setup failed. Check the error above and run Start ChessVision again.
:error
if /i not "%~1"=="--setup-only" pause
exit /b 1
