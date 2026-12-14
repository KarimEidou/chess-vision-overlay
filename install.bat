@echo off
setlocal
cd /d "%~dp0"

set "NO_PAUSE=0"
for %%G in (%*) do if /I "%%~G"=="-NoPause" set "NO_PAUSE=1"

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" (
    echo.
    echo [ERROR] Installation failed with exit code %EXIT_CODE%.
    if "%NO_PAUSE%"=="0" pause
    exit /b %EXIT_CODE%
)

if "%NO_PAUSE%"=="0" (
    pause
)
exit /b 0
