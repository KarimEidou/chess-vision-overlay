@echo off
setlocal
rem Run in the private staging directory. Use an existing x64 prompt or find MSVC.
if /i "%VSCMD_ARG_TGT_ARCH%"=="x64" goto build
set "vswhere=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
for /f "delims=" %%i in ('"%vswhere%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath') do set "vs=%%i"
if not defined vs exit /b 1
call "%vs%\VC\Auxiliary\Build\vcvars64.bat" || exit /b 1
:build
set "version=%~1"
>version.h echo #define NUMERIC_VERSION %version:.=,%,0
>>version.h echo #define APP_VERSION "%version%"
rc /nologo /fo launcher.res /i . "%~dp0launcher.rc" || exit /b 1
cl /nologo /O2 /MT /I python\include "%~dp0launcher.c" launcher.res /Fe:app\ChessVision.exe /link /LIBPATH:python\libs python312.lib user32.lib /SUBSYSTEM:WINDOWS
exit /b %errorlevel%
