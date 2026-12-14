param(
    [string]$Installer = "$PSScriptRoot\..\..\dist\ChessVision-Setup-x64.exe",
    [switch]$LongPath
)

# Run only on a machine without an existing installation. Never replace a user's shortcut.
$ErrorActionPreference = "Stop"
$Installer = (Resolve-Path -LiteralPath $Installer).Path
$reg = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\{C57249EB-00D1-4363-970F-61CC5D46624E}_is1'
$link = Join-Path ([Environment]::GetFolderPath('Programs')) 'ChessVision Overlay.lnk'
if ((Test-Path -LiteralPath $reg) -or (Test-Path -LiteralPath $link)) {
    throw "Use a clean Windows test account with no ChessVision install or Start shortcut."
}
$temp = Join-Path ([IO.Path]::GetTempPath()) ("ChessVision test " + [guid]::NewGuid())
# Regression case for Inno's temporary files inside nested package directories.
if ($LongPath) { $temp = $temp.PadRight(159, 'x') }
$app = Join-Path $temp "ChessVision.exe"
$uninstaller = Join-Path $temp "unins000.exe"
$settings = Join-Path $temp "config.json"
$state = '{"ui":{"compact_mode":true}}'

function Invoke-TestProgram([string]$Program, [string]$Options) {
    $process = Start-Process -FilePath $Program -ArgumentList $Options -WindowStyle Hidden -PassThru -Wait
    if ($process.ExitCode -ne 0) {
        $log = Join-Path $temp "check-install.log"
        if (Test-Path -LiteralPath $log) { Get-Content -LiteralPath $log }
        throw "$Program failed with exit code $($process.ExitCode)"
    }
}

$options = '/VERYSILENT /SUPPRESSMSGBOXES /NORESTART'
try {
    foreach ($mode in 'Install', 'Reinstall') {
        Invoke-TestProgram $Installer "$options /DIR=""$temp"""
        $entry = Get-ItemProperty -LiteralPath $reg
        if ($entry.InstallLocation.TrimEnd('\') -ne $temp -or $entry.DisplayName -ne 'ChessVision Overlay') {
            throw "Invalid uninstall record."
        }
        if ($entry.DisplayVersion -ne (Get-Item -LiteralPath $app).VersionInfo.ProductVersion) {
            throw "Wrong program version."
        }
        $shortcut = (New-Object -ComObject WScript.Shell).CreateShortcut($link)
        if ($shortcut.TargetPath -ne $app -or $shortcut.WorkingDirectory -ne $temp) {
            throw "Invalid Start menu shortcut."
        }
        if ($mode -eq 'Install') {
            if (Test-Path -LiteralPath $settings) { throw "Installer included private settings." }
            [IO.File]::WriteAllText($settings, $state)
        }
        Invoke-TestProgram $shortcut.TargetPath '--check-install'
        if ([IO.File]::ReadAllText($settings) -ne $state) { throw "Changed settings." }
        Write-Host "$mode OK. Verified v$($entry.DisplayVersion), Start shortcut, GUI, model, engine and settings."
    }
} finally {
    if (Test-Path -LiteralPath $uninstaller) {
        Invoke-TestProgram $uninstaller $options
    }
}
foreach ($removed in $reg, $link, $app, "$temp\assets\engine\stockfish.exe", "$temp\python312.dll") {
    if (Test-Path -LiteralPath $removed) { throw "Uninstall left $removed behind." }
}
if ([IO.File]::ReadAllText($settings) -ne $state) { throw "Uninstall changed saved data." }
Remove-Item -LiteralPath $settings
[IO.Directory]::Delete($temp)
Write-Host "Uninstall OK. Saved settings preserved and installed files removed."
