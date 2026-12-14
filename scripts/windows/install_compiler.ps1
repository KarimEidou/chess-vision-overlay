# Place a checksum-verified portable Inno Setup compiler under the checkout's .tools.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$tools = Join-Path $PSScriptRoot '..\..\.tools'
$tools = [IO.Directory]::CreateDirectory($tools).FullName
$installer = Join-Path $tools 'innosetup-6.7.4.exe'
$target = Join-Path $tools 'inno'
if (-not (Test-Path -LiteralPath $installer)) {
    $url = 'https://github.com/jrsoftware/issrc/releases/download/is-6_7_4/innosetup-6.7.4.exe'
    Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $installer -TimeoutSec 120
}
if ((Get-FileHash -LiteralPath $installer -Algorithm SHA256).Hash -ne
    'a549929319f9120716677c685535ca4671e4b937b5fdc87e2585f32d8eb30e8c') {
    throw 'Inno Setup failed SHA-256 verification.'
}
$options = "/PORTABLE=1 /CURRENTUSER /VERYSILENT /NORESTART /SUPPRESSMSGBOXES /DIR=""$target"""
$compiler = Start-Process -FilePath $installer -ArgumentList $options -WindowStyle Hidden -Wait -PassThru
if ($compiler.ExitCode -ne 0 -or -not (Test-Path -LiteralPath "$target\ISCC.exe")) {
    throw 'Could not prepare the portable Inno Setup compiler.'
}
