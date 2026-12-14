; ISCC receives the version, staging directory and output directory from build_installer.py.
#define Name "ChessVision Overlay"
#define Project "https://github.com/KarimEidou/chess-vision-overlay"

[Setup]
AppId={{C57249EB-00D1-4363-970F-61CC5D46624E}
AppName={#Name}
AppVersion={#AppVersion}
AppPublisher=KarimEidou
AppPublisherURL={#Project}
AppSupportURL={#Project}/issues
AppUpdatesURL={#Project}/releases/latest
VersionInfoVersion={#AppVersion}.0
VersionInfoDescription={#Name} Setup
VersionInfoProductName={#Name}
OutputBaseFilename=ChessVision-Setup-x64
SetupIconFile={#Stage}\ChessVision.ico
WizardSmallImageFile={#Stage}\knight.png
WizardSmallImageFileDynamicDark={#Stage}\knight.png
WizardImageFile={#Stage}\sidebar.png
WizardImageFileDynamicDark={#Stage}\sidebar.png
WizardStyle=modern dynamic windows11
WizardSizePercent=110,100
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.17763
DefaultDirName={localappdata}\Programs\{#Name}
DisableDirPage=yes
DisableProgramGroupPage=yes
DisableWelcomePage=yes
DisableReadyPage=no
UninstallDisplayIcon={app}\ChessVision.exe
UninstallDisplayName={#Name}
RestartApplications=no
Compression=lzma2/normal
SolidCompression=yes

[Messages]
WizardReady=Install {#Name}
ReadyLabel1=Version {#AppVersion} for Windows x64
ReadyLabel2b=Click Install to add ChessVision to your Start menu.
FinishedHeadingLabel=ChessVision is ready
FinishedLabel=Open a practice board and launch ChessVision. You can find it in the Start menu at any time.

[Files]
Source: "{#Stage}\app\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs

[Icons]
Name: "{userprograms}\{#Name}"; Filename: "{app}\ChessVision.exe"; WorkingDir: "{app}"; AppUserModelID: "ChessVision.Overlay"

[Run]
Filename: "{app}\ChessVision.exe"; WorkingDir: "{app}"; Description: "Launch {#Name}"; Flags: nowait postinstall skipifsilent

[Code]
procedure AddDetail(var Y: Integer; Caption: String; Heading: Boolean);
var
  Line: TNewStaticText;
begin
  Line := TNewStaticText.Create(WizardForm);
  Line.Parent := WizardForm.ReadyPage;
  Line.AutoSize := False;
  Line.ShowAccelChar := False;
  Line.WordWrap := True;
  Line.Width := Line.Parent.ClientWidth;
  Line.Top := Y;
  if Heading then Line.Font.Style := [fsBold];
  Line.Caption := Caption;
  Line.AdjustHeight;
  Y := Y + Line.Height;
  if Heading then Y := Y + ScaleY(4) else Y := Y + ScaleY(16);
end;

procedure InitializeWizard;
var
  Y: Integer;
begin
  Y := ScaleY(40);
  AddDetail(Y, 'Ready to use offline', True);
  AddDetail(Y, 'Setup includes Stockfish 19, the board recognition model and Python 3.12. No additional downloads are needed.', False);
  AddDetail(Y, 'Install location for your account', True);
  AddDetail(Y, WizardDirValue, False);
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Key, Command, Expected: String;
begin
  if CurUninstallStep = usUninstall then begin
    Key := 'Software\Microsoft\Windows\CurrentVersion\Run';
    Expected := ExpandConstant('"{app}\ChessVision.exe" -m chess_overlay.main');
    { A separate source checkout may own the same startup setting. }
    if RegQueryStringValue(HKCU, Key, 'ChessVisionOverlay', Command) then
      if CompareText(Command, Expected) = 0 then
        RegDeleteValue(HKCU, Key, 'ChessVisionOverlay');
  end;
end;
