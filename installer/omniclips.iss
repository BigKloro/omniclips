; Built by installer/build.py, which passes AppVersion and Stage.
[Setup]
AppId={{6E0B5B0C-3C0D-4B7B-9A55-0C1E6A3D7F21}
AppName=OmniClips Studio
AppVersion={#AppVersion}
AppPublisher=Darrent Mathew
DefaultDirName={localappdata}\Programs\OmniClips
PrivilegesRequired=lowest
DisableDirPage=yes
DisableProgramGroupPage=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputBaseFilename=OmniClips-Setup-{#AppVersion}
SetupIconFile={#Stage}\omniclips.ico
UninstallDisplayIcon={app}\omniclips.ico
Compression=lzma2
LZMANumBlockThreads=4
WizardStyle=modern

[InstallDelete]
; Drop stale modules from a previous version. User data lives in {localappdata}\OmniClips.
Type: filesandordirs; Name: "{app}\app"
Type: filesandordirs; Name: "{app}\bin"
Type: filesandordirs; Name: "{app}\python"

[Files]
Source: "{#Stage}\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion

[Tasks]
Name: desktopicon; Description: "Create a desktop shortcut"

[Icons]
Name: "{autoprograms}\OmniClips Studio"; Filename: "{app}\python\pythonw.exe"; Parameters: """{app}\app\installer\launcher.py"""; IconFilename: "{app}\omniclips.ico"
Name: "{autodesktop}\OmniClips Studio"; Filename: "{app}\python\pythonw.exe"; Parameters: """{app}\app\installer\launcher.py"""; IconFilename: "{app}\omniclips.ico"; Tasks: desktopicon

[Run]
Filename: "{app}\python\pythonw.exe"; Parameters: """{app}\app\installer\launcher.py"""; Description: "Launch OmniClips Studio"; Flags: postinstall nowait skipifsilent

[UninstallDelete]
; .pyc files written at runtime
Type: filesandordirs; Name: "{app}\app"
Type: filesandordirs; Name: "{app}\python"
