; Inno Setup 6 script: a per-user install of Sharpsight (no admin), with a Start menu
; shortcut, Sharpsight offered for video files, and an uninstaller in Settings' apps list.
; scripts\package.ps1 -Installer runs it, defining AppVersion and SourceDir (the laid-out
; Sharpsight folder).

#ifndef AppVersion
  #error Define AppVersion (ISCC /DAppVersion=x.y.z)
#endif
#ifndef SourceDir
  #error Define SourceDir (ISCC /DSourceDir=path\to\Sharpsight)
#endif

[Setup]
; Never change: it's how Windows knows later versions are the same program.
AppId={{177FD7A4-7BC6-4FE3-82D2-716F8434CE72}
AppName=Sharpsight
AppVersion={#AppVersion}
AppVerName=Sharpsight {#AppVersion}
AppPublisher=Sharpsight
AppPublisherURL=https://github.com/evulnet/sharpsight
AppSupportURL=https://github.com/evulnet/sharpsight/issues
AppUpdatesURL=https://github.com/evulnet/sharpsight/releases
DefaultDirName={localappdata}\Programs\Sharpsight
DisableDirPage=auto
DisableProgramGroupPage=yes
DisableReadyPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
OutputBaseFilename=Sharpsight-{#AppVersion}-setup
SetupIconFile=..\sharpsight\assets\icon.ico
UninstallDisplayIcon={app}\sharpsight.exe
UninstallDisplayName=Sharpsight
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
; Asks to close a running Sharpsight before replacing it.
CloseApplications=yes
RestartApplications=no
LicenseFile=..\LICENSE-MIT

[Tasks]
Name: "associate"; Description: "Offer Sharpsight under ""Open with"" for video files"
Name: "desktopicon"; Description: "A desktop shortcut"; Flags: unchecked

[InstallDelete]
; What an older version shipped that this one doesn't.
Type: filesandordirs; Name: "{app}\licenses"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{userprograms}\Sharpsight"; Filename: "{app}\sharpsight.exe"; Comment: "Sharpsight video player"
Name: "{userdesktop}\Sharpsight"; Filename: "{app}\sharpsight.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\sharpsight.exe"; Parameters: "register"; Flags: runhidden; Tasks: associate; StatusMsg: "Offering Sharpsight for video files..."
Filename: "{app}\sharpsight.exe"; Description: "Start Sharpsight"; Flags: nowait postinstall skipifsilent

[UninstallRun]
Filename: "{app}\sharpsight.exe"; Parameters: "unregister"; Flags: runhidden; RunOnceId: "unregister"
