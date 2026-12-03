; Inno Setup 6 script: a per-user install of Sharpsight (no admin), with a Start menu
; shortcut, Sharpsight offered for video files, and an uninstaller in Settings' apps list.
; scripts\package.ps1 -Installer runs it, defining AppVersion, FileVersion (AppVersion's
; numbers), SourceDir (the laid-out Sharpsight folder), and VsrUrl and VsrSha256 (NVIDIA's
; package, from `sharpsight setup --wheel`).
;
; Installs unattended (winget's /VERYSILENT) are kept small: they never download NVIDIA's
; package, and the uninstaller keeps it unless asked.

#ifndef AppVersion
  #error Define AppVersion (ISCC /DAppVersion=x.y.z)
#endif
#ifndef SourceDir
  #error Define SourceDir (ISCC /DSourceDir=path\to\Sharpsight)
#endif
#ifndef FileVersion
  #error Define FileVersion (ISCC /DFileVersion=x.y.z)
#endif
#ifndef VsrUrl
  #error Define VsrUrl and VsrSha256 (from sharpsight setup --wheel)
#endif

[Setup]
; Never change: it's how Windows knows later versions are the same program.
AppId={{177FD7A4-7BC6-4FE3-82D2-716F8434CE72}
AppName=Sharpsight
AppVersion={#AppVersion}
AppVerName=Sharpsight {#AppVersion}
VersionInfoVersion={#FileVersion}
VersionInfoProductTextVersion={#AppVersion}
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
Name: "vsr"; Description: "Download NVIDIA's Video Super Resolution now (about 440 MB; otherwise Sharpsight offers it later)"; Check: OfferVsr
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

[Code]
var
  Downloads: TDownloadWizardPage;
  Downloaded: Boolean;

function VsrDir: String;
begin
  Result := ExpandConstant('{localappdata}\Sharpsight');
end;

function VsrInstalled: Boolean;
var
  F: TFindRec;
begin
  Result := False;
  if FindFirst(VsrDir + '\nvidia-vfx-*', F) then
  try
    repeat
      if FileExists(VsrDir + '\' + F.Name + '\installed') then
        Result := True;
    until Result or not FindNext(F);
  finally
    FindClose(F);
  end;
end;

{ Only asked in the wizard, and only if it isn't there already. }
function OfferVsr: Boolean;
begin
  Result := (not WizardSilent) and (not VsrInstalled);
end;

procedure InitializeWizard;
begin
  Downloads := CreateDownloadPage('Downloading', 'NVIDIA''s Video Super Resolution, from NVIDIA (about 440 MB).', nil);
end;

function NextButtonClick(CurPageID: Integer): Boolean;
begin
  Result := True;
  if (CurPageID = wpSelectTasks) and WizardIsTaskSelected('vsr') and not Downloaded then
  begin
    Downloads.Clear;
    Downloads.Add('{#VsrUrl}', 'nvidia-vfx.whl', '{#VsrSha256}');
    Downloads.Show;
    try
      try
        Downloads.Download;
        Downloaded := True;
      except
        if Downloads.AbortedByUser then
          Log('NVIDIA''s package: download cancelled')
        else
          SuppressibleMsgBox('NVIDIA''s Video Super Resolution didn''t download (' + GetExceptionMessage + '). Sharpsight will offer it again when it starts.', mbInformation, MB_OK, IDOK);
      end;
    finally
      Downloads.Hide;
    end;
  end;
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  Code: Integer;
begin
  if (CurStep = ssPostInstall) and Downloaded then
  begin
    WizardForm.StatusLabel.Caption := 'Setting up NVIDIA''s Video Super Resolution...';
    if not Exec(ExpandConstant('{app}\sharpsight.exe'), ExpandConstant('setup --from "{tmp}\nvidia-vfx.whl"'), '', SW_HIDE, ewWaitUntilTerminated, Code) or (Code <> 0) then
      SuppressibleMsgBox('NVIDIA''s Video Super Resolution couldn''t be set up. Sharpsight will offer it again when it starts.', mbInformation, MB_OK, IDOK);
  end;
end;

{ NVIDIA's package isn't removed silently (winget uninstalls keep it); asked otherwise. }
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  F: TFindRec;
begin
  if (CurUninstallStep = usPostUninstall) and VsrInstalled and
     (SuppressibleMsgBox('Also remove NVIDIA''s Video Super Resolution (about 540 MB), which Sharpsight downloaded? Your settings are kept.', mbConfirmation, MB_YESNO, IDNO) = IDYES) then
  begin
    if FindFirst(VsrDir + '\nvidia-vfx-*', F) then
    try
      repeat
        if (F.Attributes and FILE_ATTRIBUTE_DIRECTORY) <> 0 then
          DelTree(VsrDir + '\' + F.Name, True, True, True);
      until not FindNext(F);
    finally
      FindClose(F);
    end;
    RemoveDir(VsrDir);
  end;
end;
