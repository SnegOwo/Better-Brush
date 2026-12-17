; Better Brush Windows setup (Inno Setup).
; Compiles the assembled distribution folder (portable app + bundled
; checkpoints + panels + engine source) into a single setup .exe.
;   - Installs per-user (no administrator rights), default location
;     %LOCALAPPDATA%\Programs\Better Brush
;   - Offers desktop / start-menu shortcuts
;   - Registers After Effects, Premiere Pro and EffectCraft panels
; Build:  ISCC.exe /DBBVersion=1.1.0 /DBBRoot=<dist> /DBBOutDir=<out> betterbrush-setup.iss

#ifndef BBVersion
  #define BBVersion "1.1.0"
#endif
#ifndef BBRoot
  #define BBRoot "..\..\dist-final\BetterBrush-1.1.0-Windows"
#endif
#ifndef BBOutDir
  #define BBOutDir "..\..\dist-final"
#endif

[Setup]
AppId={{4C97BB14-7E3A-4A6E-9B57-5C1A9E8FD3AA}
AppName=Better Brush
AppVersion={#BBVersion}
AppVerName=Better Brush {#BBVersion}
AppPublisher=Sneg - Sneg HQ, a company of Lugunica
AppPublisherURL=https://sneg.dev
AppSupportURL=https://github.com/SnegOwo/Better-Brush/issues
DefaultDirName={autopf}\Better Brush
DisableProgramGroupPage=yes
OutputDir={#BBOutDir}
OutputBaseFilename=BetterBrush-{#BBVersion}-Windows-Setup
SetupIconFile={#BBRoot}\_internal\assets\icons\BetterBrush.ico
Compression=lzma2
SolidCompression=no
LZMADictionarySize=65536
DiskSpanning=yes
DiskSliceSize=2000000000
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
WizardStyle=modern
LicenseFile={#BBRoot}\LICENSE
InfoBeforeFile={#BBRoot}\README FIRST.txt
UninstallDisplayName=Better Brush
UninstallDisplayIcon={app}\BetterBrush.exe
CloseApplications=no

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; \
  GroupDescription: "Shortcuts:"; Flags: unchecked

[Files]
Source: "{#BBRoot}\*"; DestDir: "{app}"; \
  Flags: recursesubdirs createallsubdirs ignoreversion

[Icons]
Name: "{autoprograms}\Better Brush\Better Brush"; Filename: "{app}\BetterBrush.exe"
Name: "{autodesktop}\Better Brush"; Filename: "{app}\BetterBrush.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\BetterBrush.exe"; Description: "{cm:LaunchProgram,Better Brush}"; \
  Flags: nowait postinstall skipifsilent
Filename: "powershell.exe"; \
  Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\after-effects\install.ps1"""; \
  Flags: runasoriginaluser skipifsilent; \
  StatusMsg: "Registering the After Effects panel..."
Filename: "powershell.exe"; \
  Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\premiere-pro\install.ps1"" -Scope User"; \
  Flags: runasoriginaluser skipifsilent; \
  StatusMsg: "Registering the Premiere Pro panel..."
Filename: "powershell.exe"; \
  Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\effectcraft\install.ps1"""; \
  Flags: runasoriginaluser skipifsilent; \
  StatusMsg: "Registering the EffectCraft panel..."

[UninstallDelete]
; nothing: keep exports/checkpoints the user created in the folder
