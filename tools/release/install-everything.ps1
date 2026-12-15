# Install Everything — Better Brush engine + After Effects / Premiere Pro panels.
#
# Run from "Install Everything.bat". On a fresh Windows machine it:
#   1. finds (or silently installs) a supported Python (3.11 / 3.12 / 3.13),
#   2. creates an isolated virtual environment (.bb-env) inside this package,
#   3. installs the CUDA build of PyTorch plus all Better Brush requirements,
#   4. runs both panel installers pointing at that environment (user scope,
#      no administrator rights needed).
# Internet is required the first time; afterwards nothing downloads except
# model weights on first use of each feature (see README FIRST.txt).
#
# Optional switches:
#   -SkipDeps            only (re)install the panels, skip Python/pip steps
#   -UninstallPanels     remove both panels from every CEP scope instead
#   -Python <path>       use this interpreter instead of picking one

param(
  [switch]$SkipDeps,
  [switch]$UninstallPanels,
  [string]$Python = ""
)

$ErrorActionPreference = "Stop"

function Info($m) { Write-Host "  $m" -ForegroundColor Gray }
function Good($m) { Write-Host "  $m" -ForegroundColor Green }
function Warn($m) { Write-Host "  $m" -ForegroundColor Yellow }
function Die($m)  { Write-Host "ERROR: $m" -ForegroundColor Red; exit 1 }

$ScriptDir = Split-Path -Parent $PSCommandPath
$Root = Split-Path -Parent $ScriptDir          # the package folder
$Venv = Join-Path $Root ".bb-env"

Write-Host ""
Write-Host "Better Brush - everything installer" -ForegroundColor Cyan
Info "Package: $Root"
Write-Host ""

# ------------------------------------------------------------------ #
if ($UninstallPanels) {
  Info "Removing both panels..."
  & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root "after-effects\install.ps1") -Uninstall
  & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root "premiere-pro\install.ps1") -Uninstall
  Good "Done. Restart After Effects / Premiere Pro."
  exit 0
}

# ------------------------------------------------------------------ #
# 1. Find or install Python
# ------------------------------------------------------------------ #
function Test-Python([string]$exe) {
  if (-not ($exe -and (Test-Path $exe))) { return $false }
  $v = & $exe -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null
  return ($LASTEXITCODE -eq 0 -and @("3.11", "3.12", "3.13") -contains $v)
}

function Find-Python {
  # venv / explicit / py launcher / PATH, in that order
  foreach ($cand in @(
      (Join-Path $Venv "Scripts\python.exe"),
      $Python,
      "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe",
      "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe",
      "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe"
    )) {
    if (Test-Python $cand) { return (Resolve-Path $cand).Path }
  }
  foreach ($v in "3.13", "3.12", "3.11") {
    $exe = & py "-$v" -c "import sys; print(sys.executable)" 2>$null
    if ($LASTEXITCODE -eq 0 -and $exe -and (Test-Python $exe)) { return $exe }
  }
  foreach ($cmd in @((Get-Command python -ErrorAction SilentlyContinue).Source,
                     (Get-Command python3 -ErrorAction SilentlyContinue).Source)) {
    if (Test-Python $cmd) { return $cmd }
  }
  return ""
}

if (-not $SkipDeps) {
  $pyExe = Find-Python

  if (-not $pyExe) {
    Warn "No supported Python found (3.11 / 3.12 / 3.13). Installing Python 3.13..."
    $installed = $false
    if (Get-Command winget -ErrorAction SilentlyContinue) {
      Info "Trying winget (Python.Python.3.13, per-user, silent)..."
      try {
        winget install --id Python.Python.3.13 -e -s winget --silent `
          --accept-package-agreements --accept-source-agreements --disable-interactivity | Out-Null
        $installed = $true
      } catch { Warn "winget failed: $($_.Exception.Message)" }
    } else {
      Info "winget not available."
    }
    if (-not $installed) {
      # Fallback: the official installer, silent, per-user.
      $py313Exe = Join-Path $env:TEMP "python-3.13.7-amd64.exe"
      Info "Downloading the official Python 3.13 installer..."
      Invoke-WebRequest "https://www.python.org/ftp/python/3.13.7/python-3.13.7-amd64.exe" `
        -OutFile $py313Exe -UseBasicParsing -TimeoutSec 600
      Info "Installing (per-user, no admin needed)..."
      $proc = Start-Process $py313Exe -ArgumentList `
        "/quiet", "InstallAllUsers=0", "PrependPath=1", "Include_test=0", "Include_launcher=1" `
        -Wait -PassThru
      Remove-Item $py313Exe -ErrorAction SilentlyContinue
      if ($proc.ExitCode -notin @(0, 3010)) {
        Die "Python installation failed (code $($proc.ExitCode)). Install Python 3.11-3.13 by hand from python.org, then run this script again."
      }
    }
    $pyExe = Find-Python
    if (-not $pyExe) {
      Die "Python was installed but not found yet. Restart this script (a new console picks up the PATH)."
    }
  }
  Good "Python: $pyExe"

  # -------------------------------------------------------------- #
  # 2. Virtual environment (.bb-env next to the app)
  # -------------------------------------------------------------- #
  if (Test-Python (Join-Path $Venv "Scripts\python.exe")) {
    Info "Reusing the existing .bb-env environment"
  } else {
    Info "Creating the virtual environment: $Venv"
    & $pyExe -m venv $Venv
    if ($LASTEXITCODE -ne 0) { Die "Could not create the virtual environment." }
  }
  $venvPy = Join-Path $Venv "Scripts\python.exe"
  if (-not (Test-Python $venvPy)) { Die "The environment at $Venv is not usable." }
  & $venvPy -m pip install --upgrade pip wheel | Out-Null

  # -------------------------------------------------------------- #
  # 3. Dependencies (CUDA torch FIRST, then the rest)
  # -------------------------------------------------------------- #
  Info "Installing PyTorch (CUDA 12.8 build, ~2.5 GB)..."
  & $venvPy -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
  if ($LASTEXITCODE -ne 0) {
    Die "PyTorch install failed. Manual fallback, in this folder:  python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128"
  }
  Info "Installing the Better Brush requirements..."
  Push-Location $Root
  try {
    & $venvPy -m pip install -r requirements.txt
  } finally { Pop-Location }
  if ($LASTEXITCODE -ne 0) {
    Die "requirements.txt install failed. Manual:  python -m pip install -r `"$Root\requirements.txt`""
  }
  $pyExe = $venvPy
} else {
  $pyExe = Find-Python
  if (-not $pyExe) {
    Die "No suitable Python found and -SkipDeps given. Run without -SkipDeps first."
  }
  $pyExe = (Resolve-Path $pyExe).Path
}

# ------------------------------------------------------------------ #
# 4. Sanity check: the engine actually imports
# ------------------------------------------------------------------ #
Push-Location $Root
try {
  & $pyExe -c "import src.engine, torch" 2>$null
  if ($LASTEXITCODE -ne 0) {
    Warn "Import check failed - the panels will install, but the engine may not start. Check the pip steps above."
  } else {
    Good "Engine runtime check passed."
  }
} finally { Pop-Location }

# ------------------------------------------------------------------ #
# 5. Panels (user scope, no administrator rights needed)
# ------------------------------------------------------------------ #
Info "Installing the After Effects panel..."
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root "after-effects\install.ps1") -Python $pyExe
if ($LASTEXITCODE -ne 0) { Warn "After Effects panel install reported a problem (see above)." }

Info "Installing the Premiere Pro panel..."
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Root "premiere-pro\install.ps1") -Python $pyExe -Scope User
if ($LASTEXITCODE -ne 0) { Warn "Premiere Pro panel install reported a problem (see above)." }

# ------------------------------------------------------------------ #
Write-Host ""
Write-Host "All done." -ForegroundColor Cyan
Info "Desktop app:  double-click BetterBrush.exe next to this script."
Info "Panels:       restart After Effects / Premiere Pro, then"
Info "              Window > Extensions > Better Brush."
Info "To undo:      powershell -ExecutionPolicy Bypass -File `"$PSCommandPath`" -UninstallPanels"
Write-Host ""
