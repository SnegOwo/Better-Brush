<#
.SYNOPSIS
  Build Better Brush's Windows portable zip and Inno Setup installer.

.DESCRIPTION
  Runs PyInstaller (better_brush.spec), assembles the release folder under
  dist-final\BetterBrush-<version>-Windows, zips it with 7-Zip and compiles
  the Inno Setup script in tools\release. Artifacts land in dist-final\:

    BetterBrush-<version>-Windows\            portable folder
    BetterBrush-<version>-Windows.zip         portable zip
    BetterBrush-<version>-Windows-Setup*.exe  installer (+ .bin slices if >2 GB)

.PARAMETER SkipBuild
  Reuse the existing dist\BetterBrush output instead of running PyInstaller.

.PARAMETER SkipZip
  Do not create the portable zip.

.PARAMETER SkipInstaller
  Do not compile the Inno Setup installer.

.PARAMETER ISCC
  Path to ISCC.exe (Inno Setup compiler). Falls back to the copy in
  %TEMP%\opencode\innosetup or ISCC on PATH.
#>
param(
    [switch]$SkipBuild,
    [switch]$SkipZip,
    [switch]$SkipInstaller,
    [string]$ISCC = ""
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

function Step($m) { Write-Host "== $m" -ForegroundColor Cyan }

$ver = (Select-String -Path "$root\src\core\constants.py" -Pattern 'APP_VERSION\s*=\s*"([^"]+)"').Matches[0].Groups[1].Value
$name = "BetterBrush-$ver-Windows"
$out = Join-Path $root "dist-final"
$stage = Join-Path $out $name
Write-Host "Better Brush $ver -> $stage"

# ------------------------------------------------------------------ #
# 1. PyInstaller bundle
# ------------------------------------------------------------------ #
if (-not $SkipBuild) {
    Step "PyInstaller"
    & python -m PyInstaller --clean --noconfirm better_brush.spec
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed (exit $LASTEXITCODE)." }
}
if (-not (Test-Path "$root\dist\BetterBrush\BetterBrush.exe")) {
    throw "dist\BetterBrush\BetterBrush.exe not found. Run without -SkipBuild."
}

# ------------------------------------------------------------------ #
# 2. Assemble the release folder
# ------------------------------------------------------------------ #
Step "Assemble $name"
if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
New-Item -ItemType Directory -Force $stage | Out-Null

Move-Item "$root\dist\BetterBrush\BetterBrush.exe" "$stage\BetterBrush.exe"
Move-Item "$root\dist\BetterBrush\_internal" "$stage\_internal"

# The spec seeds _internal\checkpoints with the face-landmarker and LaMa
# models. constants.py prefers _MEIPASS\checkpoints when it exists, so move
# the bundled weights next to the exe where the README says they live and
# where CHECKPOINTS_DIR then resolves to the user-writable folder.
New-Item -ItemType Directory -Force "$stage\checkpoints" | Out-Null
if (Test-Path "$stage\_internal\checkpoints") {
    Get-ChildItem "$stage\_internal\checkpoints" | ForEach-Object {
        Copy-Item -Recurse -Force $_.FullName "$stage\checkpoints"
    }
    Remove-Item -Recurse -Force "$stage\_internal\checkpoints"
}
$bundled = @(
    "sam2.1_hiera_tiny.pt", "sam2.1_hiera_small.pt", "sam2.1_hiera_base_plus.pt",
    "efficienttam_s_512x512.pt", "big-lama.pt", "lama_fp32.onnx",
    "face_landmarker.task", "custom", "matanyone2"
)
foreach ($item in $bundled) {
    $src = Join-Path "$root\checkpoints" $item
    if (-not (Test-Path $src)) { Write-Warning "Bundled checkpoint missing: checkpoints\$item"; continue }
    if (Test-Path (Join-Path "$stage\checkpoints" $item)) { Remove-Item -Recurse -Force (Join-Path "$stage\checkpoints" $item) }
    Copy-Item -Recurse -Force $src "$stage\checkpoints"
}

foreach ($doc in "README.md", "CHANGELOG.md", "LICENSE", "THIRD-PARTY-NOTICES.md",
                 "README FIRST.txt", "pyproject.toml", "requirements.txt") {
    Copy-Item -Force (Join-Path $root $doc) $stage
}
foreach ($dir in "src", "after-effects", "premiere-pro") {
    # Skip local runtime output (src/exports holds real exported media and is
    # git-ignored) so it never leaks into the release or bloats the archive.
    & robocopy (Join-Path $root $dir) (Join-Path $stage $dir) /E /XD __pycache__ exports /NFL /NDL /NJH /NJS /NP | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "robocopy $dir failed (exit $LASTEXITCODE)." }
}
foreach ($junk in "logs", "exports", "better-brush.log") {
    $j = Join-Path $stage $junk
    if (Test-Path $j) { Remove-Item -Recurse -Force $j }
}
New-Item -ItemType Directory -Force "$stage\setup" | Out-Null
foreach ($f in "Install Everything.bat", "Install Panels.bat", "Uninstall Panels.bat") {
    Copy-Item -Force (Join-Path "$root\tools\release" $f) $stage
}
Copy-Item -Force "$root\tools\release\install-everything.ps1" "$stage\setup\install-everything.ps1"

# EffectCraft panel payload (same layout as extensions\effectcraft\scripts\make_dist.ps1)
$ec = "$stage\effectcraft"
New-Item -ItemType Directory -Force "$ec\panel", "$ec\adapter\effectcraft_bridge" | Out-Null
$ecSrc = "$root\extensions\effectcraft"
Copy-Item -Force "$ecSrc\panel\BetterBrush.jsx" "$ec\panel\BetterBrush.jsx"
Copy-Item -Force "$ecSrc\run_adapter.py" "$ec\adapter\run_adapter.py"
Get-ChildItem "$ecSrc\effectcraft_bridge" -Filter "*.py" | ForEach-Object {
    Copy-Item -Force $_.FullName "$ec\adapter\effectcraft_bridge\$($_.Name)"
}
$adapterExe = "$ecSrc\dist\betterbrush-adapter.exe"
if (Test-Path $adapterExe) { Copy-Item -Force $adapterExe "$ec\adapter\betterbrush-adapter.exe" }
Copy-Item -Force "$ecSrc\scripts\dist-install.ps1" "$ec\install.ps1"
@'
@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1"
'@ | Set-Content "$ec\install.cmd" -Encoding Ascii
@'
@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" -Uninstall
'@ | Set-Content "$ec\uninstall.cmd" -Encoding Ascii
@'
Better Brush for EffectCraft
============================

  install.cmd       install the panel and the background adapter
  uninstall.cmd     remove them again

The adapter runs from %LOCALAPPDATA%\BetterBrush\effectcraft-adapter and
logs to <EffectCraft settings>\betterbrush-bridge\adapter.log.
'@ | Set-Content "$ec\README.txt" -Encoding Ascii
@'
@echo off
title Better Brush - EffectCraft panel
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0effectcraft\install.ps1"
pause
'@ | Set-Content "$stage\Install EffectCraft Panel.bat" -Encoding Ascii

# Prune payloads that are never loaded at runtime: torch import libraries
# and type stubs (~50 MB), plus the unreferenced intro movie in assets.
Step "Prune runtime-dead payloads"
$pruned = 0
foreach ($pat in "*.lib", "*.pyi") {
    Get-ChildItem "$stage\_internal\torch" -Recurse -File -Filter $pat -ErrorAction SilentlyContinue | ForEach-Object {
        $pruned += $_.Length
        Remove-Item -Force $_.FullName
    }
}
$mov = "$stage\_internal\assets\icons\DEVSCOMPANYSnegDev_animation_intro_out_in.mov"
if (Test-Path $mov) {
    $pruned += (Get-Item $mov).Length
    Remove-Item -Force $mov
}
$torch_tests = "$stage\_internal\torch\testing"
if (Test-Path $torch_tests) {
    $pruned += (Get-ChildItem $torch_tests -Recurse -File | Measure-Object Length -Sum).Sum
    Remove-Item -Recurse -Force $torch_tests
}
Write-Host ("Pruned: {0:N0} MB" -f ($pruned / 1MB))

$size = (Get-ChildItem $stage -Recurse -File | Measure-Object Length -Sum).Sum
Write-Host ("Portable folder: {0:N2} GB" -f ($size / 1GB))

# ------------------------------------------------------------------ #
# 3. Portable zip (7-Zip if available - far faster than Compress-Archive)
# ------------------------------------------------------------------ #
if (-not $SkipZip) {
    Step "Portable zip"
    $zip = Join-Path $out "$name.zip"
    Remove-Item -Force $zip -ErrorAction SilentlyContinue
    $7z = "C:\Program Files\7-Zip\7z.exe"
    if (Test-Path $7z) {
        Push-Location $out
        try {
            & $7z a -tzip -mx=5 -mm=Deflate -mmt=on "$zip" $name | Out-Null
            if ($LASTEXITCODE -ne 0) { throw "7-Zip failed (exit $LASTEXITCODE)." }
        } finally { Pop-Location }
    } else {
        Compress-Archive -Path "$stage\*" -DestinationPath $zip -CompressionLevel Optimal
    }
    Write-Host ("Portable zip: {0} ({1:N2} GB)" -f $zip, ((Get-Item $zip).Length / 1GB))
}

# ------------------------------------------------------------------ #
# 4. Inno Setup installer
# ------------------------------------------------------------------ #
if (-not $SkipInstaller) {
    Step "Inno Setup installer"
    if (-not $ISCC) {
        foreach ($cand in @(
            "$env:TEMP\opencode\innosetup\dist-final\setup-build\InnoSetup\ISCC.exe",
            (Get-Command ISCC.exe -ErrorAction SilentlyContinue).Source
        )) {
            if ($cand -and (Test-Path $cand)) { $ISCC = $cand; break }
        }
    }
    if (-not $ISCC -or -not (Test-Path $ISCC)) {
        throw "ISCC.exe not found. Pass -ISCC <path to Inno Setup ISCC.exe>."
    }
    & $ISCC "/DBBVersion=$ver" "/DBBRoot=$stage" "/DBBOutDir=$out" "$root\tools\release\betterbrush-setup.iss"
    if ($LASTEXITCODE -ne 0) { throw "ISCC failed (exit $LASTEXITCODE)." }
    Get-ChildItem $out -Filter "BetterBrush-$ver-Windows-Setup*" | ForEach-Object {
        Write-Host ("Installer: {0} ({1:N2} GB)" -f $_.Name, ($_.Length / 1GB))
    }
}

Write-Host ""
Write-Host "Done. Artifacts in $out" -ForegroundColor Green
