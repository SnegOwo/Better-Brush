@echo off
rem Removes both Better Brush panels from every CEP scope (user + system).
title Better Brush - panel uninstaller
echo(
echo  Removing the Better Brush panels from every CEP extensions folder...
echo(
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0after-effects\install.ps1" -Uninstall
echo(
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0premiere-pro\install.ps1" -Uninstall
echo(
echo  Done. Restart After Effects / Premiere Pro.
pause
