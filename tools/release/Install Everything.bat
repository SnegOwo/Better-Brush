@echo off
rem ──────────────────────────────────────────────────────────────────────
rem  Better Brush - one-click full setup.
rem
rem  Prepares everything for the app and both Adobe panels in one go:
rem    1. finds or silently installs a supported Python (3.11/3.12/3.13)
rem    2. creates an isolated environment (.bb-env) in this folder
rem    3. installs the CUDA build of PyTorch + all requirements
rem    4. installs the After Effects and Premiere Pro panels (user scope)
rem
rem  Internet needed the first time. No administrator rights required
rem  (everything installs per-user). Unzip this package before running.
rem ──────────────────────────────────────────────────────────────────────
title Better Brush - full setup
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup\install-everything.ps1" %*
pause
