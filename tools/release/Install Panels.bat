@echo off
rem ──────────────────────────────────────────────────────────────────────
rem  One-click user-scope install of both Better Brush panels.
rem  No administrator rights needed; installs for the current user only.
rem  To install for every user instead, run install.ps1 with -Scope System
rem  from an elevated PowerShell (see "README FIRST.txt").
rem
rem  Requires: Python on PATH with Better Brush's dependencies installed
rem  (see README FIRST.txt). Pass an interpreter with -Python otherwise:
rem
rem    powershell -ExecutionPolicy Bypass -File "%~dp0after-effects\install.ps1" -Python "C:\path\to\python.exe"
rem ──────────────────────────────────────────────────────────────────────
title Better Brush - panel installer
echo(
echo  This installs the Better Brush panels for After Effects and Premiere
echo  Pro for the current user. No admin rights needed.
echo(
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0after-effects\install.ps1"
echo(
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0premiere-pro\install.ps1" -Scope User
echo(
echo  Done. Restart After Effects / Premiere Pro, then open
echo  Window ^> Extensions ^> Better Brush.
pause
