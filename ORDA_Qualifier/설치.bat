@echo off
chcp 65001 >nul
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\windows-native.ps1" -Mode Install
if errorlevel 1 echo Installation incomplete. Read the message above and retry.
pause
