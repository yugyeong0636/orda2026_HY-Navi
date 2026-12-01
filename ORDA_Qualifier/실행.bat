@echo off
chcp 65001 >nul
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\windows-native.ps1" -Mode Run
if errorlevel 1 echo Could not start. Check logs\native-ros.log and the message above.
pause
