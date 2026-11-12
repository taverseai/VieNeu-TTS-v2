@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_api_local.ps1" %*
if errorlevel 1 (
    pause
    exit /b 1
)
