@echo off
rem Runs the PowerShell installer from a double-click or a Command Prompt.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
set "code=%errorlevel%"
echo.
pause
exit /b %code%
