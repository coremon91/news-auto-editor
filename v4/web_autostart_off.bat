@echo off
rem Turns OFF auto-start of the AUTO_CUT web page. Double-click this file.
set "STARTUP=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\AUTO_CUT_web.bat"
if exist "%STARTUP%" (
  del "%STARTUP%"
  echo [OK] Auto-start is OFF. The web page will not start with Windows anymore.
) else (
  echo [OK] Auto-start was already OFF.
)
pause
