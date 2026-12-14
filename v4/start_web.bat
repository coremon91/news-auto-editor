@echo off
rem AUTO_CUT web page (other PCs open http://<this PC IP>:8800 in a browser). Double-click this file.
chcp 65001 >nul
cd /d "%~dp0"
set "PY=%~dp0.venv-test\Scripts\python.exe"
if exist "%PY%" goto run
set "PY=%~dp0.venv\Scripts\python.exe"
if exist "%PY%" goto run
echo [FAILED] .venv-test was not found in %~dp0
echo          Double-click install.bat first, then web_setup.bat.
pause
exit /b 1
:run
title AUTO_CUT web
:loop
"%PY%" "%~dp0web\server.py" %*
if errorlevel 2 (
  echo.
  echo [STOPPED] Setup problem. Read the message above. Run web_setup.bat if no password is set.
  pause
  exit /b 1
)
echo.
echo [INFO] The web server stopped. Restarting in 10 seconds... Close this window to stop it for good.
timeout /t 10 /nobreak >nul
goto loop
