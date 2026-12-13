@echo off
rem AUTO_CUT GUI launcher. Double-click this file.
chcp 65001 >nul
cd /d "%~dp0"
set "PY=%~dp0.venv-test\Scripts\python.exe"
if exist "%PY%" goto run
set "PY=%~dp0.venv\Scripts\python.exe"
if exist "%PY%" goto run
echo [WARNING] .venv-test was not found in %~dp0
echo           Using the system python instead. Some steps may fail.
set "PY=python"
:run
rem BROWSER may point to an editor (e.g. Cursor); the GUI opens Chrome/Edge itself.
set "BROWSER="
echo Starting AUTO_CUT GUI with "%PY%" ...
"%PY%" "%~dp0gui\app.py" %*
echo.
echo [INFO] The GUI server has stopped. Double-click start_gui.bat again to restart.
echo        Log files: %~dp0gui\logs
pause
