@echo off
chcp 65001 >nul
cd /d "%~dp0"
rem Installs the Python packages AUTO_CUT needs (including faster-whisper). Double-click to run.
set "PY=%~dp0.venv-test\Scripts\python.exe"
if exist "%PY%" goto install
set "PY=%~dp0.venv\Scripts\python.exe"
if exist "%PY%" goto install
echo [INFO] .venv-test was not found. Creating it now (needs Python 3.10 or newer).
py -3 -m venv "%~dp0.venv-test" || python -m venv "%~dp0.venv-test"
set "PY=%~dp0.venv-test\Scripts\python.exe"
if not exist "%PY%" (
  echo [FAILED] Could not create the virtual environment. Install Python from python.org and try again.
  pause
  exit /b 1
)
:install
echo Using python: "%PY%"
"%PY%" -m pip install -U pip
"%PY%" -m pip install -U -r "%~dp0requirements.txt"
if errorlevel 1 (
  echo.
  echo [FAILED] Something went wrong. Take a photo of this window and send it.
  pause
  exit /b 1
)
"%PY%" -c "import faster_whisper, ctranslate2, cv2, yt_dlp; print(); print(\"[OK] All installed. faster-whisper\", faster_whisper.__version__)"
if errorlevel 1 (
  echo [FAILED] Installed, but a package does not load. Take a photo of this window and send it.
  pause
  exit /b 1
)
echo.
echo The first speech-to-text run downloads the whisper model once (small = about 0.5 GB).
pause
