@echo off
chcp 65001 >nul
cd /d "%~dp0"
rem Installs the Python packages AUTO_CUT needs. Double-click to run.
rem With an NVIDIA card (the LLM PC) it installs the CUDA versions (whisper/TransNet on the GPU).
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
where nvidia-smi >nul 2>nul
if errorlevel 1 goto cpu
echo [INFO] NVIDIA graphics card found: installing the CUDA (GPU) versions.
"%PY%" -m pip install -U torch torchvision --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 goto failed
"%PY%" -m pip install -U -r "%~dp0requirements-gpu.txt"
if errorlevel 1 goto failed
goto rest
:cpu
echo [INFO] No NVIDIA graphics card: installing the CPU versions (fine for testing).
"%PY%" -m pip install torch torchvision
if errorlevel 1 goto failed
:rest
"%PY%" -m pip install -U -r "%~dp0requirements.txt"
if errorlevel 1 goto failed
"%PY%" -m pip install -r "%~dp0requirements-ocr.txt"
if errorlevel 1 echo [WARNING] The caption reader (easyocr) was not installed. Cutting still works without it.
echo.
echo [INFO] Checking that installed packages agree with each other (warnings here are OK if the next line says OK):
"%PY%" -m pip check
"%PY%" -c "import faster_whisper, cv2, yt_dlp, torch, silero_vad, transnetv2_pytorch; print(); print(\"[OK] All installed. GPU:\", torch.cuda.is_available())"
if errorlevel 1 goto failed
"%PY%" -c "import easyocr; print(\"[OK] Caption reader (easyocr) is ready.\")" || echo [WARNING] Caption reader (easyocr) is not ready. Cutting still works without it.
echo.
echo The first whisper run downloads its model once (large-v3-turbo = about 1.6 GB).
pause
exit /b 0
:failed
echo.
echo [FAILED] Something went wrong. Take a photo of this window and send it.
pause
exit /b 1
