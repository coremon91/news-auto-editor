@echo off
rem One-time setup for the AUTO_CUT web page. Double-click this file and answer the questions.
chcp 65001 >nul
net session >nul 2>&1
if errorlevel 1 (
  echo Asking Windows for administrator permission (needed to open port 8800 in the firewall^)...
  powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
  exit /b 0
)
cd /d "%~dp0"
set "PY=%~dp0.venv-test\Scripts\python.exe"
if exist "%PY%" goto have_py
set "PY=%~dp0.venv\Scripts\python.exe"
if exist "%PY%" goto have_py
echo [STEP 0] Python packages are not installed yet. Running install.bat first...
call "%~dp0install.bat"
set "PY=%~dp0.venv-test\Scripts\python.exe"
if not exist "%PY%" (
  echo [FAILED] install.bat did not finish. Take a photo of this window and send it.
  pause
  exit /b 1
)
:have_py
if not exist "%~dp0playlist_gold\config.json" (
  copy "%~dp0playlist_gold\config.example.json" "%~dp0playlist_gold\config.json" >nul
  echo [INFO] Made playlist_gold\config.json. Check data_root in it ^(where results are saved^).
)

echo.
echo [STEP 1] Password for the web page ^(people type it to get in^)
"%PY%" "%~dp0web\server.py" --has-password
if errorlevel 1 goto set_pw
choice /c YN /m "A password is already set. Change it"
if errorlevel 2 goto firewall
:set_pw
"%PY%" "%~dp0web\server.py" --set-password
"%PY%" "%~dp0web\server.py" --whisper-model large-v3-turbo

:firewall
echo.
echo [STEP 2] Let other PCs on the same network reach port 8800
netsh advfirewall firewall delete rule name="AUTO_CUT web 8800" >nul 2>&1
netsh advfirewall firewall add rule name="AUTO_CUT web 8800" dir=in action=allow protocol=TCP localport=8800 remoteip=localsubnet profile=any
if errorlevel 1 (
  echo [WARNING] Could not add the firewall rule. Other PCs may not connect.
) else (
  echo [OK] Firewall opened for port 8800 ^(same network only^).
)

echo.
echo [STEP 3] Start the web page automatically when Windows starts?
set "STARTUP=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\AUTO_CUT_web.bat"
choice /c YN /m "Auto-start"
if errorlevel 2 (
  if exist "%STARTUP%" del "%STARTUP%"
  echo [OK] Auto-start is OFF.
  goto start_now
)
> "%STARTUP%" echo @echo off
>> "%STARTUP%" echo start "AUTO_CUT web" /min "%~dp0start_web.bat"
echo [OK] Auto-start is ON. ^(file: %STARTUP%^)

:start_now
echo.
choice /c YN /m "Start the web page now"
if errorlevel 2 goto done
start "AUTO_CUT web" "%~dp0start_web.bat"
:done
echo.
echo Setup finished. You can close this window.
pause
