@echo off
REM Borrowed Voices - one-click demo server (Windows)
REM Double-click this file. First run installs everything (a few minutes).
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo [1/3] First run - creating Python environment...
  python -m venv .venv
  if errorlevel 1 (
    echo Python was not found. Install Python 3.10-3.12 from python.org and tick "Add to PATH".
    pause
    exit /b 1
  )
  echo [2/3] Installing packages - this takes a few minutes the first time...
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 (
    echo Package install failed - see the error above.
    pause
    exit /b 1
  )
)

if not exist "models\rave.ts" (
  echo.
  echo No model found. Copy your exported RAVE model into:
  echo    %~dp0models\
  echo and rename it to rave.ts, then double-click this file again.
  echo.
  pause
  exit /b 1
)

echo [3/3] Starting the RAVE server - keep this window open during the demo.
echo The demo opens at http://localhost:7860 in a few seconds.
start "" cmd /c "timeout /t 8 >nul & start http://localhost:7860"
".venv\Scripts\python.exe" -m uvicorn app:app --host 127.0.0.1 --port 7860
pause
