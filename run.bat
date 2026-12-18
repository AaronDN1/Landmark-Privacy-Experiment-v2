@echo off
setlocal
cd /d "%~dp0"

where python >nul 2>&1
if errorlevel 1 (
  echo Python was not found on PATH.
  echo Install Python 3.10+ from https://www.python.org/downloads/
  echo During setup, enable "Add python.exe to PATH", then run this launcher again.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment...
  python -m venv .venv
  if errorlevel 1 (
    echo Failed to create venv.
    pause
    exit /b 1
  )
)

call .venv\Scripts\activate.bat
set PYTHONPATH=%CD%
python -m pip install --upgrade pip >nul
pip install -r requirements.txt
if errorlevel 1 (
  echo Dependency install failed.
  pause
  exit /b 1
)

python -m landmark_privacy.app
set APP_EXIT=%ERRORLEVEL%
if not "%APP_EXIT%"=="0" pause
exit /b %APP_EXIT%