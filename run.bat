@echo off
setlocal EnableExtensions
cd /d "%~dp0"

where python >nul 2>&1
if errorlevel 1 (
  echo Python was not found on PATH.
  echo Install Python 3.10+ from https://www.python.org/downloads/
  echo Enable "Add python.exe to PATH", then run this launcher again.
  pause
  exit /b 1
)

set "VENV_PY=%CD%\.venv\Scripts\python.exe"
set "STAMP=%CD%\.venv\.deps_ok"

if not exist "%VENV_PY%" (
  echo Creating virtual environment for this project folder...
  python -m venv .venv
  if errorlevel 1 (
    echo Failed to create .venv in %CD%
    pause
    exit /b 1
  )
  del "%STAMP%" 2>nul
)

call .venv\Scripts\activate.bat
set PYTHONPATH=%CD%

if not exist "%STAMP%" (
  echo Installing dependencies ^(first setup or after requirements change^)...
  python -m pip install --upgrade pip
  pip install -r requirements.txt
  if errorlevel 1 (
    echo Dependency install failed.
    pause
    exit /b 1
  )
  echo deps > "%STAMP%"
) else if "%STAMP%" lss "requirements.txt" (
  echo requirements.txt changed — reinstalling dependencies...
  pip install -r requirements.txt
  if errorlevel 1 (
    echo Dependency install failed.
    pause
    exit /b 1
  )
  echo deps > "%STAMP%"
)

python -m landmark_privacy.app
set APP_EXIT=%ERRORLEVEL%
if not "%APP_EXIT%"=="0" pause
exit /b %APP_EXIT%