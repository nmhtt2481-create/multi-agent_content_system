@echo off
setlocal
cd /d "%~dp0"
title Content Pipeline
chcp 65001 >nul
set "PYTHONUTF8=1"
if not exist ".tmp" mkdir ".tmp"
set "TMP=%CD%\.tmp"
set "TEMP=%CD%\.tmp"

set "PYTHON_CMD="
py -3 --version >nul 2>&1
if not errorlevel 1 (
    py -3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>&1
    if not errorlevel 1 set "PYTHON_CMD=py -3"
)
if not defined PYTHON_CMD (
    python --version >nul 2>&1
    if not errorlevel 1 (
        python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>&1
        if not errorlevel 1 set "PYTHON_CMD=python"
    )
)
if not defined PYTHON_CMD (
    echo Python 3.11 or newer was not found.
    echo Install Python from https://www.python.org/downloads/ and run start.bat again.
    pause
    exit /b 1
)

set "VENV_PY=.venv\Scripts\python.exe"
if exist "%VENV_PY%" goto :check_venv

echo Preparing the local environment for the first run...
%PYTHON_CMD% -m venv .venv >nul 2>".tmp\venv-error.log"
if not exist "%VENV_PY%" (
    echo Could not create the virtual environment.
    goto :fallback
)

:check_venv
"%VENV_PY%" -c "import yaml, jsonschema" >nul 2>&1
if not errorlevel 1 goto :run_venv

"%VENV_PY%" -m pip --version >nul 2>&1
if errorlevel 1 "%VENV_PY%" -m ensurepip --upgrade --default-pip >nul 2>>".tmp\venv-error.log"
"%VENV_PY%" -m pip --version >nul 2>&1
if errorlevel 1 (
    echo The local virtual environment could not be prepared.
    goto :fallback
)
echo Installing dependencies...
"%VENV_PY%" -m pip install --disable-pip-version-check -r requirements.txt
"%VENV_PY%" -c "import yaml, jsonschema" >nul 2>&1
if errorlevel 1 (
    echo The local virtual environment could not be prepared.
    goto :fallback
)

:run_venv
if exist ".tmp\web-url.txt" del /q ".tmp\web-url.txt" >nul 2>&1
start "" /b "%~dp0open-browser.bat"
"%VENV_PY%" -B scripts\web_app.py --no-browser %*
if errorlevel 1 goto :run_error
endlocal
exit /b 0

:fallback
echo Trying system Python. Dependencies must already be installed.
%PYTHON_CMD% -c "import yaml, jsonschema" >nul 2>&1
if errorlevel 1 (
    echo Dependencies are not available. Install them manually:
    echo     %PYTHON_CMD% -m pip install -r requirements.txt
    echo Details about the virtual environment error: .tmp\venv-error.log
    pause
    exit /b 1
)
if exist ".tmp\web-url.txt" del /q ".tmp\web-url.txt" >nul 2>&1
start "" /b "%~dp0open-browser.bat"
%PYTHON_CMD% -B scripts\web_app.py --no-browser %*
if errorlevel 1 goto :run_error
endlocal
exit /b 0

:run_error
echo.
echo The service stopped with an error. Read the messages above.
pause
exit /b 1
