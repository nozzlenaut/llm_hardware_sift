@echo off
setlocal
cd /d "%~dp0"
title LLM Hardware Sift setup

set "SIFT_PYTHON="
py -3.12 -c "import sys" >nul 2>&1 && set "SIFT_PYTHON=py -3.12"
if not defined SIFT_PYTHON py -3.11 -c "import sys" >nul 2>&1 && set "SIFT_PYTHON=py -3.11"
if not defined SIFT_PYTHON py -3.10 -c "import sys" >nul 2>&1 && set "SIFT_PYTHON=py -3.10"
if not defined SIFT_PYTHON py -3 -c "import sys" >nul 2>&1 && set "SIFT_PYTHON=py -3"
if not defined SIFT_PYTHON python -c "import sys" >nul 2>&1 && set "SIFT_PYTHON=python"

if not defined SIFT_PYTHON (
  echo.
  echo Python 3.10 or newer was not found.
  echo Install Python from https://www.python.org/downloads/windows/
  echo Keep "Add python.exe to PATH" checked, then run this file again.
  echo.
  pause
  exit /b 1
)

%SIFT_PYTHON% -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
if errorlevel 1 (
  echo.
  echo The detected Python is older than 3.10.
  echo Install a current Python from https://www.python.org/downloads/windows/
  echo.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo Creating the private LLM Hardware Sift environment...
  %SIFT_PYTHON% -m venv .venv
  if errorlevel 1 goto :failed
)

".venv\Scripts\python.exe" -c "import app.gui, pydantic, requests, psutil" >nul 2>&1
if errorlevel 1 (
  echo Installing the required Python packages...
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
  if errorlevel 1 goto :failed
  ".venv\Scripts\python.exe" -m pip install -e .
  if errorlevel 1 goto :failed
)

start "" ".venv\Scripts\pythonw.exe" -m app.gui
exit /b 0

:failed
echo.
echo Setup did not finish. The error above is also useful for a bug report.
echo Nothing was benchmarked or uploaded.
echo.
pause
exit /b 1
