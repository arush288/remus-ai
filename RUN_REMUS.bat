@echo off
setlocal
cd /d "%~dp0"
title REMUS - Local AI
echo.
echo  REMUS - YOUR LOCAL AI
echo  First launch prepares the environment automatically.
echo.
where py >nul 2>nul
if errorlevel 1 (
  echo Python 3.10+ was not found. Install Python from python.org and enable "Add Python to PATH".
  pause
  exit /b 1
)
py -3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3,10) else 1)"
if errorlevel 1 (
  echo REMUS needs Python 3.10 or newer.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  echo [1/3] Creating private REMUS environment...
  py -3 -m venv .venv
  if errorlevel 1 goto failed
)
echo [2/3] Checking REMUS runtime...
".venv\Scripts\python.exe" run_remus.py
if errorlevel 1 goto failed
exit /b 0
:failed
echo.
echo REMUS could not start. See the error above.
pause
exit /b 1
