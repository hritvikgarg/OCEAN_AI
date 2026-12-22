@echo off
REM Double-click to start the ForgeAI web UI. The first start creates .venv and installs pypdf.
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Setting up, one time only...
  py -3 -m venv .venv 2>nul || python -m venv .venv
  if not exist .venv\Scripts\python.exe (
    echo Python 3.10 or newer is required: https://www.python.org/downloads/
    pause
    exit /b 1
  )
)
.venv\Scripts\python.exe -c "import pypdf" 2>nul || .venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 (
  echo Installing the requirements failed. See the message above.
  pause
  exit /b 1
)
.venv\Scripts\python.exe ui.py %*
if errorlevel 1 pause
endlocal
