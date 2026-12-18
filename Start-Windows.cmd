@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
if exist ".venv\Scripts\python.exe" goto install

python -c "import sys; assert (3,10) <= sys.version_info[:2] <= (3,12)" >nul 2>nul
if errorlevel 1 (
    echo Install 64-bit Python 3.10, 3.11 or 3.12 and add it to PATH.
    goto failed
)
python -m venv .venv
if errorlevel 1 goto failed

:install
if exist ".venv\redaction-installed-v2" goto start
".venv\Scripts\python.exe" -m pip install --no-compile -r requirements.txt
if errorlevel 1 goto failed
type nul > ".venv\redaction-installed-v2"

:start
".venv\Scripts\python.exe" app.py
if errorlevel 1 goto failed
exit /b 0

:failed
echo Redaction Studio could not start. See the message above.
pause
exit /b 1
