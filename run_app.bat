@echo off
rem Sets up the project the first time, then starts the app.
cd /d "%~dp0"

if exist ".venv\ready.txt" goto run

set "PY=python"
where py >nul 2>nul && set "PY=py -3"
%PY% -c "import sys; print('Using Python', sys.version.split()[0]); sys.exit(sys.version_info < (3, 11))"
if errorlevel 1 (
  echo.
  echo This app needs Python 3.11 or newer. Install it from python.org and try again.
  goto failed
)

echo Setting up. This takes several minutes, but only the first time.
%PY% -m venv .venv
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
echo ok> ".venv\ready.txt"

:run
echo Starting the app. Press Ctrl+C here to stop it.
".venv\Scripts\python.exe" -m streamlit run app.py
exit /b

:failed
echo.
echo Setup did not finish. The message above says why.
pause
exit /b 1
