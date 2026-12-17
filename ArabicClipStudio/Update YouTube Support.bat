@echo off
setlocal
set PYTHONUTF8=1
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run Setup Windows.bat first.
  pause
  exit /b 1
)
echo Updating YouTube support. Keep the app closed until this finishes.
".venv\Scripts\python.exe" -m pip install --upgrade -r requirements-youtube.txt
if errorlevel 1 (
  echo Update failed. Keep the error text and try again.
) else (
  echo YouTube support updated. Open Start Arabic Clip Studio.bat.
)
pause
