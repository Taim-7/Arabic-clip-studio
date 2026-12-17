@echo off
setlocal
set PYTHONUTF8=1
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run Setup Windows.bat first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" repair_storage.py %*
set "repair_result=%errorlevel%"
pause
exit /b %repair_result%
