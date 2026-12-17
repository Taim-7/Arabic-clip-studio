@echo off
set PYTHONUTF8=1
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run Setup Windows.bat first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" setup_ai.py %*
set AI_SETUP_RESULT=%ERRORLEVEL%
pause
exit /b %AI_SETUP_RESULT%
