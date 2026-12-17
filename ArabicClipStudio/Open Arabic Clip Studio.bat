@echo off
setlocal
set PYTHONUTF8=1
cd /d "%~dp0"
set "ACS_PYTHON="
py -3.13 -c "import sys; assert sys.maxsize > 2**32" >nul 2>nul
if not errorlevel 1 (
  set "ACS_PYTHON=py -3.13"
  goto run
)
py -3.12 -c "import sys; assert sys.maxsize > 2**32" >nul 2>nul
if not errorlevel 1 (
  set "ACS_PYTHON=py -3.12"
  goto run
)
py -3.11 -c "import sys; assert sys.maxsize > 2**32" >nul 2>nul
if not errorlevel 1 (
  set "ACS_PYTHON=py -3.11"
  goto run
)
python -c "import sys; assert (3, 11) <= sys.version_info[:2] <= (3, 13) and sys.maxsize > 2**32" >nul 2>nul
if not errorlevel 1 (
  set "ACS_PYTHON=python"
  goto run
)
echo Install standard 64-bit Python 3.13, 3.12 or 3.11.
echo https://www.python.org/downloads/release/python-31316/
echo Select the Python launcher, or add Python to PATH, then open this file again.
pause
exit /b 1
:run
%ACS_PYTHON% launch_windows.py %*
set "ACS_EXIT=%ERRORLEVEL%"
pause
exit /b %ACS_EXIT%
