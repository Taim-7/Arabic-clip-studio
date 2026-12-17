@echo off
setlocal
cd /d "%~dp0"
call "Open Arabic Clip Studio.bat" --setup %*
exit /b %ERRORLEVEL%
