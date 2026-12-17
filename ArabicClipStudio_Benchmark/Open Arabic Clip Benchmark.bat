@echo off
setlocal
pushd "%~dp0"
set PYTHONUTF8=1
where py >nul 2>&1
if errorlevel 1 goto python
py -3 benchmark.py %*
goto finished
:python
python benchmark.py %*
:finished
set "bench_exit=%ERRORLEVEL%"
popd
pause
exit /b %bench_exit%
