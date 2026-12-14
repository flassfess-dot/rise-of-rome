@echo off
setlocal
set "PY=%~dp0..\..\.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Missing worktree .venv
  pause
  exit /b 1
)
if not "%~1"=="" goto cli
"%PY%" -B "%~dp0night_batch.py" menu
exit /b %ERRORLEVEL%
:cli
"%PY%" -B "%~dp0night_batch.py" %*
exit /b %ERRORLEVEL%