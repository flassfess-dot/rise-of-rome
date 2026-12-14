@echo off
setlocal
call "%~dp0Night.cmd" start %*
if errorlevel 1 pause