@echo off
setlocal
call "%~dp0run.cmd" control --live
if errorlevel 1 pause
