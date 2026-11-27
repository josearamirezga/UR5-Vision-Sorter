@echo off
setlocal
set PYTHONDONTWRITEBYTECODE=1
if defined VISION_SORTER_PYTHON (
  set "sorter_python=%VISION_SORTER_PYTHON%"
) else if exist "%~dp0.venv\Scripts\python.exe" (
  set "sorter_python=%~dp0.venv\Scripts\python.exe"
) else if exist "%~dp0..\..\.venv\Scripts\python.exe" (
  set "sorter_python=%~dp0..\..\.venv\Scripts\python.exe"
) else (
  echo Python environment not found.
  echo From this folder, run:
  echo   py -3.13 -m venv .venv
  echo   .venv\Scripts\python.exe -m pip install -r requirements.txt
  echo Or set VISION_SORTER_PYTHON to an existing environment's python.exe.
  exit /b 1
)
if not exist "%sorter_python%" (
  echo The selected Python interpreter does not exist: "%sorter_python%"
  exit /b 1
)
pushd "%~dp0"
"%sorter_python%" -B -m vision_sorter %*
set "vision_exit_code=%ERRORLEVEL%"
popd
exit /b %vision_exit_code%
