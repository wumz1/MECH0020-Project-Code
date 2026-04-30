rem Purpose: Launch the real-time synthetic ball tracking app with the project Python environment.
@echo off
setlocal

rem Resolve paths relative to this launcher so it works from any current directory.
set "SCRIPT_DIR=%~dp0"
set "APP_PY=%SCRIPT_DIR%app.py"

if not exist "%APP_PY%" (
  echo [ERROR] Cannot find app.py at "%APP_PY%"
  exit /b 1
)

set "PYTHON_CMD="
rem Try common Windows Python launch patterns and keep the first one that has
rem the scientific packages required by the app.
call :try_python python
call :try_python py -3.8
call :try_python py -3.12
call :try_python py -3.13
call :try_python py -3.14
call :try_python py -3

if not defined PYTHON_CMD (
  echo [ERROR] No Python interpreter with the required packages was found.
  echo         Required: numpy, opencv-python, pillow, matplotlib
  echo         Try installing them into one interpreter, for example:
  echo         python -m pip install numpy opencv-python pillow matplotlib scipy
  pause
  exit /b 1
)

if /I "%~1"=="--check" (
  rem --check is useful for GitHub users who want to confirm dependencies
  rem without opening the graphical app.
  echo [OK] Launcher configuration is valid.
  echo        Directory: "%SCRIPT_DIR%"
  echo        Python:    %PYTHON_CMD%
  echo        Script:    "%APP_PY%"
  exit /b 0
)

pushd "%SCRIPT_DIR%"
rem Run from the app folder so local imports such as engine.py resolve cleanly.
%PYTHON_CMD% "%APP_PY%"
set "EXIT_CODE=%ERRORLEVEL%"
popd

if not "%EXIT_CODE%"=="0" (
  echo.
  echo [ERROR] Realtime app exited with code %EXIT_CODE%.
  pause
)

exit /b %EXIT_CODE%

:try_python
rem Subroutine: test one interpreter command by importing required packages.
rem The first command that succeeds is stored in PYTHON_CMD.
if defined PYTHON_CMD exit /b 0
%* -c "import importlib.util, sys; mods=['numpy','cv2','PIL','matplotlib']; missing=[m for m in mods if importlib.util.find_spec(m) is None]; raise SystemExit(0 if not missing else 1)" >nul 2>nul
if %ERRORLEVEL%==0 set "PYTHON_CMD=%*"
exit /b 0
