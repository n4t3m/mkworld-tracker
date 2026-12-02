@echo off
setlocal
pushd "%~dp0" || exit /b 1

set "trackerPython=%~dp0.venv-app\Scripts\pythonw.exe"
if not exist "%trackerPython%" set "trackerPython=%~dp0.venv\Scripts\pythonw.exe"
if not exist "%trackerPython%" (
    echo The Python environment is not installed.
    echo Run this command from the project folder, then try again:
    echo     uv sync --locked
    pause
    popd
    exit /b 1
)

start "" "%trackerPython%" -m mktracker.main %*
set "trackerExitCode=%errorlevel%"
popd
exit /b %trackerExitCode%
