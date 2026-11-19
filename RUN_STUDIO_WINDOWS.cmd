@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3 -m venv .venv
  if errorlevel 1 (echo Python virtual environment creation failed. & pause & exit /b 1)
)
.venv\Scripts\python.exe -m pip install -e ".[app]"
if errorlevel 1 (echo Dependency installation failed. & pause & exit /b 1)
.venv\Scripts\python.exe -m cellscope_ml.studio_launcher
if errorlevel 1 (echo App failed. Check terminal output. & pause & exit /b 1)
endlocal
