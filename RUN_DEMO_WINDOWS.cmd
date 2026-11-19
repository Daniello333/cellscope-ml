@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3 -m venv .venv || exit /b 1
)
".venv\Scripts\python.exe" -m pip install -e ".[test,h5ad]" || exit /b 1
".venv\Scripts\python.exe" -m cellscope_ml donor-eval --demo --out donor_v04_results || exit /b 1
echo.
echo Wyniki zapisane do donor_v04_results
pause
