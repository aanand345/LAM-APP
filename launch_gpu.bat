@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" goto :not_setup
set "AIRFOIL_DEVICE_DEFAULT=NVIDIA GPU"
".venv\Scripts\python.exe" desktop.py
if errorlevel 1 pause
exit /b
:not_setup
echo Run setup_windows.bat first.
pause
