@echo off
setlocal
cd /d "%~dp0"

echo.
echo Airfoil Designer - interface dependency repair
echo ===============================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo ERROR: The application environment was not found.
    echo Run setup_windows.bat first.
    pause
    exit /b 1
)

call ".venv\Scripts\activate.bat"
python -m pip uninstall -y hf-gradio >nul 2>nul
python -m pip install --upgrade --force-reinstall "gradio==5.49.1" "fastapi==0.119.0"
if errorlevel 1 goto :repair_error

python -m pip check
if errorlevel 1 goto :repair_error

python diagnostics.py
if errorlevel 1 goto :repair_error

echo.
echo Repair complete. Close this window and start Airfoil Designer again.
pause
exit /b 0

:repair_error
echo.
echo ERROR: Repair failed. Check the messages above and your internet connection.
pause
exit /b 1
