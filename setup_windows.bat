@echo off
setlocal
cd /d "%~dp0"

echo.
echo LAM Airfoil Designer - first-time setup
echo ========================================
echo Python 3.11 64-bit is required.
echo.

where py >nul 2>nul
if errorlevel 1 (
    echo ERROR: The Python launcher was not found.
    echo Install 64-bit Python 3.11 from https://www.python.org/downloads/
    echo Make sure "Add Python to PATH" is selected.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    py -3.11 -m venv .venv
    if errorlevel 1 (
        echo ERROR: Python 3.11 is not installed.
        echo Install Python 3.11, then run this setup again.
        pause
        exit /b 1
    )
)

call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip wheel setuptools

echo.
echo Select the PyTorch build to install:
echo   1. NVIDIA GPU with CUDA 12.6 support ^(also supports CPU mode^)
echo   2. CPU only
set /p TORCH_CHOICE="Enter 1 or 2: "

if "%TORCH_CHOICE%"=="1" (
    python -m pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu126
) else if "%TORCH_CHOICE%"=="2" (
    python -m pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cpu
) else (
    echo Invalid selection.
    pause
    exit /b 1
)

if errorlevel 1 goto :install_error
python -m pip uninstall -y hf-gradio >nul 2>nul
python -m pip install -r requirements.txt
if errorlevel 1 goto :install_error

python diagnostics.py
if errorlevel 1 goto :install_error
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0create_desktop_shortcut.ps1"
echo.
echo Setup is complete. Use the Airfoil Designer desktop shortcut
echo or double-click launch_auto.bat to start the desktop app.
pause
exit /b 0

:install_error
echo.
echo ERROR: Installation failed. Review the messages above.
pause
exit /b 1
