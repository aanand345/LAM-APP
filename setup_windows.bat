@echo off
setlocal
cd /d "%~dp0"

REM ============================================================
REM Download the LAM model weights when they are not installed
REM ============================================================

set "WEIGHTS_DIR=%~dp0ADAPT\model"
set "WEIGHTS_FILE=%WEIGHTS_DIR%\svdkl_pcaInput_weights.pt"
set "WEIGHTS_TEMP=%WEIGHTS_FILE%.download"
set "WEIGHTS_URL=https://github.com/aanand345/LAM-APP/releases/download/v1.0.0/svdkl_pcaInput_weights.pt"

if not exist "%WEIGHTS_DIR%" mkdir "%WEIGHTS_DIR%"

if not exist "%WEIGHTS_FILE%" (
    echo.
    echo Downloading LAM model weights...
    echo This may take several minutes.
    
    powershell -NoProfile -ExecutionPolicy Bypass -Command ^
        "$ProgressPreference='SilentlyContinue'; Invoke-WebRequest -Uri '%WEIGHTS_URL%' -OutFile '%WEIGHTS_TEMP%'"

    if errorlevel 1 (
        echo.
        echo ERROR: The model weights could not be downloaded.
        if exist "%WEIGHTS_TEMP%" del "%WEIGHTS_TEMP%"
        pause
        exit /b 1
    )

    move /Y "%WEIGHTS_TEMP%" "%WEIGHTS_FILE%" >nul

    echo Model weights downloaded successfully.
) else (
    echo Model weights are already installed.
)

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
