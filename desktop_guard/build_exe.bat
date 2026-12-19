@echo off
setlocal enabledelayedexpansion

cd /d "%~dp0"
echo [VeriScan Desktop Guard] Preparing build environment...

if not exist ".build_venv\Scripts\python.exe" (
    echo Creating dedicated PyInstaller build virtual environment...
    python -m venv .build_venv
    if errorlevel 1 (
        echo ERROR: Failed to create build virtual environment. Ensure Python 3.10+ is on PATH.
        exit /b 1
    )
)

echo Installing/updating dependencies from requirements.txt...
".build_venv\Scripts\python.exe" -m pip install --upgrade pip
".build_venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: Failed to install desktop_guard dependencies.
    exit /b 1
)

echo Building VeriScanGuard.exe with PyInstaller...
".build_venv\Scripts\pyinstaller.exe" --noconfirm --clean --onefile --windowed --name VeriScanGuard --collect-all customtkinter veriscan_guard.py
if errorlevel 1 (
    echo ERROR: PyInstaller build failed.
    exit /b 1
)

echo.
echo ============================================================
echo Build complete: %~dp0dist\VeriScanGuard.exe
echo ============================================================
endlocal
