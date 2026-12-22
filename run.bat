@echo off
title LOW-LIGHT ENHANCEMENT - Real-Time Visual Enhancement
color 0B

echo =====================================================================
echo  LOW-LIGHT ENHANCEMENT
echo  Real-Time Image and Video Enhancement in Low-Illumination Environments
echo =====================================================================
echo.

cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found in .venv.
    echo Please make sure the setup is completed.
    pause
    exit /b 1
)

echo [*] Activating isolated environment...
call .venv\Scripts\activate.bat

echo [*] Launching LOW-LIGHT ENHANCEMENT...
echo [*] Opening laboratory dashboard in your default browser...
echo.

.venv\Scripts\streamlit.exe run app.py --server.headless false

pause
