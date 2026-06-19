@echo off
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo ERROR: .venv not found.
    echo Run setup.bat first.
    pause
    exit /b 1
)

".venv\Scripts\python.exe" "src/app_desktop_robot.py"
pause
