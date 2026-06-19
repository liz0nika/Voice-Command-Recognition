@echo off
cd /d "%~dp0"

set PY_CMD=

echo Searching for Python with working Tkinter...

py -3.11 -c "import tkinter; tkinter.Tk().destroy()" >nul 2>nul
if not errorlevel 1 set PY_CMD=py -3.11

if not defined PY_CMD (
    py -3.12 -c "import tkinter; tkinter.Tk().destroy()" >nul 2>nul
    if not errorlevel 1 set PY_CMD=py -3.12
)

if not defined PY_CMD (
    python -c "import tkinter; tkinter.Tk().destroy()" >nul 2>nul
    if not errorlevel 1 set PY_CMD=python
)

if not defined PY_CMD (
    echo ERROR: Python with working Tkinter was not found.
    echo Install Python 3.11 or Python 3.12 from python.org.
    echo During installation enable: Add Python to PATH and tcl/tk and IDLE.
    echo Then delete the old .venv folder and run setup.bat again.
    pause
    exit /b 1
)

echo Using: %PY_CMD%

if exist ".venv" (
    echo Removing old virtual environment...
    rmdir /s /q ".venv"
)

echo Creating virtual environment...
%PY_CMD% -m venv .venv

if not exist ".venv\Scripts\python.exe" (
    echo ERROR: virtual environment was not created.
    pause
    exit /b 1
)

echo Checking Tkinter inside virtual environment...
".venv\Scripts\python.exe" -c "import tkinter; tkinter.Tk().destroy()" >nul 2>nul
if errorlevel 1 (
    echo ERROR: Tkinter is broken inside .venv.
    echo Install Python 3.11 or 3.12 with tcl/tk and IDLE, then run setup.bat again.
    pause
    exit /b 1
)

echo Installing dependencies...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt

if errorlevel 1 (
    echo ERROR: dependencies installation failed.
    pause
    exit /b 1
)

echo Setup completed successfully.
pause
