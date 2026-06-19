@echo off
cd /d "%~dp0"

echo Python launcher versions:
py -0p

echo.
echo Checking Python 3.11 Tkinter:
py -3.11 -c "import sys, tkinter; print(sys.version); tkinter.Tk().destroy(); print('Tkinter OK')"

echo.
echo Checking Python 3.12 Tkinter:
py -3.12 -c "import sys, tkinter; print(sys.version); tkinter.Tk().destroy(); print('Tkinter OK')"

echo.
echo Checking default python Tkinter:
python -c "import sys, tkinter; print(sys.version); tkinter.Tk().destroy(); print('Tkinter OK')"

pause
