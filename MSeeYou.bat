@echo off
setlocal
set "ENV=%~dp0.venv"
if exist "%ENV%\ready" goto start
echo Setting up MSeeYou. This happens once and downloads a few hundred MB...
py -3.11 -m venv "%ENV%" || goto nopython
"%ENV%\Scripts\python.exe" -m pip install --disable-pip-version-check -r "%~dp0requirements.txt" || goto failed
echo ok> "%ENV%\ready"
:start
start "" "%ENV%\Scripts\pythonw.exe" "%~dp0main.py" %*
exit /b 0
:nopython
echo.
echo MSeeYou needs Python 3.11. Get it from python.org, then open this file again.
pause
exit /b 1
:failed
echo.
echo The download didn't finish. Check your internet connection, then open this file again.
pause
exit /b 1
