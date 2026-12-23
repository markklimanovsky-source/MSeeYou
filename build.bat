@echo off
rem Makes dist\MSeeYou.exe. Open MSeeYou.bat once first, so that .venv exists.
cd /d "%~dp0"
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -q pyinstaller==6.22.3 || exit /b 1
".venv\Scripts\python.exe" -m PyInstaller --noconfirm --clean --onefile --windowed --name MSeeYou --icon icon.ico --add-data "models;models" --add-data "sounds;sounds" --add-data "pictures;pictures" --add-data "config.toml;." --add-data "icon.ico;." --collect-all mediapipe --hidden-import sounddevice main.py %* || exit /b 1
