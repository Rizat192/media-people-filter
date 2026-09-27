@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul

if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment...
  python -m venv .venv
)
call ".venv\Scripts\activate.bat"

echo Installing dependencies (first run downloads torch and ultralytics, can take a while)...
python -m pip install --upgrade pip >nul
pip install -r requirements.txt

python app.py
pause
