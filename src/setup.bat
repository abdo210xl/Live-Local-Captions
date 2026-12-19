@echo off
cd /d "%~dp0"
echo === Live Captions setup (run once) ===
py -3.11 -m venv venv
if errorlevel 1 (
  echo.
  echo Python 3.11 was not found. Install Python 3.11.9 from python.org first,
  echo then run setup.bat again.
  pause
  exit /b 1
)
call venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 goto fail
python download_models.py
if errorlevel 1 goto fail
echo.
echo Setup finished. Double-click run.bat to start the app.
pause
exit /b 0
:fail
echo.
echo Something failed above. Check the internet connection and run setup.bat again.
pause
exit /b 1
