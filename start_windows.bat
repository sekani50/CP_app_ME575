@echo off
rem Start the CP app on Windows: double-click this file.
rem First run: creates a Python environment in .venv and installs the packages (a few minutes, needs internet).
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3 -m venv .venv || python -m venv .venv || (echo Python 3.10 or newer is needed: https://www.python.org & pause & exit /b 1)
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt || (echo Install failed. & pause & exit /b 1)
)
set CPSIM_KINETICS=K2
set CPSIM_KEEP_LINE=1
".venv\Scripts\python.exe" -m streamlit run app\Home.py --server.address localhost --server.port 8501
pause
