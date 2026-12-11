@echo off
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%LOCALAPPDATA%\venvs\research-agent\Scripts\python.exe"
"%PY%" -m streamlit run app.py
pause
