@echo off
cd /d "%~dp0"
echo Starting NIA Pune MDP P859 - AI Health Claims Demo Dashboard...
echo Opening http://localhost:8085 in your browser...
start "" http://localhost:8085
".venv\Scripts\python.exe" app.py
pause
