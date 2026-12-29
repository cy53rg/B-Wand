@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" whiteboard.py %*
pause
