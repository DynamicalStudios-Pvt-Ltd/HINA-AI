@echo off
cd /d "%~dp0"
if exist "C:\Users\DELL\.venv\Scripts\python.exe" (
    "C:\Users\DELL\.venv\Scripts\python.exe" hina_desktop_app.py %*
) else (
    python hina_desktop_app.py %*
)
