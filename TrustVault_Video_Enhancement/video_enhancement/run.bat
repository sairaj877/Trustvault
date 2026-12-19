@echo off
cd /d "%~dp0"
if not exist app.py if exist video_enhancement\app.py cd video_enhancement
if not exist app.py (echo Put run.bat in the project folder that contains app.py & pause & exit /b 1)
if not exist venv\Scripts\python.exe python -m venv venv
if not exist venv\Scripts\python.exe (echo Python not found. Install it and tick Add to PATH & pause & exit /b 1)
venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 (echo Install failed. Check your internet connection & pause & exit /b 1)
where ffmpeg >nul 2>nul || (echo FFmpeg not found. Add the FFmpeg bin folder to PATH and reopen this terminal. & pause & exit /b 1)
where ffprobe >nul 2>nul || (echo FFprobe not found. Install a full FFmpeg build and add its bin folder to PATH. & pause & exit /b 1)
start "" cmd /c "timeout /t 4 >nul & start http://127.0.0.1:5000"
venv\Scripts\python.exe app.py
pause
