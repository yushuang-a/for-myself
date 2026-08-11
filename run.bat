@echo off
echo ============================================
echo   Personal Intro Agent - starting...
echo   Open in browser: http://127.0.0.1:8000
echo   Close this window to stop the server
echo ============================================
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
if errorlevel 1 (
    echo.
    echo   START FAILED. Possible causes:
    echo   - Port 8000 is in use. Find and kill it:
    echo       netstat -ano ^| findstr :8000
    echo       taskkill /PID pid /F
    echo   - Dependencies missing. Run:
    echo       pip install -r requirements.txt
    pause
)
