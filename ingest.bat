@echo off
echo ============================================
echo   Generating knowledge base from materials/
echo ============================================
python -m app.ingest
if errorlevel 1 (
    echo.
    echo   FAILED. Check:
    echo   - .env has your API keys
    echo   - materials/ has supported files
    pause
)
echo.
pause
