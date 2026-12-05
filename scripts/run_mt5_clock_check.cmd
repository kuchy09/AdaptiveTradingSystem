@echo off
setlocal
cd /d "%~dp0.."

if not exist ".venv\Scripts\python.exe" (
    echo Project Python environment not found at .venv\Scripts\python.exe
    pause
    exit /b 1
)

".venv\Scripts\python.exe" scripts\inspect_mt5_clock.py
set "result=%ERRORLEVEL%"
echo.
echo Diagnostic exit code: %result%
echo Press any key to close this window.
pause >nul
exit /b %result%
