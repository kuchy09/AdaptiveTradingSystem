@echo off
setlocal
cd /d "%~dp0.."

if not exist ".venv\Scripts\python.exe" (
    echo Project Python environment not found at .venv\Scripts\python.exe
    pause
    exit /b 1
)

".venv\Scripts\python.exe" -m scripts.audit_mt5_gap_ticks
set "result=%ERRORLEVEL%"
echo.
echo Gap tick audit exit code: %result%
echo Press any key to close this window.
pause >nul
exit /b %result%
