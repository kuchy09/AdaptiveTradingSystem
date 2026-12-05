@echo off
setlocal

rem Run from the logged-in desktop session so Python can use that session's MT5 IPC pipe.
cd /d "%~dp0.."

if not exist ".venv\Scripts\python.exe" (
    echo Project Python environment not found at .venv\Scripts\python.exe
    echo Open the project in PowerShell and create the documented virtual environment first.
    pause
    exit /b 1
)

".venv\Scripts\python.exe" -m infrastructure.data.collect_history --terminal-path "C:\Program Files\MetaTrader 5\terminal64.exe" --verify-repeat --quality-report
set "result=%ERRORLEVEL%"

echo.
if "%result%"=="0" (
    echo Phase 2 collection and repeat check completed.
) else (
    echo Phase 2 collection failed with exit code %result%.
)
echo Keep this window open to review the report, then press any key to close it.
pause >nul
exit /b %result%
