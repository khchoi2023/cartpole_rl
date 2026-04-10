@echo off
setlocal

cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo .venv\Scripts\python.exe not found.
    echo Run setup first:
    echo   python -m venv .venv
    echo   .venv\Scripts\python.exe -m pip install -r requirements.txt
    pause
    exit /b 1
)

if not exist "models\q_table.pkl" (
    echo models\q_table.pkl not found.
    echo Run training first:
    echo   .venv\Scripts\python.exe -m cartpole_rl.train
    pause
    exit /b 1
)

".venv\Scripts\python.exe" -m cartpole_rl.evaluate_gui

echo.
echo Finished. Press any key to close this window.
pause >nul
