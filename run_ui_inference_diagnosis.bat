@echo off
setlocal
cd /d %~dp0
python scripts\diagnose_runtime_env.py
echo.
echo Report written to reports\ui_runtime_diagnosis.txt
endlocal
