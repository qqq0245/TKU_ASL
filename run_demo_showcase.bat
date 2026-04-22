@echo off
setlocal
set MODEL=%1
if "%MODEL%"=="" set MODEL=fusion
python scripts\run_demo_showcase.py --model %MODEL% --also-run-contrast
exit /b %ERRORLEVEL%
