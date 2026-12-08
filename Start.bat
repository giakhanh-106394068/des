@echo off
setlocal
cd /d "%~dp0"
set "MUJOCO_GL=glfw"
set "PYTHONUTF8=1"
set "PY=..\.venv\Scripts\python.exe"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
set "URL=http://127.0.0.1:8765/"
curl.exe -fsS --max-time 2 "%URL%" | findstr /C:"Fable Robot" >nul
if not errorlevel 1 (
  start "" "%URL%"
  exit /b 0
)
echo Starting Fable Robot at %URL% - Press Ctrl+C to stop.
start "" /b powershell.exe -NoProfile -Command "foreach($i in 1..30){Start-Sleep 1; try{if((Invoke-WebRequest -UseBasicParsing -TimeoutSec 1 $env:URL).Content.Contains('Fable Robot')){Start-Process $env:URL;break}}catch{continue}}"
"%PY%" main.py
pause
