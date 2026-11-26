@echo off
setlocal
cd /d "%~dp0"

if not exist "venv\Scripts\python.exe" (
  echo Virtual environment missing. Run setup first.
  pause
  exit /b 1
)

set POCKETTTS_HOST=127.0.0.1
set POCKETTTS_PORT=8000
set POCKETTTS_THREADS=4
set OMP_NUM_THREADS=4
set MKL_NUM_THREADS=4
set OPENBLAS_NUM_THREADS=4

echo Starting standalone Pocket TTS on http://127.0.0.1:8000
echo CHIM / DwemerDistro is not required.
echo.

netstat -ano | findstr /R /C:":8000 .*LISTENING" >nul
if %errorlevel%==0 (
  echo Already running on port 8000.
) else (
  start "Pocket TTS standalone" "%~dp0venv\Scripts\python.exe" "%~dp0standalone_app.py" --host 127.0.0.1 --port 8000 --device cpu --threads 4
  timeout /t 8 /nobreak >nul
)
start "" "http://127.0.0.1:8000/"
endlocal
