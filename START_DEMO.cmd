@echo off
setlocal
cd /d "%~dp0backend"
set "DEMO_PY=%CD%\.venv\Scripts\python.exe"
if exist "%DEMO_PY%" goto check
if exist "..\.venv\Scripts\python.exe" set "DEMO_PY=%CD%\..\.venv\Scripts\python.exe"
if exist "%DEMO_PY%" goto check
py -3.12 -m venv .venv || goto failed
:check
"%DEMO_PY%" -c "import sys,fastapi,uvicorn,multipart,yaml,httpx,dotenv,docx,openpyxl,pypdf,audioop;assert sys.version_info[:2]==(3,12)" >nul 2>&1
if not errorlevel 1 goto run
"%DEMO_PY%" -m pip install -r requirements-demo.txt || goto failed
:run
set VOXA_TTS_PREWARM=false
set VOXA_AUDIO_CACHE_GCS=false
set REQUIRE_CLOUD_STORAGE=false
set VOXA_STATE_BACKEND=local
set VOXA_OUTBOUND_ENABLED=false
set EXOTEL_ENABLE_LIVE=false
set "DEMO_ENV="
if exist .env set "DEMO_ENV=--env-file .env"
echo Open http://127.0.0.1:8000/studio
"%DEMO_PY%" -m uvicorn app.main:app %DEMO_ENV% --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
if errorlevel 1 goto failed
exit /b 0
:failed
echo Check the error above. The demo requires Python 3.12 and an available port 8000.
pause
exit /b 1
