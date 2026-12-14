@echo off
REM One-click setup + run for Windows.  Usage: double-click, or run_all.bat in a terminal
cd /d "%~dp0"
if not exist .venv ( py -3 -m venv .venv || python -m venv .venv )
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt || goto :error
python -m src.pipeline || goto :error
python -m pytest -q || goto :error
echo.
echo Done. Start the app with:   .venv\Scripts\activate ^&^& streamlit run app\streamlit_app.py
echo Start the API with:         .venv\Scripts\activate ^&^& uvicorn api.main:app --port 8000
pause
exit /b 0
:error
echo Something failed - see the message above and docs\HOW_TO_RUN.md (Troubleshooting).
pause
exit /b 1
