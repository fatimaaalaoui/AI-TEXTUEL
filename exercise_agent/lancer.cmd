@echo off
cd /d "%~dp0"
if defined VIRTUAL_ENV goto ready
if exist "..\.venv\Scripts\activate.bat" call "..\.venv\Scripts\activate.bat"
if defined VIRTUAL_ENV goto ready
if exist "..\deepening_agent\.venv\Scripts\activate.bat" call "..\deepening_agent\.venv\Scripts\activate.bat"
:ready
python -c "import fastapi, uvicorn, pydantic" || goto missing
start "" "http://127.0.0.1:8020"
python app.py
pause
exit /b
:missing
echo Activez votre environnement puis lancez python -m pip install -r requirements.txt
pause
