@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
 echo Create a 64-bit virtual environment first: py -3.12-64 -m venv .venv
 exit /b 1
)
.venv\Scripts\python.exe -c "import struct; assert struct.calcsize('P') == 8, 'Python 64-bit required'" || exit /b 1
.venv\Scripts\python.exe -m pip check || exit /b 1
.venv\Scripts\python.exe scripts\check_env.py || exit /b 1
.venv\Scripts\python.exe -m pytest -q tests tests_offline
exit /b %errorlevel%
