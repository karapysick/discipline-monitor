@echo off
chcp 65001 >nul
cd /d "%~dp0"
py -3.12 -c "import sys" >nul 2>nul
if errorlevel 1 (
  echo Установите Python 3.12 с python.org с компонентом Python Launcher.
  echo Затем снова откройте start_windows.bat.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv
  if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m streamlit run app.py
pause
exit /b 0
:failed
echo Не удалось установить зависимости. Сообщение об ошибке показано выше.
pause
exit /b 1
