@echo off
setlocal
cd /d "%~dp0"
echo This launcher creates a local virtual environment and installs requirements.
echo Python 3.11 or 3.12 is recommended. Internet is needed for first-time setup.
echo.
if not exist ".venv\Scripts\python.exe" (
    where py >nul 2>nul
    if not errorlevel 1 (
        py -3 -m venv .venv
    ) else (
        python -m venv .venv
    )
)
if not exist ".venv\Scripts\python.exe" goto fail
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m ipykernel install --user --name racing-knowledge-sharing --display-name "Python (Racing Knowledge Sharing)"
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m jupyterlab "Racing_Knowledge_Sharing.ipynb"
goto end
:fail
echo.
echo Setup did not finish. Read the error above and see README.md.
pause
:end
endlocal
