@echo off
setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul
set "APP_ROOT=%~dp0"
for %%I in ("%APP_ROOT%.") do set "APP_ROOT=%%~fI"
set "REGISTRY=%APP_ROOT%\install\TTS\tts_registry.txt"
rem Set APP_ENTRY here if the application entrypoint has a different name.
rem Example: set "APP_ENTRY=main.py"
if not exist "%REGISTRY%" (
    echo [ERROR] TTS registry not found: %REGISTRY%
    pause
    exit /b 1
)

:menu
cls
echo ============================================================
echo Audio Tools - Select TTS Runtime
echo ============================================================
echo.
echo The application runs inside the selected backend environment.
echo Install a backend first if it is marked NOT INSTALLED.
echo.
for /f "usebackq eol=# tokens=1-5 delims=|" %%A in ("%REGISTRY%") do (
    if exist "%APP_ROOT%\venvs\%%C\Scripts\python.exe" (
        echo   [%%A] %%B  [INSTALLED]  - %%E
    ) else (
        echo   [%%A] %%B  [NOT INSTALLED]  - %%E
    )
)
echo.
echo   [0] Exit
echo.
set "CHOICE="
set /p "CHOICE=Choose the TTS runtime: "
if "!CHOICE!"=="0" exit /b 0

set "TTS_LABEL="
set "VENV_NAME="
for /f "usebackq eol=# tokens=1-5 delims=|" %%A in ("%REGISTRY%") do (
    if "%%A"=="!CHOICE!" (
        set "TTS_LABEL=%%B"
        set "VENV_NAME=%%C"
    )
)
if not defined VENV_NAME (
    echo [ERROR] Unknown selection.
    pause
    goto :menu
)
set "APP_PYTHON=%APP_ROOT%\venvs\!VENV_NAME!\Scripts\python.exe"
if not exist "!APP_PYTHON!" (
    echo [ERROR] This backend is not installed. Run install.bat ^> Install TTS.
    pause
    goto :menu
)

if not defined APP_ENTRY (
    for %%F in (main.py app.py run.py) do (
        if not defined APP_ENTRY if exist "%APP_ROOT%\%%F" set "APP_ENTRY=%APP_ROOT%\%%F"
    )
    for %%F in (app\main.py src\main.py) do (
        if not defined APP_ENTRY if exist "%APP_ROOT%\%%F" set "APP_ENTRY=%APP_ROOT%\%%F"
    )
)
if not defined APP_ENTRY (
    echo [ERROR] Application entrypoint was not found.
    echo Set APP_ENTRY in start.bat to the real path, for example app\main.py.
    pause
    goto :menu
)
if not exist "%APP_ENTRY%" if exist "%APP_ROOT%\%APP_ENTRY%" set "APP_ENTRY=%APP_ROOT%\%APP_ENTRY%"
if not exist "%APP_ENTRY%" (
    echo [ERROR] Application entrypoint does not exist: %APP_ENTRY%
    pause
    goto :menu
)

set "VIRTUAL_ENV=%APP_ROOT%\venvs\!VENV_NAME!"
set "PATH=%APP_ROOT%\venvs\!VENV_NAME!\Scripts;%PATH%"
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
cd /d "%APP_ROOT%"
echo.
echo Launching: !TTS_LABEL!
echo Python: !APP_PYTHON!
echo.
"!APP_PYTHON!" "%APP_ENTRY%" %*
set "APP_EXIT_CODE=!errorlevel!"
cd /d "%APP_ROOT%"
echo.
echo Application closed with exit code !APP_EXIT_CODE!.
pause
goto :menu
