@echo off
setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul

REM ============================================================
REM TTS BACKEND MANAGER
REM ============================================================

for %%I in ("%~dp0..\..") do set "APP_ROOT=%%~fI"

set "INSTALL_DIR=%APP_ROOT%\install\TTS"
set "REGISTRY=%INSTALL_DIR%\tts_registry.txt"

cd /d "%APP_ROOT%" || (
    echo [ERROR] Cannot access application directory.
    pause
    exit /b 1
)

if not exist "%REGISTRY%" (
    echo [ERROR] TTS registry not found:
    echo "%REGISTRY%"
    pause
    exit /b 1
)

REM ============================================================
REM MAIN MENU
REM ============================================================

:menu
cls
echo ============================================================
echo Install TTS - Backend Manager
echo ============================================================
echo.
echo Select a backend to install or repair:
echo.

for /f "usebackq eol=# tokens=1-5 delims=|" %%A in ("%REGISTRY%") do (
    echo   [%%A] %%B - %%E
)

echo.
echo   [0] Back
echo.

set "TTS_ID="
set /p "TTS_ID=Choose a backend: "

if "!TTS_ID!"=="0" exit /b 0
if not defined TTS_ID goto :menu

REM ============================================================
REM FIND SELECTED BACKEND
REM ============================================================

set "TTS_LABEL="
set "TTS_VENV="
set "TTS_INSTALLER="

for /f "usebackq eol=# tokens=1-5 delims=|" %%A in ("%REGISTRY%") do (
    if "%%A"=="!TTS_ID!" (
        set "TTS_LABEL=%%B"
        set "TTS_VENV=%%C"
        set "TTS_INSTALLER=%%D"
    )
)

if not defined TTS_INSTALLER (
    echo.
    echo [ERROR] Unknown backend selection.
    pause
    goto :menu
)

REM ============================================================
REM VERIFY INSTALLER
REM ============================================================

if not exist "%INSTALL_DIR%\!TTS_INSTALLER!" (
    echo.
    echo [ERROR] Installer not found:
    echo "%INSTALL_DIR%\!TTS_INSTALLER!"
    pause
    goto :menu
)

REM ============================================================
REM CHECK EXISTING ENVIRONMENT
REM ============================================================

set "TTS_CLEAN=0"
set "TTS_ENV_DIR=%APP_ROOT%\venvs\!TTS_VENV!"

if not exist "!TTS_ENV_DIR!\." goto :run_installer

REM ============================================================
REM EXISTING ENVIRONMENT MENU
REM ============================================================

:existing_env_menu
cls
echo ============================================================
echo Existing TTS Environment
echo ============================================================
echo.
echo Backend:     !TTS_LABEL!
echo Environment: !TTS_VENV!
echo.
echo Choose what you want to do:
echo.
echo   [1] Repair/update and keep this venv
echo.
echo   [2] Clean reinstall
echo       Only this backend environment will be removed
echo.
echo   [0] Cancel and return to backend list
echo.

set "TTS_MODE="
set /p "TTS_MODE=Choose [1/2/0]: "

if "!TTS_MODE!"=="0" goto :menu

if "!TTS_MODE!"=="1" goto :run_installer

if "!TTS_MODE!"=="2" (
    set "TTS_CLEAN=1"
    goto :run_installer
)

echo.
echo [ERROR] Invalid choice. Select 1, 2 or 0.
pause
goto :existing_env_menu

REM ============================================================
REM RUN INSTALLER
REM ============================================================

:run_installer

echo.
echo ============================================================
echo Installing: !TTS_LABEL!
echo Environment: !TTS_VENV!
echo Installer:   !TTS_INSTALLER!
echo ============================================================
echo.

set "TTS_NOPAUSE=1"

if /i "!TTS_INSTALLER!"=="omnivoice_install.bat" goto :run_omnivoice

REM Standard backend installer
call "%INSTALL_DIR%\!TTS_INSTALLER!"
set "TTS_RC=!errorlevel!"
goto :installer_finished

REM ============================================================
REM OMNIVOICE SPECIAL HANDLING
REM ============================================================

:run_omnivoice

if "!TTS_CLEAN!"=="1" (
    call "%INSTALL_DIR%\!TTS_INSTALLER!" clean
) else (
    call "%INSTALL_DIR%\!TTS_INSTALLER!" keep
)

set "TTS_RC=!errorlevel!"

REM ============================================================
REM INSTALLER FINISHED
REM ============================================================

:installer_finished

set "TTS_NOPAUSE="
cd /d "%APP_ROOT%"

if "!TTS_RC!"=="2" (
    echo.
    echo [INFO] Installation cancelled.
    pause
    goto :menu
)

if not "!TTS_RC!"=="0" (
    echo.
    echo [ERROR] Installer returned exit code !TTS_RC!.
    pause
    goto :menu
)

REM ============================================================
REM VERIFY ENVIRONMENT
REM ============================================================

echo.

if exist "%TTS_ENV_DIR%\Scripts\python.exe" (
    >"%TTS_ENV_DIR%\.label" echo !TTS_LABEL! ^| TTS backend
    echo [OK] Backend environment registered for start.bat.
) else (
    echo [WARNING] Installer returned success,
    echo but the expected venv Python was not found.
    echo.
    echo Expected:
    echo "%TTS_ENV_DIR%\Scripts\python.exe"
)

echo.
pause
goto :menu