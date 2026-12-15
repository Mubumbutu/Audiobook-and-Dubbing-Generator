@echo off
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"
chcp 65001 >nul

set "INSTALL_DIR=%~dp0"
set "REGISTRY=%INSTALL_DIR%speech_registry.txt"

:menu
cls
echo ============================================================
echo Speech Extractor Engines - Installation
echo ============================================================
echo Every model is installed into its own virtual environment.
echo.

if not exist "%REGISTRY%" (
    echo [ERROR] Speech extractor registry not found:
    echo "%REGISTRY%"
    pause
    goto :end
)

set "COUNT=0"
for /f "usebackq eol=# tokens=1-4 delims=|" %%A in ("%REGISTRY%") do (
    set /a COUNT+=1
    set "ENTRY_FILE_!COUNT!=%%A"
    set "ENTRY_NAME_!COUNT!=%%B"
)

if "!COUNT!"=="0" (
    echo [INFO] No speech extractors are listed in the registry.
    pause
    goto :end
)

for /l %%I in (1,1,!COUNT!) do echo   [%%I] !ENTRY_NAME_%%I!
echo.
echo   [0] Back
echo.
set "CHOICE="
set /p "CHOICE=Select: "

if "!CHOICE!"=="0" goto :end

set "SEL_FILE="
for /l %%I in (1,1,!COUNT!) do if "!CHOICE!"=="%%I" set "SEL_FILE=!ENTRY_FILE_%%I!"

if not defined SEL_FILE (
    echo [ERROR] Invalid option.
    pause
    goto :menu
)

if exist "%INSTALL_DIR%!SEL_FILE!" (
    call "%INSTALL_DIR%!SEL_FILE!"
) else (
    echo.
    echo [ERROR] Installer is missing:
    echo "%INSTALL_DIR%!SEL_FILE!"
    pause
)
goto :menu

:end
endlocal
exit /b 0
