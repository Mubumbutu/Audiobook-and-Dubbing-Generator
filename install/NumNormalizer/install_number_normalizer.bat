@echo off
setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul
cd /d "%~dp0"

for %%I in ("%~dp0..\..") do set "APP_ROOT=%%~fI"
set "APP_DIR=%APP_ROOT%\app"
set "VENV_NAME=venv_number_normalizer"
set "VENV_DIR=%APP_ROOT%\venvs\%VENV_NAME%"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"
set "STATE_DIR=%APP_ROOT%\state"
set "CORE_MARKER=%STATE_DIR%\number_normalizer.ok"
set "MORFEUSZ_MARKER=%STATE_DIR%\number_normalizer_morfeusz.ok"
set "STANZA_MARKER=%STATE_DIR%\number_normalizer_stanza_models.ok"
set "DERBI_MARKER=%STATE_DIR%\number_normalizer_derbi.ok"
set "SPACY_MARKER=%STATE_DIR%\number_normalizer_spacy_de.ok"
set "URALIC_MARKER=%STATE_DIR%\number_normalizer_uralic.ok"
set "STANZA_DIR=%APP_ROOT%\models\number_normalizer\stanza_resources"
set "URALIC_HOME=%APP_ROOT%\models\number_normalizer\uralic_home"
set "DERBI_HOME=%APP_ROOT%\repo\number_normalizer\DERBI"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONPATH=%APP_DIR%"
set "STANZA_RESOURCES_DIR=%STANZA_DIR%"
set "NUMBER_NORMALIZER_URALIC_HOME=%URALIC_HOME%"
set "NUMBER_NORMALIZER_DERBI_HOME=%DERBI_HOME%"

:menu
cls
echo ============================================================
echo Number Normalizer - Installation
echo ============================================================
echo.
echo   Which languages do you want to install?
echo.
echo   [1] All: Polish, English, German
echo   [2] Polish
echo   [3] English
echo   [4] German
echo.
echo   [0] Back
echo.
set "CHOICE="
set /p "CHOICE=Choose an option: "
set "LANGS="
if "!CHOICE!"=="1" set "LANGS=pl en de"
if "!CHOICE!"=="2" set "LANGS=pl"
if "!CHOICE!"=="3" set "LANGS=en"
if "!CHOICE!"=="4" set "LANGS=de"
if "!CHOICE!"=="0" goto :end
if not defined LANGS goto :menu

set "FAILED="
call :find_python
if errorlevel 1 goto :python_error
"!BASE_PY!" -c "import struct,sys; sys.exit(0 if struct.calcsize('P') == 8 else 1)" >nul 2>&1
if errorlevel 1 goto :python_error

echo.
echo [INFO] Preparing the environment. This can take several minutes.
if exist "%VENV_PY%" (
    "%VENV_PY%" -c "import struct,sys; sys.exit(0 if sys.version_info[:2] in ((3,10),(3,11),(3,12),(3,13)) and struct.calcsize('P') == 8 else 1)" >nul 2>&1
    if errorlevel 1 rmdir /s /q "%VENV_DIR%"
)
if not exist "%VENV_PY%" "!BASE_PY!" -m venv "%VENV_DIR%"
if not exist "%VENV_PY%" goto :core_error
if not exist "%STATE_DIR%" mkdir "%STATE_DIR%"

"%VENV_PY%" -m pip install --upgrade pip setuptools wheel
if errorlevel 1 goto :core_error
"%VENV_PY%" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto :core_error
"%VENV_PY%" -m pip install -r "%~dp0requirements_number_normalizer.txt"
if errorlevel 1 goto :core_error
type nul > "%CORE_MARKER%"

echo.
echo [INFO] Downloading language models: !LANGS!
call "%~dp0install_number_normalizer_models.bat" stanza !LANGS!
if errorlevel 1 (
    set "FAILED=!FAILED! Language-models"
) else (
    type nul > "%STANZA_MARKER%"
)

for %%L in (!LANGS!) do (
    if "%%L"=="pl" call :setup_polish
    if "%%L"=="de" call :setup_german
)

"%VENV_PY%" -m pip check
if errorlevel 1 set "FAILED=!FAILED! Package-check"

echo.
echo ============================================================
if defined FAILED (
    echo [ERROR] Installation finished with problems:!FAILED!
    echo Scroll up to see the details, then run the installation again.
) else (
    echo [OK] Everything is installed: !LANGS!
)
echo ============================================================
pause
goto :end

:setup_polish
echo.
echo [INFO] Installing Polish grammar...
"%VENV_PY%" -m pip install -r "%~dp0requirements_number_normalizer_polish.txt"
if errorlevel 1 goto :polish_failed
"%VENV_PY%" -c "import morfeusz2; assert list(morfeusz2.Morfeusz(expand_tags=True).analyse('poziomu'))"
if errorlevel 1 goto :polish_failed
type nul > "%MORFEUSZ_MARKER%"
exit /b 0
:polish_failed
if exist "%MORFEUSZ_MARKER%" del /q "%MORFEUSZ_MARKER%"
set "FAILED=!FAILED! Polish-grammar"
exit /b 1

:setup_german
echo.
echo [INFO] Installing German grammar...
"%VENV_PY%" -m pip install -r "%~dp0requirements_number_normalizer_german_uralic.txt"
if errorlevel 1 goto :german_failed
call "%~dp0install_number_normalizer_models.bat" uralic deu
if errorlevel 1 goto :german_failed
type nul > "%URALIC_MARKER%"
exit /b 0
:german_failed
set "FAILED=!FAILED! German-grammar"
exit /b 1

:find_python
set "BASE_PY="
for %%V in (3.12 3.13 3.11 3.10) do (
    if not defined BASE_PY (
        for /f "delims=" %%P in ('py -%%V -c "import sys; print(sys.executable)" 2^>nul') do set "BASE_PY=%%P"
    )
)
if not defined BASE_PY (
    for /f "delims=" %%P in ('python -c "import sys; print(sys.executable)" 2^>nul') do set "BASE_PY=%%P"
)
if not defined BASE_PY exit /b 1
"!BASE_PY!" -c "import sys; sys.exit(0 if sys.version_info[:2] in ((3,10),(3,11),(3,12),(3,13)) else 1)" >nul 2>&1
if errorlevel 1 exit /b 1
exit /b 0

:python_error
echo [ERROR] 64-bit Python 3.10 - 3.13 was not found. Install it and run this again.
pause
goto :end
:core_error
echo [ERROR] The basic installation failed. Check your internet connection and the message above.
pause
goto :end
:end
endlocal
exit /b 0
