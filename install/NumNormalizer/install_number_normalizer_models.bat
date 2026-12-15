@echo off
setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul
cd /d "%~dp0"

for %%I in ("%~dp0..\..") do set "APP_ROOT=%%~fI"
set "APP_DIR=%APP_ROOT%\app"
set "VENV_PY=%APP_ROOT%\venvs\venv_number_normalizer\Scripts\python.exe"
set "STANZA_DIR=%APP_ROOT%\models\number_normalizer\stanza_resources"
set "URALIC_HOME=%APP_ROOT%\models\number_normalizer\uralic_home"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONPATH=%APP_DIR%"
set "STANZA_RESOURCES_DIR=%STANZA_DIR%"
set "NUMBER_NORMALIZER_URALIC_HOME=%URALIC_HOME%"
set "NUMBER_NORMALIZER_DERBI_HOME=%APP_ROOT%\repo\number_normalizer\DERBI"

if not exist "%VENV_PY%" (
    echo [ERROR] Number Normalizer environment not found.
    echo Run install_number_normalizer.bat and install the environment first.
    exit /b 1
)

set "ACTION=%~1"
if /i "%ACTION%"=="stanza" goto :stanza_args
if /i "%ACTION%"=="uralic" goto :uralic_args
if /i "%ACTION%"=="spacy" goto :spacy_args
if /i "%ACTION%"=="all" goto :all

echo ============================================================
echo Number Normalizer - Model Downloader
echo ============================================================
echo.
echo   [1] Download Stanza models (pl, en, de)
echo   [2] Download German spaCy model for DERBI
echo   [3] Download optional German UralicNLP / HFST model for analysis and generation probing
echo   [4] Download all installed backend models
echo   [0] Cancel
echo.
set "CHOICE="
set /p "CHOICE=Choose an option: "
if "!CHOICE!"=="1" (
    set "LANGUAGES=pl en de"
    goto :stanza_run
)
if "!CHOICE!"=="2" goto :spacy_run
if "!CHOICE!"=="3" (
    set "LANGUAGES=deu"
    goto :uralic_run
)
if "!CHOICE!"=="4" goto :all
if "!CHOICE!"=="0" exit /b 0
echo [ERROR] Invalid option.
exit /b 1

:stanza_args
set "LANGUAGES=%~2 %~3 %~4 %~5 %~6 %~7 %~8 %~9"
if not defined LANGUAGES set "LANGUAGES=pl en de"
goto :stanza_run

:uralic_args
set "LANGUAGES=%~2 %~3 %~4 %~5 %~6 %~7 %~8 %~9"
if not defined LANGUAGES set "LANGUAGES=deu"
goto :uralic_run

:spacy_args
set "SPACY_MODEL=%~2"
if not defined SPACY_MODEL set "SPACY_MODEL=de_core_news_sm"
goto :spacy_run

:stanza_run
if not exist "%STANZA_DIR%" mkdir "%STANZA_DIR%"
echo [INFO] Downloading Stanza models: !LANGUAGES!
"%VENV_PY%" -m NumNormalizer.model_manager stanza !LANGUAGES! --model-dir "%STANZA_DIR%"
if errorlevel 1 exit /b 1
echo [OK] Stanza models downloaded.
exit /b 0

:spacy_run
echo [INFO] Downloading spaCy model: !SPACY_MODEL!
"%VENV_PY%" -m NumNormalizer.model_manager spacy !SPACY_MODEL!
if errorlevel 1 exit /b 1
echo [OK] spaCy model downloaded and loaded.
exit /b 0

:uralic_run
"%VENV_PY%" -c "import uralicNLP" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] UralicNLP is not installed.
    echo Run install_number_normalizer.bat and choose German.
    exit /b 1
)
if not exist "%URALIC_HOME%" mkdir "%URALIC_HOME%"
echo [INFO] Downloading UralicNLP morphology model(s): !LANGUAGES!
"%VENV_PY%" -m NumNormalizer.model_manager uralic !LANGUAGES! --home-dir "%URALIC_HOME%"
if errorlevel 1 exit /b 1
echo [OK] UralicNLP morphology model(s) downloaded.
exit /b 0

:all
call "%~f0" stanza pl en de
if errorlevel 1 exit /b 1
"%VENV_PY%" -c "import importlib.util,sys; sys.exit(0 if importlib.util.find_spec('spacy') and importlib.util.find_spec('DERBI') else 1)" >nul 2>&1
if not errorlevel 1 (
    call "%~f0" spacy de_core_news_sm
    if errorlevel 1 exit /b 1
)
"%VENV_PY%" -c "import uralicNLP" >nul 2>&1
if not errorlevel 1 (
    call "%~f0" uralic deu
    if errorlevel 1 exit /b 1
)
echo [OK] Models for installed backends are ready.
exit /b 0
