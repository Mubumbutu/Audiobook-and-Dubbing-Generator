@echo off
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"
chcp 65001 >nul
if not defined APP_ROOT set "APP_ROOT=%~dp0..\..\"
echo ============================================================
echo NER - Named Entity Recognition
echo ============================================================
echo.
echo   [1] GLiNER multilingual v2.1  [PyTorch / multilingual / ~1.2 GB]
echo   [0] Cancel
echo.
set "CHOICE="
set /p "CHOICE=Select NER provider: "
if "!CHOICE!"=="1" call "%~dp0install_ner_gliner_multi_2_1.bat"
if "!CHOICE!"=="0" goto :end
if not "!CHOICE!"=="1" if not "!CHOICE!"=="0" echo [ERROR] Unknown option.
:end
endlocal
