@echo off
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"
chcp 65001 >nul
if not defined APP_ROOT set "APP_ROOT=%~dp0..\..\"
echo ============================================================
echo Forced Alignment - Installation
echo ============================================================
echo.
echo   [1] WhisperX Alignment  [shares venv_whisperx with WhisperX ASR]
echo   [2] Stable-TS           [separate venv / Whisper checkpoints]
echo   [3] Parakeet TDT 0.6B v3   [reuse existing ASR environment and model]
echo   [4] CrisperWhisper 2.0 Large   [separate venv / multilingual forced alignment]
echo   [5] Granite Speech 4.1 2B Plus   [separate venv / generated word timestamps]
echo   [6] Cohere Transcribe 2   [shared ASR environment / native and forced word timestamps]
echo   [0] Cancel
echo.
set "CHOICE="
set /p "CHOICE=Select alignment backend: "
if "!CHOICE!"=="1" call "%~dp0..\ASR\whisperx_install.bat"
if "!CHOICE!"=="2" call "%~dp0stable_ts_install.bat"
if "!CHOICE!"=="3" (
    set "PARAKEET_ALIGN_READY=1"
    if not exist "%APP_ROOT%\venvs\venv_parakeet\Scripts\python.exe" set "PARAKEET_ALIGN_READY=0"
    if not exist "%APP_ROOT%\state\parakeet.ok" set "PARAKEET_ALIGN_READY=0"
    if not exist "%APP_ROOT%\models\parakeet_tdt_0_6b_v3\config.json" set "PARAKEET_ALIGN_READY=0"
    dir /b "%APP_ROOT%\models\parakeet_tdt_0_6b_v3\*.safetensors" >nul 2>&1
    if errorlevel 1 set "PARAKEET_ALIGN_READY=0"
    if "!PARAKEET_ALIGN_READY!"=="1" (
        echo [OK] Reusing the installed Parakeet TDT environment and model.
    ) else (
        echo [INFO] Parakeet environment or model is missing; starting its installer.
        call "%~dp0..\ASR\parakeet_tdt_0_6b_v3.bat"
    )
)
if "!CHOICE!"=="4" call "%~dp0..\ASR\crisperwhisper_2_0.bat"
if "!CHOICE!"=="5" call "%~dp0..\ASR\granite_speech_4_1_2b_plus.bat"
if "!CHOICE!"=="6" call "%~dp0..\ASR\cohere_transcribe_2.bat"
if "!CHOICE!"=="0" goto :end
if not "!CHOICE!"=="1" if not "!CHOICE!"=="2" if not "!CHOICE!"=="0" if not "!CHOICE!"=="3" if not "!CHOICE!"=="4" if not "!CHOICE!"=="5" if not "!CHOICE!"=="6" echo [ERROR] Unknown option.
:end
endlocal
