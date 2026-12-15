@echo off
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"
chcp 65001 >nul
if not defined APP_ROOT set "APP_ROOT=%~dp0..\..\"
echo ============================================================
echo ASR - Automatic Speech Recognition
echo ============================================================
echo.
echo   [1] WhisperX          [Windows / PyTorch / shared with alignment]
echo   [2] Omnilingual ASR   [WSL2 / Linux / large multilingual model]
echo   [3] MOSS-Transcribe-Diarize   [Windows / PyTorch / shared with diarization]
echo   [4] Parakeet TDT 0.6B v3   [Windows / PyTorch / 25 European languages]
echo   [5] VibeVoice-ASR 8B   [Windows / PyTorch / ASR + diarization]
echo   [6] CrisperWhisper 2.0 Large   [Windows / PyTorch / ASR + alignment]
echo   [7] Granite Speech 4.1 2B Plus   [Windows / PyTorch / ASR + alignment + diarization]
echo   [8] NVIDIA Canary-1B-v2   [Windows / PyTorch / multilingual ASR + optional timestamps]
echo   [9] Cohere Transcribe 2   [Windows / PyTorch / 14 languages / word timestamps]
echo   [0] Cancel
echo.
set "CHOICE="
set /p "CHOICE=Select ASR backend: "
if "!CHOICE!"=="1" call "%~dp0whisperx_install.bat"
if "!CHOICE!"=="2" call "%~dp0meta_omnilingual_install.bat"
if "!CHOICE!"=="3" call "%~dp0moss_transcribe_diarize_0_9b.bat" --mode asr
if "!CHOICE!"=="4" call "%~dp0parakeet_tdt_0_6b_v3.bat"
if "!CHOICE!"=="5" call "%~dp0vibevoice.bat" --mode asr
if "!CHOICE!"=="6" call "%~dp0crisperwhisper_2_0.bat"
if "!CHOICE!"=="7" call "%~dp0granite_speech_4_1_2b_plus.bat"
if "!CHOICE!"=="8" call "%~dp0canary_1b_v2.bat"
if "!CHOICE!"=="9" call "%~dp0cohere_transcribe_2.bat"
if "!CHOICE!"=="0" goto :end
if not "!CHOICE!"=="1" if not "!CHOICE!"=="2" if not "!CHOICE!"=="3" if not "!CHOICE!"=="4" if not "!CHOICE!"=="5" if not "!CHOICE!"=="6" if not "!CHOICE!"=="7" if not "!CHOICE!"=="8" if not "!CHOICE!"=="9" echo [ERROR] Unknown option.
:end
endlocal
