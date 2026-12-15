@echo off
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"
chcp 65001 >nul
if not defined APP_ROOT set "APP_ROOT=%~dp0..\..\"
echo ============================================================
echo Speaker diarization
echo ============================================================
echo.
echo   [1] WhisperX + pyannote   [Windows / PyTorch / shared with ASR and alignment]
echo   [2] MOSS-Transcribe-Diarize   [Windows / PyTorch / shared with MOSS ASR]
echo   [3] VibeVoice-ASR   [Windows / PyTorch / shared with VibeVoice ASR]
echo   [4] Granite Speech 4.1 2B Plus   [Windows / PyTorch / shared with ASR and alignment]
echo   [0] Cancel
echo.
set "CHOICE="
set /p "CHOICE=Select diarization backend: "
if "!CHOICE!"=="1" goto :install_whisperx
if "!CHOICE!"=="2" goto :install_moss
if "!CHOICE!"=="3" goto :install_vibevoice
if "!CHOICE!"=="4" goto :install_granite
if "!CHOICE!"=="0" goto :end
echo [ERROR] Unknown option.
goto :end

:install_whisperx
if not defined HF_TOKEN if not exist "%APP_ROOT%\.hf_token" (
    echo [WARNING] No HuggingFace token found.
    echo           pyannote diarization needs a token. The application asks for it
    echo           on first use and saves it to %APP_ROOT%\.hf_token
    echo           Accept the terms of these models first:
    echo             https://huggingface.co/pyannote/segmentation-3.0
    echo             https://huggingface.co/pyannote/speaker-diarization-3.1
    echo             https://huggingface.co/pyannote/speaker-diarization-community-1
    echo.
)
call "%~dp0..\ASR\whisperx_install.bat"
goto :end

:install_moss
call "%~dp0..\ASR\moss_transcribe_diarize_0_9b.bat" --mode diarize
goto :end

:install_vibevoice
call "%~dp0..\ASR\vibevoice.bat" --mode diarize
goto :end

:install_granite
call "%~dp0..\ASR\granite_speech_4_1_2b_plus.bat"
goto :end

:end
endlocal
