@echo off
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"
chcp 65001 >nul

for %%I in ("%~dp0.") do set "APP_ROOT=%%~fI"
set "INSTALL_DIR=%APP_ROOT%\install"
set "STATE_DIR=%APP_ROOT%\state"
set "VENV_DIR=%APP_ROOT%\venvs"
set "TTS_REGISTRY=%INSTALL_DIR%\TTS\tts_registry.txt"

:main_menu
cls
echo ============================================================
echo Audio Tools - Installation Manager
echo ============================================================
echo.
echo   [1] Install Tools
echo   [2] Install TTS
echo   [3] Audio Enhancement
echo   [4] Installation Status
echo   [5] Launch Application
echo.
echo   [0] Exit
echo.
set "CHOICE="
set /p "CHOICE=Choose an option: "

if "!CHOICE!"=="1" goto :tools_menu
if "!CHOICE!"=="2" goto :tts_menu
if "!CHOICE!"=="3" goto :audio_enhancement_menu
if "!CHOICE!"=="4" goto :status_menu
if "!CHOICE!"=="5" goto :launch_app
if "!CHOICE!"=="0" goto :exit

echo [ERROR] Invalid option.
pause
goto :main_menu

:tools_menu
cls
echo ============================================================
echo Install Tools
echo ============================================================
echo.
echo   [1] ASR
echo   [2] NER
echo   [3] Forced Alignment
echo   [4] Diarization
echo   [5] Speech Extractor
echo   [6] Number Normalizer
echo   [0] Back
echo.
set "CHOICE="
set /p "CHOICE=Choose a tool: "

if "!CHOICE!"=="1" call :run_optional "%INSTALL_DIR%\ASR\install_asr.bat" "ASR"
if "!CHOICE!"=="2" call :run_optional "%INSTALL_DIR%\NER\install_ner.bat" "NER"
if "!CHOICE!"=="3" call :run_optional "%INSTALL_DIR%\Alignment\install_alignment.bat" "Forced Alignment"
if "!CHOICE!"=="4" call :run_optional "%INSTALL_DIR%\Diarization\install_diarize.bat" "Diarization"
if "!CHOICE!"=="5" call :run_speech_extractor
if "!CHOICE!"=="6" call :run_optional "%INSTALL_DIR%\NumNormalizer\install_number_normalizer.bat" "Number Normalizer"
if "!CHOICE!"=="0" goto :main_menu

if not "!CHOICE!"=="1" if not "!CHOICE!"=="2" if not "!CHOICE!"=="3" if not "!CHOICE!"=="4" if not "!CHOICE!"=="5" if not "!CHOICE!"=="6" if not "!CHOICE!"=="0" (
    echo [ERROR] Invalid option.
    pause
)
goto :tools_menu

:run_optional
if exist "%~1" (
    call "%~1"
) else (
    echo.
    echo [INFO] Optional installer is not present: %~2
    echo        Expected file: "%~1"
    pause
)
exit /b 0

:run_speech_extractor
if exist "%INSTALL_DIR%\SpeechExtractor\install_speech_extractor.bat" (
    call "%INSTALL_DIR%\SpeechExtractor\install_speech_extractor.bat"
) else (
    echo.
    echo [ERROR] Speech Extractor installer not found:
    echo "%INSTALL_DIR%\SpeechExtractor\install_speech_extractor.bat"
    pause
)
exit /b 0

:tts_menu
if exist "%INSTALL_DIR%\TTS\install_tts.bat" (
    call "%INSTALL_DIR%\TTS\install_tts.bat"
) else (
    echo.
    echo [INFO] TTS installer is not present:
    echo "%INSTALL_DIR%\TTS\install_tts.bat"
    pause
)
goto :main_menu

:audio_enhancement_menu
if exist "%INSTALL_DIR%\AudioEnhancement\install_audio_enhancement.bat" (
    call "%INSTALL_DIR%\AudioEnhancement\install_audio_enhancement.bat"
) else (
    echo.
    echo [ERROR] Audio Enhancement installer not found:
    echo "%INSTALL_DIR%\AudioEnhancement\install_audio_enhancement.bat"
    pause
)
goto :main_menu

:status_menu
cls
echo ============================================================
echo Installation Status
echo ============================================================
echo.

call :status "WhisperX ASR + Alignment + pyannote Diarization" "%STATE_DIR%\whisperx.ok"
call :status "MOSS-Transcribe-Diarize ASR + Diarization" "%STATE_DIR%\moss.ok"
call :status "Granite Speech 4.1 2B Plus" "%STATE_DIR%\granite_speech_4_1_2b_plus.ok"
call :status "CrisperWhisper 2.0 Large" "%STATE_DIR%\crisperwhisper_2_0.ok"
call :status "Parakeet TDT 0.6B v3" "%STATE_DIR%\parakeet.ok"
call :status "NVIDIA Canary-1B-v2 ASR" "%STATE_DIR%\canary_1b_v2.ok"
call :status "Cohere Transcribe 2 ASR + native timestamps + forced alignment" "%STATE_DIR%\cohere_transcribe_2.ok"
call :status "NVIDIA Canary-1B-v2 timestamp support (NeMo)" "%STATE_DIR%\canary_1b_v2_alignment.ok"
call :status "VibeVoice-ASR 8B" "%STATE_DIR%\vibevoice.ok"
call :status "Omnilingual ASR - WSL2" "%STATE_DIR%\omnilingual_wsl.ok"
call :status "GLiNER NER" "%STATE_DIR%\ner_gliner_multi_2_1.ok"
call :status "Stable-TS Alignment" "%STATE_DIR%\stable_ts.ok"
call :status "Number Normalizer core (Stanza + number engines)" "%STATE_DIR%\number_normalizer.ok"
call :status "Number Normalizer Polish Morfeusz 2" "%STATE_DIR%\number_normalizer_morfeusz.ok"
call :status "Number Normalizer Stanza models" "%STATE_DIR%\number_normalizer_stanza_models.ok"
call :status "Optional German UralicNLP / HFST" "%STATE_DIR%\number_normalizer_uralic.ok"

echo.
echo Audio Enhancement:
call :status "NVIDIA RE-USE shared Windows PyTorch environment" "%STATE_DIR%\audio_enhancement_re_use.ok"
call :status "AudioSRONNX LAVASR" "%STATE_DIR%\audio_enhancement_lavasr.ok"
call :status "SaruLab Sidon v0.1 (GGUF)" "%STATE_DIR%\audio_enhancement_sidon.ok"
call :status "MossFormer2 SR 48K (ONNX)" "%STATE_DIR%\audio_enhancement_mossformer2_sr.ok"

echo.
echo Speech Extractor models:
if not exist "%INSTALL_DIR%\SpeechExtractor\speech_registry.txt" goto :status_no_speech_registry
for /f "usebackq eol=# tokens=1-4 delims=|" %%A in ("%INSTALL_DIR%\SpeechExtractor\speech_registry.txt") do call :status "%%B" "%STATE_DIR%\%%D"
goto :status_speech_registry_done
:status_no_speech_registry
echo   [INFO] Speech extractor registry not found.
:status_speech_registry_done

echo.
echo TTS environments:
if not exist "%TTS_REGISTRY%" goto :status_no_tts_registry
for /f "usebackq eol=# tokens=1-5 delims=|" %%A in ("%TTS_REGISTRY%") do call :status_env "%%B" "%%C"
goto :status_tts_registry_done
:status_no_tts_registry
echo   [INFO] TTS registry not found.
:status_tts_registry_done

echo.
echo Shared tool environments:
for %%D in (
    venv_whisperx
    venv_moss
    venv_parakeet
    venv_canary_1b_v2
    venv_vibevoice
    venv_gliner_multi_2_1
    venv_stable_ts
    venv_crisperwhisper_2_0
    venv_granite_speech_4_1_2b_plus
    venv_cohere_transcribe_2
    venv_number_normalizer
) do call :show_found_env "%%D"

echo.
echo Speech extractor environments:
if not exist "%INSTALL_DIR%\SpeechExtractor\speech_registry.txt" goto :status_no_speech_env_registry
for /f "usebackq eol=# tokens=1-4 delims=|" %%A in ("%INSTALL_DIR%\SpeechExtractor\speech_registry.txt") do call :show_found_env "%%C"
goto :status_speech_env_registry_done
:status_no_speech_env_registry
echo   [INFO] Speech extractor registry not found.
:status_speech_env_registry_done

echo.
pause
goto :main_menu

:status
if exist "%~2" goto :status_found
echo([MISSING] %~1
exit /b 0
:status_found
echo([OK] %~1
exit /b 0

:status_env
if exist "%APP_ROOT%\venvs\%~2\Scripts\python.exe" goto :status_env_found
echo([MISSING] %~1 (%~2)
exit /b 0
:status_env_found
echo([OK] %~1 (%~2)
exit /b 0

:show_found_env
if exist "%APP_ROOT%\venvs\%~1\Scripts\python.exe" goto :show_found_env_found
exit /b 0
:show_found_env_found
echo([FOUND] %~1
exit /b 0

:launch_app
if exist "%APP_ROOT%\start.bat" (
    call "%APP_ROOT%\start.bat"
) else (
    echo [ERROR] Application launcher not found:
    echo "%APP_ROOT%\start.bat"
    pause
)
goto :main_menu

:exit
endlocal
exit /b 0
