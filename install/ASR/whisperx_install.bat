@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
if not defined APP_ROOT set "APP_ROOT=%~dp0..\..\"
set "VENV_NAME=venv_whisperx"
set "VENV_DIR=%APP_ROOT%\venvs\%VENV_NAME%"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"
set "CONSTRAINTS=%TEMP%\whisperx_constraints.txt"
set "STATE_DIR=%APP_ROOT%\state"
set "MARKER=%STATE_DIR%\whisperx.ok"
set "MODE=%~1"
set "TORCH_PIN=torch==2.8.0"
set "TORCHAUDIO_PIN=torchaudio==2.8.0"
set "WHISPERX_PIN=whisperx==3.7.8"
echo ============================================================
echo WhisperX (ASR + diarization) - Installation
echo ============================================================
echo.
rem NOTE: torch/torchaudio are pinned to 2.8.0 on purpose.
rem torchaudio 2.9+ removed torchaudio.AudioMetaData, which
rem pyannote.audio needs (import fails on newer versions).
rem whisperx is pinned to 3.7.8 on purpose. whisperx 3.7.0 - 3.7.7 use a beam-search
rem backtrack in forced alignment: the first word starts at 0.000 s and the last
rem word ends at the end of the file. whisperx 3.7.8+ restored the classic backtrack
rem (the same one as whisperx 3.3.1) and still supports silero VAD, ctranslate2 4.5+
rem and torch 2.8, so transcription and diarization keep their current stack.
rem whisperx 3.7.8 requires numpy 2.1+. numpy is capped below 2.3 and pandas below 3.
rem transformers is capped below 5 (whisperx 3.7.8 requires huggingface_hub below 1.0).
set "PY_CMD="
for %%V in (3.12 3.11 3.10) do (
    if not defined PY_CMD (
        py -%%V --version >nul 2>&1
        if not errorlevel 1 set "PY_CMD=py -%%V"
    )
)
if not defined PY_CMD (
    echo [ERROR] Python 3.10, 3.11 or 3.12 is required for whisperX and pyannote.audio.
    echo Download Python 3.12 from https://www.python.org/downloads/
    echo Remember to check "Add Python to PATH"!
    pause & exit /b 1
)
for /f "tokens=2 delims= " %%V in ('!PY_CMD! --version 2^>^&1') do set PYVER=%%V
echo [OK] Python !PYVER! (!PY_CMD!)
echo.
echo Detecting NVIDIA GPU...
set TORCH_INDEX=https://download.pytorch.org/whl/cpu
set GPU_FOUND=0
set CUDA_VER=0.0
set CUDA_MAJOR=0
set CUDA_MINOR=0
set GPU_NAME=no GPU
set TORCH_CUDA_OK=0
nvidia-smi >nul 2>&1
if errorlevel 1 goto :no_gpu
for /f "tokens=2,* delims=:" %%A in ('nvidia-smi -L 2^>nul') do (
    if "!GPU_NAME!"=="no GPU" (
        for /f "tokens=1 delims=(" %%N in ("%%A") do (
            set "GPU_NAME=%%N"
        )
        for /f "tokens=* delims= " %%T in ("!GPU_NAME!") do set "GPU_NAME=%%T"
    )
) 2>nul
for /f "tokens=*" %%L in ('nvidia-smi 2^>nul ^| findstr /i "CUDA Version"') do (
    for %%W in (%%L) do (
        echo %%W | findstr /r "^[0-9][0-9]*\.[0-9]" >nul 2>&1
        if not errorlevel 1 set CUDA_VER=%%W
    )
) 2>nul
set GPU_FOUND=1
echo [OK] GPU: !GPU_NAME!
echo [OK] CUDA: !CUDA_VER!
for /f "tokens=1,2 delims=." %%A in ("!CUDA_VER!") do (
    set CUDA_MAJOR=%%A
    set CUDA_MINOR=%%B
)
rem torch 2.8.0 ships only cu126 / cu128 / cu129 / cpu wheels.
if !CUDA_MAJOR! GEQ 13 (
    set TORCH_INDEX=https://download.pytorch.org/whl/cu129
    set TORCH_CUDA_OK=1
) else if !CUDA_MAJOR! EQU 12 (
    if !CUDA_MINOR! GEQ 9 (
        set TORCH_INDEX=https://download.pytorch.org/whl/cu129
        set TORCH_CUDA_OK=1
    ) else if !CUDA_MINOR! GEQ 8 (
        set TORCH_INDEX=https://download.pytorch.org/whl/cu128
        set TORCH_CUDA_OK=1
    ) else if !CUDA_MINOR! GEQ 6 (
        set TORCH_INDEX=https://download.pytorch.org/whl/cu126
        set TORCH_CUDA_OK=1
    )
)
if !TORCH_CUDA_OK! EQU 0 (
    echo [WARNING] Driver reports CUDA !CUDA_VER!, older than the CUDA 12.6+
    echo           needed by the pinned PyTorch 2.8.0 wheels.
    echo           Installing CPU-only PyTorch. Update your NVIDIA driver
    echo           and re-run this installer for GPU acceleration.
)
echo [OK] Selected Wheel Index: !TORCH_INDEX!
goto :start_install
:no_gpu
echo [INFO] No NVIDIA GPU found - installing CPU-only PyTorch. whisperX will run on CPU.
:start_install
echo.
call "%~dp0..\_common.bat" prepare_venv "%VENV_DIR%" "%VENV_PY%" "WhisperX ASR and Alignment" "!MODE!"
if errorlevel 2 goto :cancel
if errorlevel 1 ( echo [ERROR] Could not prepare the WhisperX environment. & pause & exit /b 1 )
if not exist "%STATE_DIR%" mkdir "%STATE_DIR%"
if exist "%MARKER%" del /q "%MARKER%"
if exist "%VENV_DIR%\.whisperx_ok" del /q "%VENV_DIR%\.whisperx_ok"
echo.
echo [1/9] Upgrading pip, setuptools, wheel...
"%VENV_PY%" -m pip install --upgrade pip setuptools wheel --quiet
if errorlevel 1 ( echo [ERROR] pip upgrade failed. & pause & exit /b 1 )
echo [OK] pip upgraded
echo.
echo [2/9] Installing PyTorch 2.8.0 + torchaudio 2.8.0 (!TORCH_INDEX!, may take several minutes)...
"%VENV_PY%" -m pip install %TORCH_PIN% %TORCHAUDIO_PIN% --index-url !TORCH_INDEX!
if errorlevel 1 ( echo [ERROR] PyTorch installation failed. & pause & exit /b 1 )
echo [OK] PyTorch installed
"%VENV_PY%" -m pip install "numpy>=2.1.0,<2.3" --quiet
if errorlevel 1 ( echo [ERROR] numpy installation failed. & pause & exit /b 1 )
"%VENV_PY%" -m pip freeze | findstr /b /i /c:"torch==" /c:"torchaudio==" /c:"numpy==" > "%CONSTRAINTS%"
type "%CONSTRAINTS%"
echo.
echo [3/9] Installing whisperX (pulls faster-whisper and pyannote.audio)...
"%VENV_PY%" -m pip install %WHISPERX_PIN% "pandas>=2.2.3,<3" "transformers>=4.48.0,<5" "huggingface_hub<1.0" -c "%CONSTRAINTS%"
if errorlevel 1 ( echo [ERROR] whisperX installation failed. & pause & exit /b 1 )
"%VENV_PY%" -c "import torch; import pyannote.audio" >nul 2>&1
if errorlevel 1 (
    echo [WARNING] pyannote.audio import failed after whisperX install. Reinstalling it...
    "%VENV_PY%" -m pip install "pyannote.audio>=3.3.2,<4.0.0" -c "%CONSTRAINTS%"
    if errorlevel 1 echo [WARNING] pyannote.audio failed - speaker diarization will not work.
)
echo [OK] whisperX installed
echo.
echo [4/9] Installing audio and phonemizer dependencies...
"%VENV_PY%" -m pip install soundfile scipy librosa phonemizer-fork espeakng-loader -c "%CONSTRAINTS%" --quiet
if errorlevel 1 (
    echo [ERROR] Audio and phonemizer libraries installation failed.
    pause & exit /b 1
)
echo [OK] soundfile, scipy, librosa, phonemizer-fork, espeakng-loader installed
echo.
echo [5/9] Checking torchcodec...
"%VENV_PY%" -c "import torchcodec" >nul 2>&1 && (
    echo [OK] torchcodec works - keeping it
) || (
    "%VENV_PY%" -m pip uninstall torchcodec -y --quiet >nul 2>&1
    echo [OK] torchcodec absent or broken - removed
)
echo.
echo [6/9] Downloading NLTK tokenizer data (used by whisperX alignment)...
"%VENV_PY%" -c "import nltk; ok = nltk.download('punkt') and nltk.download('punkt_tab'); raise SystemExit(0 if ok else 1)"
if errorlevel 1 (
    echo [WARNING] NLTK data download failed - alignment may try to download it later.
) else (
    echo [OK] NLTK data ready
)
echo.
echo [7/9] Creating model directories...
if not exist "%APP_ROOT%\models\whisperx_align" mkdir "%APP_ROOT%\models\whisperx_align"
if not exist "%APP_ROOT%\models\hf_cache" mkdir "%APP_ROOT%\models\hf_cache"
echo [OK] Directories ready
echo.
echo [8/9] Verifying installation...
"%VENV_PY%" -c "import torch, torchaudio, numpy; print('[OK] torch', torch.__version__, '| torchaudio', torchaudio.__version__, '| numpy', numpy.__version__); print('[OK] CUDA:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"
if errorlevel 1 ( echo [ERROR] PyTorch verification failed. & pause & exit /b 1 )
"%VENV_PY%" -c "import torch; import whisperx; print('[OK] whisperx')"
if errorlevel 1 ( echo [ERROR] whisperx import failed. & pause & exit /b 1 )
"%VENV_PY%" -c "import torch, inspect, sys; import importlib.metadata as m; import whisperx; import whisperx.alignment as a; v = m.version('whisperx'); ok = v == '3.7.8' and 't_start' in inspect.getsource(a.backtrack) and not hasattr(a, 'backtrack_beam'); print(('[OK] whisperx ' + v + ' - alignment uses the classic backtrack') if ok else ('[FAIL] whisperx ' + v + ' - unexpected alignment implementation')); sys.exit(0 if ok else 1)"
if errorlevel 1 ( echo [ERROR] whisperx alignment check failed - forced alignment would return wrong word boundaries. & pause & exit /b 1 )
"%VENV_PY%" -c "import torch; import faster_whisper; print('[OK] faster_whisper')"
if errorlevel 1 ( echo [ERROR] faster_whisper import failed. & pause & exit /b 1 )
"%VENV_PY%" -c "import torch; from pyannote.audio import Pipeline; print('[OK] pyannote.audio')"
if errorlevel 1 ( echo [ERROR] pyannote.audio import failed. & pause & exit /b 1 )
"%VENV_PY%" -m pip check
if errorlevel 1 ( echo [ERROR] pip check reported dependency problems. & pause & exit /b 1 )
"%VENV_PY%" -c "import torch, ctranslate2, sys; n = ctranslate2.get_cuda_device_count(); print('[OK] ctranslate2 CUDA devices:', n); sys.exit(0 if n > 0 else 3)"
set CT2_RC=!errorlevel!
if "!CT2_RC!"=="3" (
    if !GPU_FOUND! EQU 1 (
        echo [WARNING] ctranslate2 sees no CUDA devices although an NVIDIA GPU was detected.
        echo           Whisper will fall back to CPU. Make sure cuDNN 9 and cuBLAS are available.
        echo           torch is imported before whisperX in the app scripts, which is the correct order.
    ) else (
        echo [INFO] ctranslate2 runs on CPU only.
    )
) else if not "!CT2_RC!"=="0" (
    echo [WARNING] ctranslate2 check failed.
)
type nul > "%MARKER%"
type nul > "%VENV_DIR%\.whisperx_ok"
echo [OK] Installation marker written
echo.
echo ============================================================
echo WhisperX (ASR + diarization) is ready to use.
echo GPU: !GPU_NAME!
echo CUDA: !CUDA_VER!
echo Venv: %VENV_DIR%
echo PyTorch: 2.8.0 ^(pinned for pyannote.audio compatibility^)
echo whisperX: 3.7.8 ^(classic forced-alignment backtrack, silero VAD^)
echo This environment is shared by WhisperX ASR and WhisperX Alignment.
echo Whisper models are downloaded in the app with 'Download Whisper'.
echo Run start.bat to launch the application.
echo ============================================================
echo.
echo [NOTE] To use speaker diarization features:
echo 1. Accept terms at huggingface.co/pyannote/segmentation-3.0
echo 2. Accept terms at huggingface.co/pyannote/speaker-diarization-3.1
echo 3. Create a token at huggingface.co/settings/tokens (Classic, Read)
echo ============================================================
pause
endlocal
exit /b 0

:cancel
echo Installation cancelled.
endlocal
exit /b 0
