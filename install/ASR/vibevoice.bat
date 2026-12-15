@echo off
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
if not defined APP_ROOT set "APP_ROOT=%~dp0..\..\"
set "VENV_NAME=venv_vibevoice"
set "VENV_DIR=%APP_ROOT%\venvs\%VENV_NAME%"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"
set "CONSTRAINTS=%TEMP%\vibevoice_constraints.txt"
set "STATE_DIR=%APP_ROOT%\state"
set "MARKER=%STATE_DIR%\vibevoice.ok"
set "MODEL_REPO=microsoft/VibeVoice-ASR-HF"
set "MODEL_DIR=%APP_ROOT%\models\vibevoice_asr_hf"
set "MODE=both"
set "VENV_MODE="

:parse_args
if "%~1"=="" goto :args_done
if /i "%~1"=="--mode" (
    set "MODE=%~2"
    shift
    shift
    goto :parse_args
)
if /i "%~1"=="clean" (
    set "VENV_MODE=clean"
    shift
    goto :parse_args
)
if /i "%~1"=="keep" (
    set "VENV_MODE=keep"
    shift
    goto :parse_args
)
echo [ERROR] Unknown argument: %~1
exit /b 2

:args_done
if /i not "%MODE%"=="asr" if /i not "%MODE%"=="diarize" if /i not "%MODE%"=="both" (
    echo [ERROR] Invalid --mode "%MODE%". Use asr, diarize or both.
    exit /b 2
)

echo ============================================================
echo VibeVoice-ASR 8B - Installation ^(mode: %MODE%^)
echo ============================================================
echo.
echo The model download is approximately 16.7 GB.
echo A compatible NVIDIA GPU is strongly recommended.
echo CPU inference may require more than 32 GB of system RAM and can be very slow.
echo.

call "%~dp0..\_common.bat" find_python
if errorlevel 1 (
    echo [ERROR] Python 3.12 or 3.13 is required for VibeVoice-ASR.
    echo Install Python 3.12 or 3.13 and enable "Add Python to PATH".
    pause
    exit /b 1
)
echo [OK] Python !PYVER! (!PY_CMD!)
echo.

echo Detecting NVIDIA GPU...
call "%~dp0..\_common.bat" detect_torch
echo [OK] GPU: !GPU_NAME!
echo [OK] CUDA: !CUDA_VER!
echo [OK] Selected Wheel Index: !TORCH_INDEX!
echo.

call "%~dp0..\_common.bat" prepare_venv "%VENV_DIR%" "%VENV_PY%" "VibeVoice-ASR 8B" "!VENV_MODE!"
if errorlevel 2 goto :cancel
if errorlevel 1 (
    echo [ERROR] Could not prepare the VibeVoice environment.
    pause
    exit /b 1
)

if not exist "%STATE_DIR%" mkdir "%STATE_DIR%"
if exist "%MARKER%" del /q "%MARKER%"

echo.
echo [1/5] Upgrading pip, setuptools and wheel...
"%VENV_PY%" -m pip install --upgrade pip setuptools wheel
if errorlevel 1 (
    echo [ERROR] pip upgrade failed.
    pause
    exit /b 1
)

echo.
echo [2/5] Installing PyTorch and torchaudio...
"%VENV_PY%" -m pip install torch torchaudio --index-url !TORCH_INDEX!
if errorlevel 1 (
    echo [ERROR] PyTorch installation failed.
    pause
    exit /b 1
)
"%VENV_PY%" -m pip freeze | findstr /b /i /c:"torch==" /c:"torchaudio==" > "%CONSTRAINTS%"

echo.
echo [3/5] Installing Transformers and audio dependencies...
"%VENV_PY%" -m pip install "transformers>=5.3.0,<6" accelerate huggingface_hub soundfile scipy librosa safetensors -c "%CONSTRAINTS%"
if errorlevel 1 (
    echo [ERROR] Transformers or audio dependency installation failed.
    pause
    exit /b 1
)

echo.
echo [4/5] Verifying VibeVoice Transformers support...
"%VENV_PY%" -c "import torch, transformers, accelerate; from transformers import AutoProcessor, VibeVoiceAsrForConditionalGeneration; print('[OK] torch', torch.__version__); print('[OK] transformers', transformers.__version__); print('[OK] accelerate', accelerate.__version__)"
if errorlevel 1 (
    echo [ERROR] VibeVoice-ASR imports failed. Check the package installation log.
    pause
    exit /b 1
)
"%VENV_PY%" -m pip check
if errorlevel 1 (
    echo [ERROR] pip check reported dependency conflicts.
    pause
    exit /b 1
)

echo.
echo [5/5] Downloading model %MODEL_REPO% ^(~16.7 GB^)...
if not exist "%MODEL_DIR%" mkdir "%MODEL_DIR%"
set "VIBEVOICE_REPO=%MODEL_REPO%"
set "VIBEVOICE_MODEL_DIR=%MODEL_DIR%"
"%VENV_PY%" -c "import os; from huggingface_hub import snapshot_download; path = snapshot_download(repo_id=os.environ['VIBEVOICE_REPO'], local_dir=os.environ['VIBEVOICE_MODEL_DIR']); print('[OK] Model files:', path)"
if errorlevel 1 (
    echo [ERROR] Model download failed. Re-run this installer to resume.
    pause
    exit /b 1
)
if not exist "%MODEL_DIR%\config.json" (
    echo [ERROR] Model download incomplete: config.json missing.
    pause
    exit /b 1
)
if not exist "%MODEL_DIR%\model.safetensors.index.json" (
    echo [ERROR] Model download incomplete: model.safetensors.index.json missing.
    pause
    exit /b 1
)

type nul > "%MARKER%"
echo [OK] Installation marker written.
echo.
echo ============================================================
echo VibeVoice-ASR is ready to use.
echo Mode: %MODE%
echo GPU: !GPU_NAME!
echo CUDA: !CUDA_VER!
echo Venv: %VENV_DIR%
echo Model: %MODEL_DIR%
echo The environment and model are shared by ASR and diarization.
echo Run start.bat to launch the application.
echo ============================================================
echo.
pause
endlocal
exit /b 0

:cancel
echo Installation cancelled.
endlocal
exit /b 0
