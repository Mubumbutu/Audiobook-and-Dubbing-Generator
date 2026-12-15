@echo off
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
if not defined APP_ROOT set "APP_ROOT=%~dp0..\..\"
set "VENV_NAME=venv_cohere_transcribe_2"
set "VENV_DIR=%APP_ROOT%\venvs\%VENV_NAME%"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"
set "CONSTRAINTS=%TEMP%\cohere_transcribe_2_constraints.txt"
set "STATE_DIR=%APP_ROOT%\state"
set "MARKER=%STATE_DIR%\cohere_transcribe_2.ok"
set "MODEL_REPO=CohereLabs/cohere-transcribe-2.0"
set "MODEL_DIR=%APP_ROOT%\models\cohere_transcribe_2"
set "VENV_MODE=%~1"

echo ============================================================
echo Cohere Transcribe 2 - ASR and Forced Alignment
echo ============================================================
echo.
echo Capabilities: multilingual ASR, word timestamps and forced alignment
echo Languages: Arabic, Chinese, Dutch, English, French, German, Greek, Italian,
echo             Japanese, Korean, Polish, Portuguese, Spanish and Vietnamese
echo License: Apache 2.0
echo Model download: approximately 4.32 GB
echo.

call "%~dp0..\_common.bat" find_python
if errorlevel 1 (
    echo [ERROR] Python 3.12 or 3.13 is required.
    pause
    exit /b 1
)
echo [OK] Python !PYVER! (!PY_CMD!)
echo.

echo Detecting NVIDIA GPU...
call "%~dp0..\_common.bat" detect_torch
echo [OK] GPU: !GPU_NAME!
echo [OK] CUDA: !CUDA_VER!
echo [OK] PyTorch index: !TORCH_INDEX!
echo.

call "%~dp0..\_common.bat" prepare_venv "%VENV_DIR%" "%VENV_PY%" "Cohere Transcribe 2" "!VENV_MODE!"
if errorlevel 2 goto :cancel
if errorlevel 1 (
    echo [ERROR] Could not prepare the Cohere Transcribe 2 environment.
    pause
    exit /b 1
)
if not exist "%STATE_DIR%" mkdir "%STATE_DIR%"
if exist "%MARKER%" del /q "%MARKER%"

echo.
echo [1/6] Upgrading pip, setuptools and wheel...
"%VENV_PY%" -m pip install --upgrade pip setuptools wheel
if errorlevel 1 (echo [ERROR] pip upgrade failed.& pause& exit /b 1)

echo.
echo [2/6] Installing PyTorch and torchaudio...
"%VENV_PY%" -m pip install torch torchaudio --index-url !TORCH_INDEX!
if errorlevel 1 (echo [ERROR] PyTorch installation failed.& pause& exit /b 1)
"%VENV_PY%" -m pip freeze | findstr /b /i /c:"torch==" /c:"torchaudio==" > "%CONSTRAINTS%"
type "%CONSTRAINTS%"

echo.
echo [3/6] Installing Transformers and audio dependencies...
"%VENV_PY%" -m pip install -r "%~dp0cohere_transcribe_2_requirements.txt" -c "%CONSTRAINTS%"
if errorlevel 1 (echo [ERROR] Cohere dependencies installation failed.& pause& exit /b 1)

echo.
echo [4/6] Verifying Transformers runtime...
"%VENV_PY%" -c "import torch, torchaudio, transformers; from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq; from packaging.version import Version; assert Version(transformers.__version__) >= Version('5.27.0'); print('[OK] torch',torch.__version__,'| torchaudio',torchaudio.__version__,'| transformers',transformers.__version__); print('[OK] Cohere AutoProcessor and AutoModelForSpeechSeq2Seq')"
if errorlevel 1 (echo [ERROR] Cohere Transformers runtime verification failed.& pause& exit /b 1)
"%VENV_PY%" -m pip check
if errorlevel 1 (echo [ERROR] pip check found dependency conflicts.& pause& exit /b 1)

echo.
echo [5/6] Downloading %MODEL_REPO%...
if not exist "%MODEL_DIR%" mkdir "%MODEL_DIR%"
set "MODEL_REPO=%MODEL_REPO%"
set "MODEL_DIR=%MODEL_DIR%"
"%VENV_PY%" -c "import os; from huggingface_hub import snapshot_download; p=snapshot_download(repo_id=os.environ['MODEL_REPO'], local_dir=os.environ['MODEL_DIR']); print('[OK] Model files:',p)"
if errorlevel 1 (echo [ERROR] Model download failed. Re-run this installer to resume.& pause& exit /b 1)
if not exist "%MODEL_DIR%\config.json" (echo [ERROR] Model download incomplete: config.json missing.& pause& exit /b 1)
if not exist "%MODEL_DIR%\model.safetensors" (echo [ERROR] Model download incomplete: model.safetensors missing.& pause& exit /b 1)

echo.
echo [6/6] Writing installation marker...
type nul > "%MARKER%"
echo [OK] Installation marker written.
echo.
echo ============================================================
echo Cohere Transcribe 2 is ready.
echo Venv: %VENV_DIR%
echo Model: %MODEL_DIR%
echo ASR, native timestamps and forced alignment share this environment.
echo ============================================================
echo.
pause
endlocal
exit /b 0

:cancel
echo Installation cancelled.
endlocal
exit /b 0
