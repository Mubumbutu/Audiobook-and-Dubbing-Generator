@echo off
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"
chcp 65001 >nul
set "APP_ROOT=%~dp0..\.."
set "VENV_DIR=%APP_ROOT%\venvs\venv_canary_1b_v2"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"
set "STATE_DIR=%APP_ROOT%\state"
set "MARKER=%STATE_DIR%\canary_1b_v2.ok"
set "ALIGN_MARKER=%STATE_DIR%\canary_1b_v2_alignment.ok"
set "MODEL_DIR=%APP_ROOT%\models\canary_1b_v2"
if exist "%MARKER%" del /q "%MARKER%"
if exist "%ALIGN_MARKER%" del /q "%ALIGN_MARKER%"
echo ============================================================
echo NVIDIA Canary-1B-v2 (ASR + timestamp alignment)
echo ============================================================
if not exist "%VENV_PY%" (
  set "PY_CMD="
  for %%V in (3.12 3.11 3.10) do (
    if not defined PY_CMD (
      py -%%V --version >nul 2>&1
      if not errorlevel 1 set "PY_CMD=py -%%V"
    )
  )
  if not defined PY_CMD (echo [ERROR] Python 3.10, 3.11 or 3.12 is required.& pause & exit /b 1)
  !PY_CMD! -m venv "%VENV_DIR%"
  if errorlevel 1 (echo [ERROR] Could not create Canary venv.& pause & exit /b 1)
)
"%VENV_PY%" -m pip install --upgrade pip setuptools wheel
if errorlevel 1 (echo [ERROR] pip update failed.& pause & exit /b 1)
"%VENV_PY%" -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
if errorlevel 1 (
  echo [WARNING] CUDA PyTorch installation failed. Trying CPU-only wheels.
  "%VENV_PY%" -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
  if errorlevel 1 (echo [ERROR] PyTorch installation failed.& pause & exit /b 1)
)
"%VENV_PY%" -m pip install git+https://github.com/huggingface/transformers accelerate huggingface_hub soundfile scipy librosa safetensors sentencepiece
if errorlevel 1 (echo [ERROR] Canary Transformers dependencies failed.& pause & exit /b 1)
"%VENV_PY%" -c "from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq; import torch; print('Canary Transformers runtime OK; torch',torch.__version__)"
if errorlevel 1 (echo [ERROR] Transformers Canary runtime is unavailable.& pause & exit /b 1)
if not exist "%STATE_DIR%" mkdir "%STATE_DIR%"
type nul > "%MARKER%"
echo [OK] Canary ASR runtime installed.
echo.
echo Attempting optional NeMo support for timestamp inference (this may not be supported on every Windows/Python combination)...
"%VENV_PY%" -m pip install "nemo_toolkit[asr]"
if not errorlevel 1 (
  "%VENV_PY%" -c "from nemo.collections.asr.models import ASRModel; print('NeMo ASR import OK')"
  if not errorlevel 1 type nul > "%ALIGN_MARKER%"
)
if not exist "%ALIGN_MARKER%" (
  echo [WARNING] NeMo did not install or import in this Windows environment.
  echo Canary ASR is ready, but Canary timestamp alignment will remain unavailable until NeMo ASR works in this venv.
)
if not exist "%MODEL_DIR%" mkdir "%MODEL_DIR%"
"%VENV_PY%" -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='nvidia/canary-1b-v2', local_dir=r'%MODEL_DIR%', ignore_patterns=['*.nemo','*.msgpack','*.h5'])"
if errorlevel 1 (echo [WARNING] Model pre-download failed. You can use Download model in the ASR panel later.)
echo ============================================================
echo Canary installer finished.
echo ASR marker: %MARKER%
echo Alignment marker: %ALIGN_MARKER%
echo Model folder: %MODEL_DIR%
echo Canary-1B-v2 is licensed under CC-BY-4.0.
echo ============================================================
pause
endlocal
