@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
if not defined APP_ROOT set "APP_ROOT=%~dp0..\..\"
set "VENV_NAME=venv_parakeet"
set "VENV_DIR=%APP_ROOT%\venvs\%VENV_NAME%"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"
set "CONSTRAINTS=%TEMP%\parakeet_constraints.txt"
set "STATE_DIR=%APP_ROOT%\state"
set "MARKER=%STATE_DIR%\parakeet.ok"
set "PARAKEET_REPO=nvidia/parakeet-tdt-0.6b-v3"
set "PARAKEET_DIR=%APP_ROOT%\models\parakeet_tdt_0_6b_v3"
set "TRANSFORMERS_SRC=https://github.com/huggingface/transformers/archive/refs/heads/main.zip"
set "VENV_MODE=%~1"

echo ============================================================
echo Parakeet TDT 0.6B v3 - Installation
echo ============================================================
echo.

call "%~dp0..\_common.bat" find_python
if errorlevel 1 (
    echo [ERROR] Python 3.12 or 3.13 is required for Parakeet TDT.
    echo Download Python 3.12 from https://www.python.org/downloads/
    echo Remember to check "Add Python to PATH"!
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

call "%~dp0..\_common.bat" prepare_venv "%VENV_DIR%" "%VENV_PY%" "Parakeet TDT 0.6B v3" "!VENV_MODE!"
if errorlevel 2 goto :cancel
if errorlevel 1 (
    echo [ERROR] Could not prepare the Parakeet environment.
    pause
    exit /b 1
)
if not exist "%STATE_DIR%" mkdir "%STATE_DIR%"
if exist "%MARKER%" del /q "%MARKER%"

echo.
echo [1/6] Upgrading pip, setuptools and wheel...
"%VENV_PY%" -m pip install --upgrade pip setuptools wheel --quiet
if errorlevel 1 (
    echo [ERROR] pip upgrade failed.
    pause
    exit /b 1
)
echo [OK] pip upgraded

echo.
echo [2/6] Installing PyTorch (!TORCH_INDEX!, may take several minutes)...
"%VENV_PY%" -m pip install torch torchaudio --index-url !TORCH_INDEX!
if errorlevel 1 (
    echo [ERROR] PyTorch installation failed.
    pause
    exit /b 1
)
"%VENV_PY%" -m pip freeze | findstr /b /i /c:"torch==" /c:"torchaudio==" > "%CONSTRAINTS%"
type "%CONSTRAINTS%"
echo [OK] PyTorch installed

echo.
echo [3/6] Installing Transformers, Hugging Face Hub and Accelerate...
"%VENV_PY%" -m pip install --upgrade transformers huggingface_hub accelerate -c "%CONSTRAINTS%"
if errorlevel 1 (
    echo [ERROR] Transformers, Hugging Face Hub or Accelerate installation failed.
    pause
    exit /b 1
)
"%VENV_PY%" -c "from transformers import AutoModelForTDT, AutoProcessor; import accelerate; print('[OK] AutoModelForTDT and Accelerate are available')" >nul 2>&1
if errorlevel 1 (
    echo [INFO] The released Transformers package has no Parakeet TDT support yet. Installing Transformers from source...
    "%VENV_PY%" -m pip install "%TRANSFORMERS_SRC%" -c "%CONSTRAINTS%"
    if errorlevel 1 (
        echo [ERROR] Transformers installation from source failed.
        pause
        exit /b 1
    )
)
echo [OK] Transformers and Accelerate installed

echo.
echo [4/6] Installing audio libraries...
"%VENV_PY%" -m pip install soundfile scipy numpy -c "%CONSTRAINTS%" --quiet
if errorlevel 1 (
    echo [ERROR] Audio libraries installation failed.
    pause
    exit /b 1
)
echo [OK] soundfile, scipy and numpy installed

echo.
echo [5/6] Verifying installation...
"%VENV_PY%" -c "import torch; print('[OK] torch', torch.__version__, '| CUDA:', torch.cuda.is_available())"
if errorlevel 1 (
    echo [ERROR] PyTorch verification failed.
    pause
    exit /b 1
)
"%VENV_PY%" -c "import accelerate; print('[OK] accelerate', accelerate.__version__)"
if errorlevel 1 (
    echo [ERROR] Accelerate verification failed.
    pause
    exit /b 1
)
"%VENV_PY%" -c "import torch, transformers; from transformers import AutoModelForTDT, AutoProcessor; print('[OK] transformers', transformers.__version__, '- AutoModelForTDT available')"
if errorlevel 1 (
    echo [ERROR] AutoModelForTDT import failed.
    pause
    exit /b 1
)
"%VENV_PY%" -c "import soundfile, scipy; print('[OK] soundfile and scipy')"
if errorlevel 1 (
    echo [ERROR] Audio library verification failed.
    pause
    exit /b 1
)
"%VENV_PY%" -m pip check
if errorlevel 1 echo [WARNING] pip check reported dependency problems.

echo.
echo [6/6] Downloading model %PARAKEET_REPO% (approximately 2.5 GB)...
if not exist "%PARAKEET_DIR%" mkdir "%PARAKEET_DIR%"
"%VENV_PY%" -c "import os; from huggingface_hub import snapshot_download; p = snapshot_download(repo_id=os.environ['PARAKEET_REPO'], local_dir=os.environ['PARAKEET_DIR'], ignore_patterns=['*.nemo', '*.gguf']); print('[OK] Model files:', p)"
if errorlevel 1 (
    echo [ERROR] Model download failed. Re-run this installer to resume.
    pause
    exit /b 1
)
if not exist "%PARAKEET_DIR%\config.json" (
    echo [ERROR] Model download incomplete: config.json is missing.
    pause
    exit /b 1
)
dir /b "%PARAKEET_DIR%\*.safetensors" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Model download incomplete: no safetensors weights found.
    pause
    exit /b 1
)

type nul > "%MARKER%"
echo [OK] Installation marker written

echo.
echo ============================================================
echo Parakeet TDT 0.6B v3 is ready to use.
echo GPU: !GPU_NAME!
echo CUDA: !CUDA_VER!
echo Venv: %VENV_DIR%
echo Model: %PARAKEET_DIR%
echo Language detection is automatic.
echo ============================================================
echo.
pause
endlocal
exit /b 0

:cancel
echo Installation cancelled.
endlocal
exit /b 0
