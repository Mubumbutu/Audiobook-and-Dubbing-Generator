@echo off
setlocal enabledelayedexpansion

echo ============================================================
echo  Supertonic TTS - Installation
echo ============================================================

pushd "%~dp0..\.."
set "APP_ROOT=%CD%"
popd

set "VENV_NAME=venv_supertonic"
set "VENV_PATH=%APP_ROOT%\venvs\%VENV_NAME%"
if not defined TTS_CLEAN (
    set "TTS_CLEAN=0"
    if exist "%VENV_PATH%" (
        echo.
        echo Existing environment found: %VENV_PATH%
        echo   [1] Repair/update and keep the existing venv
        echo   [2] Clean reinstall this backend venv
        echo   [0] Cancel
        set "TTS_VENV_CHOICE="
        set /p "TTS_VENV_CHOICE=Choose [1/2/0]: "
        if "!TTS_VENV_CHOICE!"=="0" exit /b 2
        if "!TTS_VENV_CHOICE!"=="2" set "TTS_CLEAN=1"
        if not "!TTS_VENV_CHOICE!"=="1" if not "!TTS_VENV_CHOICE!"=="2" (echo [ERROR] Invalid choice.& exit /b 2)
    )
)

set "PYTHON=%VENV_PATH%\Scripts\python.exe"
set "PIP=%VENV_PATH%\Scripts\pip.exe"
set "INSTALL_DIR=%~dp0"

echo.
echo  App root : %APP_ROOT%
echo  Venv     : %VENV_PATH%
echo.

python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found. Install Python 3.10-3.12 and add to PATH.
    if not defined TTS_NOPAUSE pause & exit /b 1
)
for /f "tokens=*" %%i in ('python --version 2^>^&1') do echo [OK] %%i

git --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Git not found. Install Git and add to PATH.
    if not defined TTS_NOPAUSE pause & exit /b 1
)
for /f "tokens=*" %%i in ('git --version 2^>^&1') do echo [OK] %%i

echo.
echo Detecting NVIDIA GPU...
set "TORCH_INDEX=https://download.pytorch.org/whl/cpu"
set "GPU_NAME="
set "CUDA_VER="

for /f "skip=1 tokens=*" %%g in ('nvidia-smi --query-gpu^=name --format^=csv 2^>nul') do (
    if not defined GPU_NAME set "GPU_NAME=%%g"
)

if defined GPU_NAME (
    echo [OK] GPU: !GPU_NAME!
    for /f "tokens=4" %%v in ('nvidia-smi 2^>nul ^| findstr /C:"CUDA Version"') do set "CUDA_VER=%%v"
    if defined CUDA_VER (
        echo [OK] CUDA: !CUDA_VER!
        set "TORCH_INDEX=https://download.pytorch.org/whl/cu128"
        echo [OK] Selected wheel index: !TORCH_INDEX!
    ) else (
        echo [WARNING] Could not read CUDA version - defaulting to cu128 index
        set "TORCH_INDEX=https://download.pytorch.org/whl/cu128"
    )
) else (
    echo [WARNING] No NVIDIA GPU detected - installing CPU-only PyTorch
)

echo.
echo [1/11] Removing old venv (clean start)...
if exist "%VENV_PATH%" (
    if /i "!TTS_CLEAN!"=="1" rmdir /s /q "%VENV_PATH%"
    if /i "!TTS_CLEAN!"=="1" echo [OK] Old venv removed.
    if /i not "!TTS_CLEAN!"=="1" echo [OK] Existing venv kept for repair.
) else (
    echo [OK] No old venv found
)

echo.
echo [2/11] Creating venv: venvs\%VENV_NAME%
python -m venv "%VENV_PATH%"
if errorlevel 1 (
    echo [ERROR] Failed to create virtual environment
    if not defined TTS_NOPAUSE pause & exit /b 1
)
echo [OK] Venv created

echo.
echo [3/11] Upgrading pip, setuptools, wheel...
"%PYTHON%" -m pip install --upgrade pip setuptools wheel -q
if errorlevel 1 ( echo [WARNING] pip upgrade had warnings, continuing... )
echo [OK] pip upgraded

echo.
echo [4/11] Installing PyTorch + torchaudio with CUDA support...
echo        Index: !TORCH_INDEX!
echo        May take 3-8 minutes, downloads ~3.5 GB
"%PIP%" install torch torchaudio --index-url !TORCH_INDEX! -q
if errorlevel 1 (
    echo [ERROR] PyTorch installation failed
    if not defined TTS_NOPAUSE pause & exit /b 1
)
"%PYTHON%" -c "import torch; gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'; print(f'[VERIFY] PyTorch {torch.__version__} | CUDA: {torch.cuda.is_available()} | GPU: {gpu}')"
echo [OK] PyTorch installed

echo.
echo [5/11] Removing incompatible torchcodec (torchaudio side-dependency)...
"%PIP%" uninstall torchcodec -y >nul 2>&1
echo [OK] torchcodec removed

echo.
echo [6/11] Installing onnxruntime-gpu...
"%PIP%" install "onnxruntime-gpu>=1.19.0,<2.0" -q
if errorlevel 1 (
    echo [ERROR] onnxruntime-gpu installation failed
    if not defined TTS_NOPAUSE pause & exit /b 1
)
"%PYTHON%" -c "import onnxruntime as ort; p=ort.get_available_providers(); print(f'[VERIFY] onnxruntime {ort.__version__} | Providers: {p}')"

echo.
echo [7/11] Installing numpy...
"%PIP%" install "numpy>=2.0.0" -q
if errorlevel 1 (
    echo [ERROR] numpy installation failed
    if not defined TTS_NOPAUSE pause & exit /b 1
)
echo [OK] numpy installed

echo.
echo [8/11] Installing Supertonic TTS...
"%PIP%" install supertonic --no-deps -q
if errorlevel 1 (
    echo [ERROR] supertonic installation failed
    if not defined TTS_NOPAUSE pause & exit /b 1
)

"%PIP%" install ^
    "huggingface-hub>=0.10.0" ^
    "soundfile>=0.12.1" ^
    "librosa>=0.10.0" ^
    "PyYAML>=6.0" ^
    -q
if errorlevel 1 (
    echo [WARNING] Some supertonic dependencies had issues, check output above
)
echo [OK] Supertonic installed
echo [INFO] Models will be downloaded automatically on first run.

echo.
echo [9/11] Ensuring protobuf version ^>=5.0,^<7.0...
"%PIP%" install "protobuf>=5.0,<7.0" -q
echo [OK] protobuf

echo.
echo [10/11] Installing requirements from supertonic_requirements.txt...
if exist "%INSTALL_DIR%supertonic_requirements.txt" (
    "%PIP%" install -r "%INSTALL_DIR%supertonic_requirements.txt" -q
    echo [OK] Requirements processed
) else (
    echo [WARNING] supertonic_requirements.txt not found at %INSTALL_DIR%, skipping
)

"%PIP%" uninstall torchcodec -y >nul 2>&1

echo.
echo [11/11] Verifying installation...

"%PYTHON%" -c "import torch; print(f'  torch {torch.__version__} | CUDA: {torch.cuda.is_available()}')"
"%PYTHON%" -c "import onnxruntime as ort; cuda_ok='CUDAExecutionProvider' in ort.get_available_providers(); print(f'  onnxruntime {ort.__version__} | CUDA provider: {cuda_ok} | All: {ort.get_available_providers()}')"
"%PYTHON%" -c "import supertonic; print('  supertonic OK')"
"%PYTHON%" -c "import numpy as np; print(f'  numpy {np.__version__} OK')"
"%PYTHON%" -c "import soundfile; print('  soundfile OK')"
"%PYTHON%" -c "from PyQt6.QtWidgets import QApplication; print('  PyQt6 OK')"
"%PYTHON%" -c "import torchcodec" >nul 2>&1 && echo [WARNING] torchcodec still present || echo [OK] torchcodec not present

echo.
echo ============================================================
echo  Supertonic TTS installation complete
echo  GPU    : !GPU_NAME!
echo  CUDA   : !CUDA_VER!
echo  Venv   : venvs\%VENV_NAME%
echo  Transcription and speaker diarization use the shared WhisperX environment (install.bat, option [21]).
echo  Vocal separation uses the shared Demucs environment (install.bat, option [22]).
echo  Run start.bat to launch the application.
echo ============================================================
if not defined TTS_NOPAUSE pause
