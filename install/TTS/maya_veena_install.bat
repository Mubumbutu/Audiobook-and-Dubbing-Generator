@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set "VENV_NAME=venv_maya_veena"
if not defined APP_ROOT set "APP_ROOT=%~dp0..\..\"
set "VENV_DIR=%APP_ROOT%\venvs\%VENV_NAME%"
if not defined TTS_CLEAN (
    set "TTS_CLEAN=0"
    if exist "%VENV_DIR%" (
        echo.
        echo Existing environment found: %VENV_DIR%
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

set "VENV_PY=%VENV_DIR%\Scripts\python.exe"
echo ============================================================
echo Maya-1 + Veena TTS - Installation
echo ============================================================
echo.
py -3 --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH.
    echo Download Python 3.10+ from https://www.python.org/downloads/
    echo Remember to check "Add Python to PATH"!
    if not defined TTS_NOPAUSE pause & exit /b 1
)
for /f "tokens=2 delims= " %%V in ('py -3 --version 2^>^&1') do set PYVER=%%V
for /f "tokens=1,2 delims=." %%A in ("!PYVER!") do (
    set PY_MAJOR=%%A
    set PY_MINOR=%%B
)
if !PY_MAJOR! LSS 3 (
    echo [ERROR] Python 3.10+ is required. Found: !PYVER!
    if not defined TTS_NOPAUSE pause & exit /b 1
)
if !PY_MAJOR! EQU 3 if !PY_MINOR! LSS 10 (
    echo [ERROR] Python 3.10+ is required. Found: !PYVER!
    if not defined TTS_NOPAUSE pause & exit /b 1
)
echo [OK] Python !PYVER!
echo.
echo Detecting NVIDIA GPU...
set TORCH_INDEX=https://download.pytorch.org/whl/cpu
set GPU_FOUND=0
set CUDA_VER=0.0
set CUDA_MAJOR=0
set CUDA_MINOR=0
set GPU_NAME=no GPU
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
set TORCH_INDEX=
if !CUDA_MAJOR! GEQ 13 set TORCH_INDEX=https://download.pytorch.org/whl/cu128
if !CUDA_MAJOR! EQU 12 (
    if !CUDA_MINOR! GEQ 6 set TORCH_INDEX=https://download.pytorch.org/whl/cu126
    if !CUDA_MINOR! GEQ 8 set TORCH_INDEX=https://download.pytorch.org/whl/cu128
)
if not defined TORCH_INDEX (
    echo [WARNING] The NVIDIA driver supports CUDA !CUDA_VER! only. PyTorch 2.8.0 needs CUDA 12.6 or newer.
    echo [WARNING] Update the NVIDIA driver for GPU support. Installing CPU-only PyTorch.
    set TORCH_INDEX=https://download.pytorch.org/whl/cpu
    set GPU_FOUND=0
)
echo [OK] Selected Wheel Index: !TORCH_INDEX!
goto :start_install
:no_gpu
echo [INFO] No NVIDIA GPU found - installing CPU-only PyTorch.
:start_install
echo.
echo [1/10] Removing old venv (clean start)...
if exist "%VENV_DIR%" (
    if /i "!TTS_CLEAN!"=="1" rmdir /s /q "%VENV_DIR%"
    if /i "!TTS_CLEAN!"=="1" echo [OK] Old venv removed.
    if /i not "!TTS_CLEAN!"=="1" echo [OK] Existing venv kept for repair.
) else (
    echo [OK] No old venv found
)
echo.
echo [2/10] Creating new venv (%VENV_DIR%)...
py -3 -m venv "%VENV_DIR%"
if errorlevel 1 ( echo [ERROR] Failed to create venv. & if not defined TTS_NOPAUSE pause & exit /b 1 )
echo [OK] venv created
echo.
echo [3/10] Upgrading pip, setuptools, wheel...
"%VENV_PY%" -m pip install --upgrade pip setuptools wheel --quiet
if errorlevel 1 ( echo [ERROR] pip upgrade failed. & if not defined TTS_NOPAUSE pause & exit /b 1 )
echo [OK] pip upgraded
echo.
echo [4/10] Installing requirements from maya_veena_requirements.txt (torch dependency will be overwritten in step 6)...
if not exist "%~dp0maya_veena_requirements.txt" (
    echo [ERROR] maya_veena_requirements.txt not found: %~dp0maya_veena_requirements.txt
    if not defined TTS_NOPAUSE pause & exit /b 1
)
"%VENV_PY%" -m pip install -r "%~dp0maya_veena_requirements.txt" --quiet
if errorlevel 1 ( echo [ERROR] Requirements installation failed. & if not defined TTS_NOPAUSE pause & exit /b 1 )
echo [OK] Requirements installed
echo.
echo [5/10] Installing bitsandbytes (4-bit quantization for Veena)...
if "!GPU_FOUND!"=="0" goto :bnb_skip
"%VENV_PY%" -m pip install bitsandbytes --quiet
if errorlevel 1 (
    echo [WARNING] bitsandbytes failed - Veena will load without 4-bit quantization.
) else (
    echo [OK] bitsandbytes installed
)
goto :bnb_done
:bnb_skip
echo [INFO] bitsandbytes skipped - no usable NVIDIA GPU.
:bnb_done
echo.
echo [6/10] Force-installing correct PyTorch + torchaudio (!TORCH_INDEX!)...
"%VENV_PY%" -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url !TORCH_INDEX! --force-reinstall --quiet
if errorlevel 1 ( echo [ERROR] PyTorch installation failed. & if not defined TTS_NOPAUSE pause & exit /b 1 )
echo [OK] PyTorch installed
echo.
echo [7/10] Removing incompatible torchcodec (pulled in by torchaudio)...
"%VENV_PY%" -m pip uninstall torchcodec -y --quiet 2>nul
echo [OK] torchcodec removed
echo.
echo [8/10] Verifying PyTorch...
"%VENV_PY%" -c "import torch; print('[OK] torch', torch.__version__)"
if errorlevel 1 ( echo [ERROR] PyTorch verification failed. & if not defined TTS_NOPAUSE pause & exit /b 1 )
if !GPU_FOUND! EQU 1 (
    "%VENV_PY%" -c "import torch; print('[OK] CUDA available:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"
)
echo.
echo [9/10] Verifying transformers and SNAC...
"%VENV_PY%" -c "import transformers; from transformers import AutoModelForCausalLM, AutoTokenizer; print('[OK] transformers', transformers.__version__)"
if errorlevel 1 ( echo [ERROR] transformers verification failed. & if not defined TTS_NOPAUSE pause & exit /b 1 )
"%VENV_PY%" -c "from snac import SNAC; print('[OK] snac import OK')"
if errorlevel 1 ( echo [ERROR] snac verification failed. & if not defined TTS_NOPAUSE pause & exit /b 1 )
"%VENV_PY%" -c "import bitsandbytes; print('[OK] bitsandbytes', bitsandbytes.__version__)" 2>nul || echo [INFO] bitsandbytes not available - Veena will run without 4-bit quantization
echo.
echo [10/10] Final torchcodec check...
"%VENV_PY%" -c "import torchcodec" 2>nul && (
    echo [WARNING] torchcodec still present - run manually:
    echo           venvs\%VENV_NAME%\Scripts\pip uninstall torchcodec -y
) || echo [OK] torchcodec not present
echo.
echo ============================================================
echo Maya-1 and Veena are ready to use.
echo GPU: !GPU_NAME!
echo CUDA: !CUDA_VER!
echo Venv: %VENV_DIR%
echo Models and the SNAC decoder are downloaded with the
echo "Download model" button in the application.
echo Transcription and speaker diarization use the shared WhisperX environment (install.bat, option [21]).
echo Vocal separation uses the shared Demucs environment (install.bat, option [22]).
echo Run start.bat to launch the application.
echo ============================================================
echo.
if not defined TTS_NOPAUSE pause
