@echo off
setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul
title MossFormer2 SR 48K ONNX Installer

for %%I in ("%~dp0..\..") do set "APP_ROOT=%%~fI"
set "VENV_DIR=%APP_ROOT%\venvs\venv_audio_mossformer2_sr"
set "MODEL_DIR=%APP_ROOT%\models\audio_enhancement\mossformer2-sr-48k-onnx"
set "STATE_DIR=%APP_ROOT%\state"
set "MODEL_URL=https://huggingface.co/mhavo/mossformer2-sr-48k-onnx/resolve/main/mossformer2_sr_48k.onnx?download=true"
set "MODEL_SHA=3cadce4321f86072119940328b70bdef5402f87a8e392e25ba10b82ec9be5f63"
set "GPU_FOUND=0"
set "PY_LAUNCHER="
del "%STATE_DIR%\audio_enhancement_mossformer2_sr.ok" >nul 2>&1

:banner
cls
echo ============================================================
echo MossFormer2 SR 48K - ONNX Windows Installer
echo Automatic NVIDIA CUDA / CPU selection
echo ============================================================
echo.

:python_check
py -3.12 --version >nul 2>&1
if not errorlevel 1 set "PY_LAUNCHER=py -3.12"
if not defined PY_LAUNCHER (
    py -3.11 --version >nul 2>&1
    if not errorlevel 1 set "PY_LAUNCHER=py -3.11"
)
if not defined PY_LAUNCHER (
    echo [ERROR] Python 3.11 or 3.12 is required.
    echo Install Python and enable the Windows py launcher.
    pause
    exit /b 1
)
for /f "tokens=2" %%V in ('%PY_LAUNCHER% --version 2^>^&1') do set "PY_VERSION=%%V"
echo Selected Python: !PY_VERSION!
echo.

:venv_setup
echo [1/4] Creating the MossFormer2 virtual environment...
if exist "%VENV_DIR%" rmdir /s /q "%VENV_DIR%"
%PY_LAUNCHER% -m venv "%VENV_DIR%"
if errorlevel 1 goto :venv_error
if not exist "%VENV_DIR%\Scripts\python.exe" goto :venv_error
set "PYTHON=%VENV_DIR%\Scripts\python.exe"
"%PYTHON%" -m pip install --upgrade pip setuptools wheel
if errorlevel 1 goto :install_error
"%PYTHON%" -m pip install "numpy==1.26.4" "scipy==1.15.3" "soundfile==0.13.1" "librosa==0.10.2.post1"
if errorlevel 1 goto :install_error
echo [OK] Audio preprocessing dependencies installed.
echo.

:gpu_detect
echo [2/4] Selecting ONNX Runtime provider...
nvidia-smi >nul 2>&1
if not errorlevel 1 (
    set "GPU_FOUND=1"
    echo [INFO] NVIDIA GPU detected. Installing ONNX Runtime CUDA 12.8 / cuDNN 9.
    "%PYTHON%" -m pip install "onnxruntime-gpu[cuda,cudnn]==1.26.0"
    if errorlevel 1 (
        echo [WARNING] CUDA ONNX Runtime installation failed. Installing CPU Runtime.
        "%PYTHON%" -m pip uninstall -y onnxruntime-gpu onnxruntime >nul 2>&1
        "%PYTHON%" -m pip install "onnxruntime==1.26.0"
        if errorlevel 1 goto :install_error
        set "GPU_FOUND=0"
    )
) else (
    echo [INFO] No NVIDIA GPU detected. Installing ONNX Runtime CPU.
    "%PYTHON%" -m pip install "onnxruntime==1.26.0"
    if errorlevel 1 goto :install_error
)
echo.

:model_download
echo [3/4] Downloading MossFormer2 SR 48K ONNX weights...
if not exist "%MODEL_DIR%" mkdir "%MODEL_DIR%"
if not exist "%MODEL_DIR%\mossformer2_sr_48k.onnx" (
    curl.exe -L --fail --retry 3 --progress-bar -o "%MODEL_DIR%\mossformer2_sr_48k.onnx" "%MODEL_URL%"
    if errorlevel 1 goto :model_error
)

:model_verify
echo [4/4] Checking the downloaded model file...
"%PYTHON%" -c "import hashlib,sys; p=r'%MODEL_DIR%\mossformer2_sr_48k.onnx'; h=hashlib.sha256(); f=open(p,'rb'); [h.update(b) for b in iter(lambda:f.read(1048576),b'')]; d=h.hexdigest(); print('SHA256:',d); sys.exit(0 if d.lower()=='%MODEL_SHA%' else 1)"
if errorlevel 1 (
    echo [ERROR] MossFormer2 ONNX checksum mismatch.
    del "%MODEL_DIR%\mossformer2_sr_48k.onnx" >nul 2>&1
    goto :failed
)
if not exist "%STATE_DIR%" mkdir "%STATE_DIR%"
>"%STATE_DIR%\audio_enhancement_mossformer2_sr.ok" echo Installed

echo.
echo ============================================================
echo MossFormer2 SR 48K installation complete.
echo.
echo Python      : !PY_VERSION!
if "!GPU_FOUND!"=="1" (
    echo Acceleration: NVIDIA CUDA with CPU fallback
) else (
    echo Acceleration: CPU
)
echo Environment : %VENV_DIR%
echo Model       : %MODEL_DIR%\mossformer2_sr_48k.onnx
echo ============================================================
echo.
pause
exit /b 0

:venv_error
echo [ERROR] Could not create the MossFormer2 virtual environment.
goto :failed

:install_error
echo [ERROR] Could not install MossFormer2 dependencies.
goto :failed

:model_error
echo [ERROR] Could not download the MossFormer2 ONNX model.
goto :failed

:failed
echo.
echo MossFormer2 installation failed.
pause
exit /b 1
