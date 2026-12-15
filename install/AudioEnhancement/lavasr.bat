@echo off
setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul
for %%I in ("%~dp0..\..") do set "APP_ROOT=%%~fI"
set "VENV_DIR=%APP_ROOT%\venvs\venv_audio_lavasr"
set "PYTHON=%VENV_DIR%\Scripts\python.exe"
set "MODEL_DIR=%APP_ROOT%\models\audio_enhancement\audiosronnx-lavasr"
set "STATE_DIR=%APP_ROOT%\state"
set "HF_HOME=%APP_ROOT%\models\hf_cache"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
set "GPU_FOUND=0"
set "GPU_MODE=0"

if not exist "%STATE_DIR%" mkdir "%STATE_DIR%"
if not exist "%MODEL_DIR%" mkdir "%MODEL_DIR%"
if not exist "%HF_HOME%" mkdir "%HF_HOME%"
if exist "%APP_ROOT%\logs\audio_enhancement\lavasr_install.log" del "%APP_ROOT%\logs\audio_enhancement\lavasr_install.log" >nul 2>&1
del "%STATE_DIR%\audio_enhancement_lavasr.ok" >nul 2>&1

cls
echo ============================================================
echo AudioSRONNX - LAVASR Windows Installer
echo Automatic NVIDIA CUDA / CPU selection
echo ============================================================
echo.

set "PY_LAUNCH="
set "PY_MINOR="
py -3.12 --version >nul 2>&1
if not errorlevel 1 (
    set "PY_LAUNCH=py -3.12"
    set "PY_MINOR=12"
)
if not defined PY_LAUNCH (
    py -3.11 --version >nul 2>&1
    if not errorlevel 1 (
        set "PY_LAUNCH=py -3.11"
        set "PY_MINOR=11"
    )
)
if not defined PY_LAUNCH (
    echo [ERROR] Python 3.11 or 3.12 is required. Install one and enable the py launcher.
    goto :failed
)
for /f "tokens=2" %%V in ('!PY_LAUNCH! --version 2^>^&1') do set "SELECTED_PYTHON=%%V"
echo Selected Python: !SELECTED_PYTHON!
echo.

nvidia-smi -L >nul 2>&1
if not errorlevel 1 set "GPU_FOUND=1"
if "!GPU_FOUND!"=="1" (
    echo [INFO] NVIDIA GPU detected. Installing NVIDIA ONNX Runtime with automatic CPU fallback.
) else (
    echo [INFO] NVIDIA GPU not detected. Installing ONNX Runtime for CPU.
)
echo.

if exist "%PYTHON%" (
    "%PYTHON%" -c "import sys; raise SystemExit(0 if sys.version_info[:2] in ((3, 11), (3, 12)) else 1)" >nul 2>&1
    if errorlevel 1 rmdir /s /q "%VENV_DIR%"
)
if not exist "%PYTHON%" (
    if exist "%VENV_DIR%" rmdir /s /q "%VENV_DIR%"
    echo [1/4] Creating LAVASR virtual environment...
    call :create_venv
    if errorlevel 1 goto :venv_failed
) else (
    echo [1/4] Reusing existing LAVASR virtual environment...
)
if not exist "%PYTHON%" goto :venv_failed
for /f "tokens=2" %%V in ('"%PYTHON%" --version 2^>^&1') do set "SELECTED_PYTHON=%%V"
echo [OK] Virtual environment uses Python !SELECTED_PYTHON!.

"%PYTHON%" -m pip install --upgrade pip setuptools wheel
if errorlevel 1 goto :failed

echo.
echo [2/4] Installing AudioSRONNX dependencies...
"%PYTHON%" -m pip install "numpy>=1.24" "scipy>=1.10" "soundfile>=0.12" "huggingface-hub>=0.20"
if errorlevel 1 goto :failed
echo.
echo [3/4] Installing AudioSRONNX API release 0.9.0a2...
"%PYTHON%" -m pip uninstall -y audiosronnx
if errorlevel 1 goto :failed
"%PYTHON%" -m pip install --no-deps --pre --upgrade --force-reinstall "audiosronnx==0.9.0a2"
if errorlevel 1 goto :failed

"%PYTHON%" -m pip uninstall -y onnxruntime onnxruntime-gpu
if "!GPU_FOUND!"=="1" goto :install_gpu

goto :install_cpu

:install_gpu
echo.
echo [4/4] Installing NVIDIA ONNX Runtime with CUDA and cuDNN runtime libraries...
"%PYTHON%" -m pip install "onnxruntime-gpu[cuda,cudnn]>=1.21"
if errorlevel 1 goto :gpu_fallback
set "GPU_MODE=1"
goto :runtime_ready

:gpu_fallback
echo [WARNING] NVIDIA ONNX Runtime installation failed. Falling back to CPU.
"%PYTHON%" -m pip uninstall -y onnxruntime onnxruntime-gpu
"%PYTHON%" -m pip install "onnxruntime>=1.17"
if errorlevel 1 goto :failed
set "GPU_MODE=0"
goto :runtime_ready

:install_cpu
echo.
echo [4/4] Installing ONNX Runtime CPU...
"%PYTHON%" -m pip install "onnxruntime>=1.17"
if errorlevel 1 goto :failed
set "GPU_MODE=0"

:runtime_ready
echo.
echo [INFO] Verifying AudioSRONNX API compatibility...
"%PYTHON%" -c "import audiosronnx; from audiosronnx import load_denoise, load_sr; print('AudioSRONNX:', getattr(audiosronnx, '__version__', 'unknown')); print('load_denoise/load_sr: OK')"
if errorlevel 1 (
    echo [ERROR] The installed AudioSRONNX package does not expose the required API.
    echo         Expected audiosronnx 0.9.0a2 with load_denoise and load_sr.
    goto :failed
)

>"%STATE_DIR%\audio_enhancement_lavasr.ok" echo installed

echo.
echo ============================================================
echo AudioSRONNX LAVASR installation complete.
echo Python     : !SELECTED_PYTHON!
if "!GPU_MODE!"=="1" (
    echo Acceleration: NVIDIA CUDA preferred, automatic CPU fallback
) else (
    echo Acceleration: CPU
)
echo Environment: %VENV_DIR%
echo Model cache : %MODEL_DIR%
echo HF model    : TigreGotico/audiosronnx-lavasr
echo ============================================================
echo.
echo Model files will be downloaded automatically when LAVASR is used for the first time.
if not defined TTS_NOPAUSE pause
exit /b 0

:create_venv
!PY_LAUNCH! -m venv "%VENV_DIR%"
if not errorlevel 1 exit /b 0
if not "!PY_MINOR!"=="12" exit /b 1
py -3.11 --version >nul 2>&1
if errorlevel 1 exit /b 1
echo [INFO] Python 3.12 could not create the environment. Trying Python 3.11...
if exist "%VENV_DIR%" rmdir /s /q "%VENV_DIR%"
set "PY_LAUNCH=py -3.11"
set "PY_MINOR=11"
!PY_LAUNCH! -m venv "%VENV_DIR%"
exit /b !errorlevel!

:venv_failed
echo [ERROR] Could not create the LAVASR virtual environment.
goto :failed

:failed
echo.
echo [ERROR] LAVASR installation failed. Review the error messages above.
if not defined TTS_NOPAUSE pause
exit /b 1
