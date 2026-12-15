@echo off
setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul
for %%I in ("%~dp0..\..") do set "APP_ROOT=%%~fI"
set "VENV_DIR=%APP_ROOT%\venvs\venv_audio_re_use"
set "PYTHON=%VENV_DIR%\Scripts\python.exe"
set "FIX_DIR=%APP_ROOT%\fix"
set "SHIM_FILE=%FIX_DIR%\mamba_ssm_shim.py"
set "MODEL_ROOT=%APP_ROOT%\models\audio_enhancement"
set "MODEL_DIR_RT=%MODEL_ROOT%\Real-time_RE-USE"
set "MODEL_DIR_NEMOTRON=%MODEL_ROOT%\NVIDIA-NemotronLabs-RE-USE"
set "HF_HOME=%APP_ROOT%\models\hf_cache"
set "TORCH_HOME=%APP_ROOT%\models\torch_cache"
set "STATE_DIR=%APP_ROOT%\state"
set "TORCH_INDEX="
set "TORCH_VARIANT="

cd /d "%APP_ROOT%" || exit /b 1

echo.
echo ============================================================
echo NVIDIA RE-USE - Shared Windows PyTorch Environment
echo ============================================================
echo.

py -3 --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python 3 was not found. Install Python 3.10 or newer and enable the py launcher.
    pause
    exit /b 1
)
for /f "tokens=2 delims= " %%v in ('py -3 --version 2^>^&1') do set "PY_VER=%%v"
for /f "tokens=1,2 delims=." %%a in ("!PY_VER!") do (
    set "PY_MAJOR=%%a"
    set "PY_MINOR=%%b"
)
if !PY_MAJOR! LSS 3 (
    echo [ERROR] Python 3.10 or newer is required. Found !PY_VER!.
    pause
    exit /b 1
)
if !PY_MINOR! LSS 10 (
    echo [ERROR] Python 3.10 or newer is required. Found !PY_VER!.
    pause
    exit /b 1
)
if !PY_MINOR! GTR 12 echo [WARNING] Python !PY_VER! is newer than the tested 3.10-3.12 range. Continuing.

if not exist "%SHIM_FILE%" (
    echo [ERROR] Pure-PyTorch Mamba shim is missing:
    echo "%SHIM_FILE%"
    pause
    exit /b 1
)

if not exist "%APP_ROOT%\venvs" mkdir "%APP_ROOT%\venvs"
if not exist "%MODEL_ROOT%" mkdir "%MODEL_ROOT%"
if not exist "%HF_HOME%" mkdir "%HF_HOME%"
if not exist "%TORCH_HOME%" mkdir "%TORCH_HOME%"
if not exist "%STATE_DIR%" mkdir "%STATE_DIR%"

nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo [ERROR] No NVIDIA GPU was detected. These models require CUDA.
    pause
    exit /b 1
)
nvidia-smi --query-gpu=driver_version --format=csv,noheader > "%TEMP%\audio_re_use_driver.txt" 2>nul
for /f "usebackq tokens=1 delims=." %%a in ("%TEMP%\audio_re_use_driver.txt") do (
    set "DRIVER_MAJOR=%%a"
    goto :driver_detected
)
:driver_detected
del "%TEMP%\audio_re_use_driver.txt" >nul 2>&1
if not defined DRIVER_MAJOR (
    echo [ERROR] Could not determine the NVIDIA driver version.
    pause
    exit /b 1
)

if !DRIVER_MAJOR! GEQ 550 (
    set "TORCH_INDEX=https://download.pytorch.org/whl/cu124"
    set "TORCH_VARIANT=CUDA 12.4"
    goto :torch_selected
)
if !DRIVER_MAJOR! GEQ 525 (
    set "TORCH_INDEX=https://download.pytorch.org/whl/cu121"
    set "TORCH_VARIANT=CUDA 12.1"
    goto :torch_selected
)
if !DRIVER_MAJOR! GEQ 450 (
    set "TORCH_INDEX=https://download.pytorch.org/whl/cu118"
    set "TORCH_VARIANT=CUDA 11.8"
    goto :torch_selected
)

echo [ERROR] NVIDIA driver !DRIVER_MAJOR! is too old. Update the driver; version 450 or newer is required.
pause
exit /b 1

:torch_selected
echo [OK] NVIDIA GPU detected. Driver major version: !DRIVER_MAJOR!
echo [INFO] Selected PyTorch CUDA variant: !TORCH_VARIANT!

if not exist "%PYTHON%" (
    echo [1/7] Creating shared Python environment...
    py -3 -m venv "%VENV_DIR%"
    if errorlevel 1 goto :failed
) else (
    echo [1/7] Reusing existing shared Python environment...
)
if not exist "%PYTHON%" goto :failed

set "PIP_DISABLE_PIP_VERSION_CHECK=1"
echo.
echo [2/7] Updating pip and build tools...
"%PYTHON%" -m pip install --upgrade pip setuptools wheel packaging ninja
if errorlevel 1 goto :failed

echo.
echo [3/7] Installing CUDA-enabled PyTorch...
"%PYTHON%" -m pip install torch torchaudio --index-url !TORCH_INDEX!
if errorlevel 1 goto :failed

echo.
echo [4/7] Installing model dependencies...
"%PYTHON%" -m pip install numpy scipy soundfile librosa einops "safetensors>=0.4.3" "huggingface_hub>=0.26" transformers pyyaml omegaconf rotary-embedding-torch tensorboard tqdm
if errorlevel 1 goto :failed

echo.
echo [5/7] Installing the pure-PyTorch Mamba compatibility shim...
set "SHIM_DIR=%VENV_DIR%\Lib\site-packages\mamba_ssm"
if not exist "%SHIM_DIR%" mkdir "%SHIM_DIR%"
copy /Y "%SHIM_FILE%" "%SHIM_DIR%\__init__.py" >nul
if errorlevel 1 goto :failed

"%PYTHON%" -c "import torch; from mamba_ssm import Mamba; model=Mamba(d_model=32, d_state=16, d_conv=4, expand=2).to('cuda'); out=model(torch.randn(1, 16, 32, device='cuda')); print('Mamba shim:', tuple(out.shape)); print('Torch:', torch.__version__); print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
if errorlevel 1 goto :failed

echo.
echo [6/7] Downloading both NVIDIA model repositories...
"%PYTHON%" -c "import os; from huggingface_hub import snapshot_download; snapshot_download(repo_id='nvidia/Real-time_RE-USE', local_dir=os.environ['MODEL_DIR_RT'])"
if errorlevel 1 goto :failed
"%PYTHON%" -c "import os; from huggingface_hub import snapshot_download; snapshot_download(repo_id='nvidia/NVIDIA-NemotronLabs-RE-USE', local_dir=os.environ['MODEL_DIR_NEMOTRON'])"
if errorlevel 1 goto :failed

echo.
echo [7/7] Verifying PyTorch, Mamba and model files...
"%PYTHON%" -c "import torch, torchaudio, soundfile, librosa, safetensors, huggingface_hub; from mamba_ssm import Mamba; print('Torch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('PyTorch audio:', torchaudio.__version__)"
if errorlevel 1 goto :failed
if not exist "%MODEL_DIR_RT%\config.json" (
    echo [ERROR] Real-time RE-USE config.json is missing.
    goto :failed
)
if not exist "%MODEL_DIR_RT%\model.safetensors" (
    echo [ERROR] Real-time RE-USE model.safetensors is missing.
    goto :failed
)
if not exist "%MODEL_DIR_NEMOTRON%\config.json" (
    echo [ERROR] NemotronLabs RE-USE config.json is missing.
    goto :failed
)
if not exist "%MODEL_DIR_NEMOTRON%\model.safetensors" (
    echo [ERROR] NemotronLabs RE-USE model.safetensors is missing.
    goto :failed
)

>"%STATE_DIR%\audio_enhancement_re_use.ok" echo installed

echo.
echo ============================================================
echo NVIDIA RE-USE installation complete!
echo.
echo PyTorch variant : !TORCH_VARIANT!
echo Shared venv     : %VENV_DIR%
echo Model files     : %MODEL_ROOT%
echo.
echo Both NVIDIA models use the same native Windows environment.
echo No WSL2 or Linux environment is used by Audio Enhancement.
echo.
echo Note: NVIDIA currently documents Linux as the supported OS for NemotronLabs RE-USE.
echo This Windows setup uses the included pure-PyTorch Mamba compatibility shim.
echo ============================================================
echo.
if not defined TTS_NOPAUSE pause
exit /b 0

:failed
echo.
echo [ERROR] NVIDIA RE-USE installation failed.
echo Check the NVIDIA driver, CUDA PyTorch selection, Python version, disk space and the error above.
if not defined TTS_NOPAUSE pause
exit /b 1
