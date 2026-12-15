@echo off
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"

for %%I in ("%~dp0..\..") do set "APP_ROOT=%%~fI"
set "VENV_DIR=%APP_ROOT%\venvs\venv_dbs_tiger_dnr"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"
set "MODEL_DIR=%APP_ROOT%\models\speech_extractors\DBS-TIGER-DnR"
set "HF_HOME=%APP_ROOT%\models\hf_cache"
set "TORCH_HOME=%APP_ROOT%\models\torch_cache"
set "STATE_DIR=%APP_ROOT%\state"
set "MARKER=%STATE_DIR%\speech_dbs_tiger_dnr.ok"
set "MODEL_REPO=JusperLee/DBS-TIGER-DnR"
set "DBS_COMMIT=ff526463a58ee0278e7bd05c4b8bce112b743e34"
set "DBS_URL=https://github.com/JusperLee/Dynamic-Band-Splitting/archive/%DBS_COMMIT%.zip"
set "PY_VERSION="
set "GPU_FOUND=0"
set "GPU_MODEL="
set "GPU_NAME=No NVIDIA GPU"
set "CUDA_VER=0.0"
set "CUDA_MAJOR=0"
set "CUDA_MINOR=0"
set "CUDA_NUM=0"
set "USE_CUDA=0"
set "TORCH_INDEX=https://download.pytorch.org/whl/cpu"

echo ============================================================
echo DBS-TIGER-DnR speech extractor - Installation
echo ============================================================
echo Application: %APP_ROOT%
echo Environment: %VENV_DIR%
echo Model folder: %MODEL_DIR%
echo.

for %%V in (3.12 3.11 3.13) do (
    if not defined PY_VERSION (
        py -%%V --version >nul 2>&1
        if not errorlevel 1 set "PY_VERSION=%%V"
    )
)

if not defined PY_VERSION (
    echo [ERROR] Python 3.11, 3.12 or 3.13 was not found via the Windows py launcher.
    echo DBS-TIGER-DnR requires Python 3.11 or newer.
    echo Install 64-bit Python 3.12 from https://www.python.org/downloads/windows/
    echo During setup, enable the Python Launcher option.
    pause
    endlocal
    exit /b 1
)

echo [OK] Found Python %PY_VERSION%
py -%PY_VERSION% -c "import struct,sys; sys.exit(0 if struct.calcsize('P') == 8 else 1)" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] 64-bit Python is required. PyTorch does not support 32-bit Python.
    pause
    endlocal
    exit /b 1
)

where nvidia-smi >nul 2>&1
if not errorlevel 1 (
    set "GPU_FOUND=1"
    for /f "delims=" %%G in ('nvidia-smi -L 2^>nul') do if not defined GPU_MODEL set "GPU_MODEL=%%G"
    if defined GPU_MODEL set "GPU_NAME=!GPU_MODEL!"

    rem Read "CUDA Version : x.y" from nvidia-smi -q (no findstr / PowerShell: both break under chcp 65001 / caret escaping)
    for /f "tokens=1,* delims=:" %%A in ('nvidia-smi -q 2^>nul') do (
        for /f "tokens=1,2" %%X in ("%%A") do (
            if /i "%%X"=="CUDA" if /i "%%Y"=="Version" (
                for /f "tokens=1" %%Z in ("%%B") do set "CUDA_VER=%%Z"
            )
        )
    )

    if "!CUDA_VER!"=="0.0" (
        echo [WARNING] Could not read the CUDA version from nvidia-smi.
        echo [WARNING] Trying the CUDA 12.6 build; the installer falls back to CPU if CUDA does not initialize.
        set "CUDA_NUM=1206"
    ) else (
        for /f "tokens=1,2 delims=." %%A in ("!CUDA_VER!") do (
            set "CUDA_MAJOR=%%A"
            if not "%%B"=="" set "CUDA_MINOR=%%B"
        )
        set /a CUDA_NUM=CUDA_MAJOR*100+CUDA_MINOR >nul 2>&1
    )

    if !CUDA_NUM! GEQ 1300 (
        set "TORCH_INDEX=https://download.pytorch.org/whl/cu130"
        set "USE_CUDA=1"
    ) else if !CUDA_NUM! GEQ 1208 (
        set "TORCH_INDEX=https://download.pytorch.org/whl/cu128"
        set "USE_CUDA=1"
    ) else if !CUDA_NUM! GEQ 1206 (
        set "TORCH_INDEX=https://download.pytorch.org/whl/cu126"
        set "USE_CUDA=1"
    ) else if !CUDA_NUM! GEQ 1204 (
        set "TORCH_INDEX=https://download.pytorch.org/whl/cu124"
        set "USE_CUDA=1"
    ) else if !CUDA_NUM! GEQ 1201 (
        set "TORCH_INDEX=https://download.pytorch.org/whl/cu121"
        set "USE_CUDA=1"
    ) else if !CUDA_NUM! GEQ 1108 (
        set "TORCH_INDEX=https://download.pytorch.org/whl/cu118"
        set "USE_CUDA=1"
    )
)

echo.
if "!GPU_FOUND!"=="1" (
    echo [INFO] NVIDIA GPU: !GPU_NAME!
    echo [INFO] Driver CUDA compatibility: !CUDA_VER!
) else (
    echo [INFO] No NVIDIA GPU detected. The CPU build of PyTorch will be used.
)
if "!USE_CUDA!"=="1" (
    echo [OK] Selected PyTorch wheel index: !TORCH_INDEX!
) else (
    set "TORCH_INDEX=https://download.pytorch.org/whl/cpu"
    if "!GPU_FOUND!"=="1" (
        echo [WARNING] Could not confirm a compatible CUDA driver version. Selecting CPU PyTorch.
    ) else (
        echo [INFO] Selected CPU-only PyTorch.
    )
)

if not exist "%APP_ROOT%\venvs" mkdir "%APP_ROOT%\venvs"
if not exist "%MODEL_DIR%" mkdir "%MODEL_DIR%"
if not exist "%HF_HOME%" mkdir "%HF_HOME%"
if not exist "%TORCH_HOME%" mkdir "%TORCH_HOME%"
if not exist "%STATE_DIR%" mkdir "%STATE_DIR%"
if exist "%MARKER%" del /q "%MARKER%"

if not exist "%VENV_PY%" (
    if exist "%VENV_DIR%" (
        echo [ERROR] The existing DBS-TIGER-DnR venv folder is incomplete:
        echo "%VENV_DIR%"
        echo Delete only this folder and run the installer again.
        pause
        endlocal
        exit /b 1
    )
    echo.
    echo [1/8] Creating the DBS-TIGER-DnR virtual environment...
    py -%PY_VERSION% -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo [ERROR] Could not create the virtual environment.
        pause
        endlocal
        exit /b 1
    )
) else (
    echo.
    echo [1/8] Reusing existing DBS-TIGER-DnR virtual environment.
)

"%VENV_PY%" -c "import sys; sys.exit(0 if sys.version_info[:2] >= (3,11) else 1)" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] The existing DBS-TIGER-DnR environment uses Python older than 3.11.
    echo Delete only this folder and run the installer again:
    echo "%VENV_DIR%"
    pause
    endlocal
    exit /b 1
)

echo.
echo [2/8] Upgrading pip, setuptools and wheel...
"%VENV_PY%" -m pip install --upgrade pip setuptools wheel
if errorlevel 1 (
    echo [ERROR] pip upgrade failed. Check your internet connection and try again.
    pause
    endlocal
    exit /b 1
)

set "NEED_TORCH=1"
"%VENV_PY%" -c "import torch,sys; v=tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2]); ok=v>=(2,2); ok=ok and (torch.version.cuda is not None if %USE_CUDA% == 1 else True); sys.exit(0 if ok else 1)" >nul 2>&1
if not errorlevel 1 set "NEED_TORCH=0"

if "!NEED_TORCH!"=="1" (
    echo.
    echo [3/8] Installing PyTorch...
    echo Wheel index: !TORCH_INDEX!
    "%VENV_PY%" -m pip uninstall -y torch torchaudio >nul 2>&1
    "%VENV_PY%" -m pip install torch --index-url "!TORCH_INDEX!"
    if errorlevel 1 (
        if "!USE_CUDA!"=="1" (
            echo [WARNING] CUDA wheel installation failed. Retrying with CPU-only PyTorch...
            "%VENV_PY%" -m pip uninstall -y torch torchaudio >nul 2>&1
            set "USE_CUDA=0"
            set "TORCH_INDEX=https://download.pytorch.org/whl/cpu"
            "%VENV_PY%" -m pip install torch --index-url "!TORCH_INDEX!"
            if errorlevel 1 (
                echo [ERROR] PyTorch installation failed, including the CPU fallback.
                pause
                endlocal
                exit /b 1
            )
        ) else (
            echo [ERROR] PyTorch installation failed. Check your internet connection.
            pause
            endlocal
            exit /b 1
        )
    )
) else (
    echo.
    echo [3/8] A suitable PyTorch build is already installed.
)

if "!USE_CUDA!"=="1" (
    "%VENV_PY%" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" >nul 2>&1
    if errorlevel 1 (
        echo [WARNING] PyTorch could not initialize CUDA. Switching this environment to CPU PyTorch.
        "%VENV_PY%" -m pip uninstall -y torch torchaudio >nul 2>&1
        set "USE_CUDA=0"
        set "TORCH_INDEX=https://download.pytorch.org/whl/cpu"
        "%VENV_PY%" -m pip install torch --index-url "!TORCH_INDEX!"
        if errorlevel 1 (
            echo [ERROR] CPU fallback installation failed.
            pause
            endlocal
            exit /b 1
        )
    )
)

echo.
echo [4/8] Installing NumPy, SciPy, SoundFile, einops, safetensors, huggingface_hub and rotary-embedding-torch...
"%VENV_PY%" -m pip install numpy scipy soundfile einops safetensors "huggingface_hub>=0.23" rotary-embedding-torch
if errorlevel 1 (
    echo [ERROR] Dependency installation failed.
    pause
    endlocal
    exit /b 1
)

echo.
echo [5/8] Installing the DBS package from GitHub (pinned commit %DBS_COMMIT%)...
"%VENV_PY%" -m pip install --no-deps "%DBS_URL%"
if errorlevel 1 (
    echo [ERROR] DBS package installation failed. Check your internet connection and access to github.com.
    pause
    endlocal
    exit /b 1
)

echo.
echo [6/8] Downloading the DBS-TIGER-DnR model from Hugging Face (~25 MB)...
"%VENV_PY%" -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='%MODEL_REPO%', local_dir=r'%MODEL_DIR%')"
if errorlevel 1 (
    echo [ERROR] Model download failed. Check your internet connection and access to huggingface.co.
    pause
    endlocal
    exit /b 1
)
if not exist "%MODEL_DIR%\config.json" (
    echo [ERROR] config.json was not downloaded into:
    echo "%MODEL_DIR%"
    pause
    endlocal
    exit /b 1
)
if not exist "%MODEL_DIR%\model.safetensors" (
    echo [ERROR] model.safetensors was not downloaded into:
    echo "%MODEL_DIR%"
    pause
    endlocal
    exit /b 1
)

echo.
echo [7/8] Verifying PyTorch, DBS and the model...
"%VENV_PY%" -c "import torch,soundfile,scipy,einops,safetensors; from dbs.engine import separate; from dbs.models import DBSTIGER; m=DBSTIGER.from_pretrained(r'%MODEL_DIR%').eval(); x=torch.randn(1,1,88200)*0.1; y=separate(m,x,{'mode':'chunked','chunk_seconds':6.0,'hop_seconds':3.0},sample_rate=44100); assert tuple(y.shape)==(1,3,88200), tuple(y.shape); print('[OK] DBS-TIGER-DnR forward pass passed'); print('[OK] PyTorch', torch.__version__); print('[OK] CUDA available:', torch.cuda.is_available())"
if errorlevel 1 (
    echo [ERROR] Verification failed. The installation is not marked as complete.
    pause
    endlocal
    exit /b 1
)

"%VENV_PY%" -m pip check
if errorlevel 1 (
    echo [ERROR] pip check found dependency conflicts. Installation is not marked as complete.
    pause
    endlocal
    exit /b 1
)

echo.
echo [8/8] Finalizing installation...
type nul > "%MARKER%"
type nul > "%VENV_DIR%\.speech_dbs_tiger_dnr_ok"

echo.
echo ============================================================
echo DBS-TIGER-DnR is installed and ready.
echo ============================================================
echo Environment: %VENV_DIR%
echo Model folder: %MODEL_DIR%
echo GPU: !GPU_NAME!
echo CUDA build selected: !USE_CUDA!
echo ============================================================
pause
endlocal
exit /b 0
