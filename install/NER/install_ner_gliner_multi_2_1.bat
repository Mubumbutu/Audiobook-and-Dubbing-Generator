@echo off
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

if not defined APP_ROOT set "APP_ROOT=%~dp0..\..\"
set "VENV_NAME=venv_gliner_multi_2_1"
set "VENV_DIR=%APP_ROOT%\venvs\%VENV_NAME%"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"
set "STATE_DIR=%APP_ROOT%\state"
set "MARKER=%STATE_DIR%\ner_gliner_multi_2_1.ok"
set "INSTALL_MODE=%~1"
set "MODELS_DIR=%APP_ROOT%\models\ner"
set "HF_CACHE=%MODELS_DIR%\hf_cache"
set "MODEL_REPO=urchade/gliner_multi-v2.1"
set "MODEL_DIR=%MODELS_DIR%\gliner_multi-v2.1"
set "CONSTRAINTS=%TEMP%\ner_gliner_constraints.txt"
set "TORCH_PIN=torch==2.8.0"
set "GLINER_PIN=gliner==0.2.30"
set "TORCH_INDEX=https://download.pytorch.org/whl/cpu"
set "HAS_NVIDIA=0"
set "WANT_GPU=0"
set "MODEL_DEVICE=cpu"
set "DEVICE_ARG="

REM Optional first argument: clean, keep, gpu, cuda or cpu.
if /i "%~1"=="gpu" set "DEVICE_ARG=GPU"
if /i "%~1"=="cuda" set "DEVICE_ARG=GPU"
if /i "%~1"=="cpu" set "DEVICE_ARG=CPU"
if defined DEVICE_ARG set "INSTALL_MODE="

REM Detect NVIDIA hardware. This does not install or load anything.
nvidia-smi -L >nul 2>&1
if not errorlevel 1 set "HAS_NVIDIA=1"

if defined DEVICE_ARG goto :apply_device_argument

:choose_device
echo.
echo Choose compute device for GLiNER:
echo.
echo   [G] GPU (NVIDIA CUDA)
echo   [C] CPU
if "!HAS_NVIDIA!"=="1" (
    set "DEVICE_DEFAULT=G"
    echo.
    echo [INFO] NVIDIA GPU detected. GPU is the default.
) else (
    set "DEVICE_DEFAULT=C"
    echo.
    echo [INFO] No NVIDIA GPU detected. CPU is the default.
)
echo.
set "DEVICE_CHOICE="
set /p "DEVICE_CHOICE=Select [G/C] (default !DEVICE_DEFAULT!): "
if not defined DEVICE_CHOICE set "DEVICE_CHOICE=!DEVICE_DEFAULT!"
if /i "!DEVICE_CHOICE!"=="G" goto :select_gpu
if /i "!DEVICE_CHOICE!"=="GPU" goto :select_gpu
if /i "!DEVICE_CHOICE!"=="C" goto :select_cpu
if /i "!DEVICE_CHOICE!"=="CPU" goto :select_cpu
echo [ERROR] Enter G for GPU or C for CPU.
goto :choose_device

:apply_device_argument
if /i "!DEVICE_ARG!"=="GPU" goto :select_gpu
if /i "!DEVICE_ARG!"=="CPU" goto :select_cpu

:select_gpu
if not "!HAS_NVIDIA!"=="1" (
    echo.
    echo [ERROR] GPU was selected, but an NVIDIA GPU/driver was not detected.
    echo Install or update the NVIDIA driver, or rerun and choose CPU.
    goto :device_error
)
set "WANT_GPU=1"
set "MODEL_DEVICE=cuda"
goto :device_selected

:select_cpu
set "WANT_GPU=0"
set "MODEL_DEVICE=cpu"
set "TORCH_INDEX=https://download.pytorch.org/whl/cpu"
goto :device_selected

:device_selected
echo.
echo ============================================================
echo GLiNER multilingual v2.1 - NER environment
echo ============================================================
echo.
if "!WANT_GPU!"=="1" (
    echo Compute device: GPU ^(NVIDIA CUDA^)
) else (
    echo Compute device: CPU
)
echo Environment: %VENV_DIR%
echo Model: %MODEL_REPO%
echo.

call "%~dp0..\_common.bat" find_python
if errorlevel 1 (
    echo [ERROR] Python 3.10, 3.11 or 3.12 is required.
    pause
    exit /b 1
)
echo [OK] Python !PYVER!

REM PyTorch 2.8.0 has cu126, cu128 and cu129 wheels.
REM The common detector may return cu130 for a CUDA 13.x driver; map it to cu129.
if "!WANT_GPU!"=="1" (
    call "%~dp0..\_common.bat" detect_torch
    if errorlevel 1 goto :cuda_error

    if /i "!TORCH_INDEX!"=="https://download.pytorch.org/whl/cu130" (
        set "TORCH_INDEX=https://download.pytorch.org/whl/cu129"
    )

    set "CUDA_WHEEL_OK=0"
    if /i "!TORCH_INDEX!"=="https://download.pytorch.org/whl/cu126" set "CUDA_WHEEL_OK=1"
    if /i "!TORCH_INDEX!"=="https://download.pytorch.org/whl/cu128" set "CUDA_WHEEL_OK=1"
    if /i "!TORCH_INDEX!"=="https://download.pytorch.org/whl/cu129" set "CUDA_WHEEL_OK=1"

    if not "!CUDA_WHEEL_OK!"=="1" (
        echo [ERROR] No compatible CUDA wheel was selected for PyTorch 2.8.0.
        echo Detected GPU: !GPU_NAME!
        echo Detected driver CUDA version: !CUDA_VER!
        echo Selected index: !TORCH_INDEX!
        echo Supported PyTorch 2.8.0 indexes: cu126, cu128, cu129.
        goto :cuda_error
    )

    echo [OK] NVIDIA GPU: !GPU_NAME!
    echo [OK] Driver CUDA version: !CUDA_VER!
    echo [OK] PyTorch 2.8.0 wheel index: !TORCH_INDEX!
) else (
    echo [OK] PyTorch CPU wheel index: !TORCH_INDEX!
)

call "%~dp0..\_common.bat" prepare_venv "%VENV_DIR%" "%VENV_PY%" "GLiNER NER" "!INSTALL_MODE!"
if errorlevel 2 goto :cancel
if errorlevel 1 goto :venv_error

if not exist "%STATE_DIR%" mkdir "%STATE_DIR%"
if exist "%MARKER%" del /q "%MARKER%"
if exist "%VENV_DIR%\.ner_gliner_multi_2_1_ok" del /q "%VENV_DIR%\.ner_gliner_multi_2_1_ok"
if not exist "%MODELS_DIR%" mkdir "%MODELS_DIR%"
if not exist "%HF_CACHE%" mkdir "%HF_CACHE%"

set "HF_HOME=%HF_CACHE%"
set "HF_HUB_OFFLINE="
set "TRANSFORMERS_OFFLINE="

echo.
echo [1/7] Updating packaging tools...
"%VENV_PY%" -m pip install --upgrade pip setuptools wheel
if errorlevel 1 goto :pip_error

echo.
echo [2/7] Installing PyTorch %TORCH_PIN% for selected device...
REM Remove an existing CPU/GPU build so Repair can switch variants reliably.
"%VENV_PY%" -m pip uninstall -y torch
if errorlevel 1 goto :pip_error
"%VENV_PY%" -m pip install %TORCH_PIN% --index-url "!TORCH_INDEX!"
if errorlevel 1 goto :pip_error

if "!WANT_GPU!"=="1" (
    "%VENV_PY%" -c "import torch; assert torch.cuda.is_available(), 'CUDA PyTorch was selected but torch.cuda.is_available() is False'; print('[OK] PyTorch:', torch.__version__); print('[OK] CUDA runtime:', torch.version.cuda); print('[OK] GPU:', torch.cuda.get_device_name(0)); torch.cuda.init(); print('[OK] CUDA initialized')"
    if errorlevel 1 goto :verify_error
) else (
    "%VENV_PY%" -c "import torch; print('[OK] PyTorch:', torch.__version__); print('[OK] Compute device: CPU'); assert torch.version.cuda is None, 'CPU was selected but a CUDA PyTorch build is installed'"
    if errorlevel 1 goto :verify_error
)

"%VENV_PY%" -m pip freeze | findstr /b /i /c:"torch==" /c:"numpy==" > "%CONSTRAINTS%"
if errorlevel 1 goto :pip_error

echo.
echo [3/7] Installing GLiNER and tokenizer dependencies...
"%VENV_PY%" -m pip install %GLINER_PIN% sentencepiece protobuf "huggingface_hub<1.0" -c "%CONSTRAINTS%"
if errorlevel 1 goto :pip_error

echo.
echo [4/7] Downloading %MODEL_REPO%...
"%VENV_PY%" -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='%MODEL_REPO%', local_dir=r'%MODEL_DIR%')"
if errorlevel 1 goto :download_error

echo.
echo [5/7] Testing the downloaded model on !MODEL_DEVICE!...
"%VENV_PY%" -c "import torch; from gliner import GLiNER; m = GLiNER.from_pretrained(r'%MODEL_DIR%', map_location='%MODEL_DEVICE%', cache_dir=r'%HF_CACHE%'); assert m.device.type == '%MODEL_DEVICE%', 'Model loaded on unexpected device: ' + str(m.device); e = m.predict_entities('Adam Mickiewicz was born near Nowogrodek and lived in Paris.', ['person', 'location'], threshold=0.3); torch.cuda.synchronize() if m.device.type == 'cuda' else None; print('[OK] GLiNER device:', m.device); print('[OK] test entities:', [(x['text'], x['label']) for x in e])"
if errorlevel 1 goto :verify_error

echo.
echo [6/7] Verifying offline loading on !MODEL_DEVICE!...
"%VENV_PY%" -c "import os, torch; os.environ['HF_HUB_OFFLINE']='1'; os.environ['TRANSFORMERS_OFFLINE']='1'; from gliner import GLiNER; m = GLiNER.from_pretrained(r'%MODEL_DIR%', map_location='%MODEL_DEVICE%', cache_dir=r'%HF_CACHE%', local_files_only=True); assert m.device.type == '%MODEL_DEVICE%', 'Offline model loaded on unexpected device: ' + str(m.device); torch.cuda.synchronize() if m.device.type == 'cuda' else None; print('[OK] offline loading works on', m.device)"
if errorlevel 1 goto :verify_error

echo.
echo [7/7] Checking package consistency...
"%VENV_PY%" -m pip check
if errorlevel 1 goto :pip_error

type nul > "%MARKER%"
type nul > "%VENV_DIR%\.ner_gliner_multi_2_1_ok"
echo [OK] Environment marker written: %MARKER%
echo.
echo ============================================================
echo GLiNER multilingual v2.1 is ready.
echo Venv: %VENV_DIR%
echo Model: %MODEL_DIR%
if "!WANT_GPU!"=="1" (
    echo Installed device support: GPU ^(NVIDIA CUDA^)
    echo Model test device: !MODEL_DEVICE!
) else (
    echo Installed device support: CPU
    echo Model test device: !MODEL_DEVICE!
)
echo The application can select the compute device in Audio Verification.
echo ============================================================
pause
endlocal
exit /b 0

:pip_error
echo [ERROR] A package installation or pip consistency check failed.
pause
exit /b 1
:download_error
echo [ERROR] GLiNER model download failed.
pause
exit /b 1
:verify_error
echo [ERROR] GLiNER model or selected compute device verification failed.
echo Check the Python error above. The installation marker was not written.
pause
exit /b 1
:cuda_error
echo [ERROR] GPU installation could not be configured safely.
echo Choose CPU or update the NVIDIA driver, then rerun the installer.
pause
exit /b 1
:venv_error
echo [ERROR] Could not prepare the Python environment.
pause
exit /b 1
:device_error
echo.
echo Installation cancelled because the requested GPU is unavailable.
pause
exit /b 1
:cancel
echo Installation cancelled.
endlocal
exit /b 0
