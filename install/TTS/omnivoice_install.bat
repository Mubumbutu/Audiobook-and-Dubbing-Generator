@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set "VENV_NAME=venv_omnivoice"
if not defined APP_ROOT set "APP_ROOT=%~dp0..\..\"
set "VENV_DIR=%APP_ROOT%\venvs\%VENV_NAME%"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"
set "STATE_DIR=%APP_ROOT%\state"
set "MARKER=%STATE_DIR%\tts_omnivoice.ok"
set "MODE=%~1"
echo ============================================================
echo OmniVoice - Installation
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
    echo Download Python 3.10+ from https://www.python.org/downloads/
    if not defined TTS_NOPAUSE pause & exit /b 1
)
if !PY_MAJOR! EQU 3 if !PY_MINOR! LSS 10 (
    echo [ERROR] Python 3.10+ is required. Found: !PYVER!
    echo Download Python 3.10+ from https://www.python.org/downloads/
    if not defined TTS_NOPAUSE pause & exit /b 1
)
echo [OK] Python !PYVER!
git --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Git is not installed.
    echo Download from: https://git-scm.com/download/win
    if not defined TTS_NOPAUSE pause & exit /b 1
)
for /f "tokens=3" %%V in ('git --version 2^>^&1') do set GITVER=%%V
echo [OK] Git %GITVER%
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
set TORCH_INDEX=https://download.pytorch.org/whl/cu121
if !CUDA_MAJOR! GEQ 13 set TORCH_INDEX=https://download.pytorch.org/whl/cu128
if !CUDA_MAJOR! EQU 12 (
    if !CUDA_MINOR! GEQ 8 set TORCH_INDEX=https://download.pytorch.org/whl/cu128
    if !CUDA_MINOR! GEQ 4 if !CUDA_MINOR! LSS 8 set TORCH_INDEX=https://download.pytorch.org/whl/cu124
)
if !CUDA_MAJOR! EQU 11 set TORCH_INDEX=https://download.pytorch.org/whl/cu118
echo [OK] Selected Wheel Index: !TORCH_INDEX!
goto :start_install
:no_gpu
echo [INFO] No NVIDIA GPU found - installing CPU-only PyTorch.
:start_install
echo.
set "PY_CMD=py -3"
call "%~dp0..\_common.bat" prepare_venv "%VENV_DIR%" "%VENV_PY%" "OmniVoice TTS" "!MODE!"
if errorlevel 2 goto :cancel
if errorlevel 1 ( echo [ERROR] Could not prepare the OmniVoice environment. & if not defined TTS_NOPAUSE pause & exit /b 1 )
if not exist "%STATE_DIR%" mkdir "%STATE_DIR%"
if exist "%MARKER%" del /q "%MARKER%"
echo.
echo [1/9] Upgrading pip, setuptools, wheel...
"%VENV_PY%" -m pip install --upgrade pip setuptools wheel --quiet
if errorlevel 1 ( echo [ERROR] pip upgrade failed. & if not defined TTS_NOPAUSE pause & exit /b 1 )
echo [OK] pip upgraded
echo.
echo [2/9] Installing omnivoice (torch dependency will be overwritten in step 6)...
"%VENV_PY%" -m pip install omnivoice --quiet
if errorlevel 1 (
    echo [WARNING] PyPI install failed, trying from GitHub...
    "%VENV_PY%" -m pip install git+https://github.com/k2-fsa/OmniVoice.git --quiet
    if errorlevel 1 ( echo [ERROR] OmniVoice installation failed. & if not defined TTS_NOPAUSE pause & exit /b 1 )
)
echo [OK] OmniVoice installed
echo.
echo [3/9] Installing requirements from omnivoice_requirements.txt...
if not exist "%~dp0omnivoice_requirements.txt" (
    echo [ERROR] omnivoice_requirements.txt not found: %~dp0omnivoice_requirements.txt
    if not defined TTS_NOPAUSE pause & exit /b 1
)
"%VENV_PY%" -m pip install -r "%~dp0omnivoice_requirements.txt" --quiet
if errorlevel 1 ( echo [ERROR] Requirements installation failed. & if not defined TTS_NOPAUSE pause & exit /b 1 )
echo [OK] Requirements installed
echo.
echo [4/9] Force-installing correct PyTorch + torchaudio (!TORCH_INDEX!)...
"%VENV_PY%" -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url !TORCH_INDEX! --force-reinstall --quiet
if errorlevel 1 ( echo [ERROR] PyTorch installation failed. & if not defined TTS_NOPAUSE pause & exit /b 1 )
echo [OK] PyTorch installed
echo.
echo [5/9] Removing incompatible torchcodec (pulled in by torchaudio)...
"%VENV_PY%" -m pip uninstall torchcodec -y --quiet 2>nul
echo [OK] torchcodec removed
echo.
echo [6/9] Verifying PyTorch...
"%VENV_PY%" -c "import torch; print('[OK] torch', torch.__version__)"
if errorlevel 1 ( echo [ERROR] PyTorch verification failed. & if not defined TTS_NOPAUSE pause & exit /b 1 )
if !GPU_FOUND! EQU 1 (
    "%VENV_PY%" -c "import torch; print('[OK] CUDA available:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"
)
echo.
echo [7/9] Verifying OmniVoice...
"%VENV_PY%" -c "from omnivoice import OmniVoice; print('[OK] OmniVoice import successful')"
if errorlevel 1 ( echo [ERROR] OmniVoice import failed. & if not defined TTS_NOPAUSE pause & exit /b 1 )
echo.
echo [8/9] Final torchcodec check...
"%VENV_PY%" -c "import torchcodec" 2>nul && (
    echo [WARNING] torchcodec still present - run manually:
    echo           venvs\%VENV_NAME%\Scripts\pip uninstall torchcodec -y
) || echo [OK] torchcodec not present
echo.
echo ============================================================
echo OmniVoice is ready to use.
echo GPU: !GPU_NAME!
echo CUDA: !CUDA_VER!
echo Venv: %VENV_DIR%
echo WhisperX ASR and Alignment use the shared venv_whisperx environment.
echo Run start.bat to launch the application.
echo ============================================================
echo.
"%VENV_PY%" -m pip check
if errorlevel 1 ( echo [ERROR] pip check reported dependency conflicts. & if not defined TTS_NOPAUSE pause & exit /b 1 )
>"%VENV_DIR%\.label" echo OmniVoice ^| TTS backend
type nul > "%MARKER%"
if not defined TTS_NOPAUSE pause
endlocal
exit /b 0

:cancel
echo Installation cancelled.
endlocal
exit /b 0
