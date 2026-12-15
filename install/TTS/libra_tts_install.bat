@echo off
setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8

for %%I in ("%~dp0..\..") do set "APP_ROOT=%%~fI"
set "VENV_NAME=venv_libra_tts"
set "VENV_DIR=%APP_ROOT%\venvs\%VENV_NAME%"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"
set "REQ=%~dp0libra_tts_requirements.txt"
set "LIBRA_URL=https://github.com/ekambrar100/Libra-TTS/archive/refs/heads/main.zip"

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

echo ============================================================
echo Libra TTS - Installation
echo ============================================================
echo.

py -3 --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python 3.10+ is not installed or py -3 is unavailable.
    echo Install Python from https://www.python.org/downloads/ and enable the Python launcher.
    if not defined TTS_NOPAUSE pause
    exit /b 1
)
for /f "tokens=2 delims= " %%V in ('py -3 --version 2^>^&1') do set "PYVER=%%V"
for /f "tokens=1,2 delims=." %%A in ("!PYVER!") do (
    set "PY_MAJOR=%%A"
    set "PY_MINOR=%%B"
)
if !PY_MAJOR! LSS 3 (
    echo [ERROR] Python 3.10+ is required. Found: !PYVER!
    if not defined TTS_NOPAUSE pause
    exit /b 1
)
if !PY_MAJOR! EQU 3 if !PY_MINOR! LSS 10 (
    echo [ERROR] Python 3.10+ is required. Found: !PYVER!
    if not defined TTS_NOPAUSE pause
    exit /b 1
)
echo [OK] Python !PYVER!

set "GPU_NAME="
for /f "skip=1 tokens=*" %%G in ('nvidia-smi --query-gpu^=name --format^=csv 2^>nul') do (
    if not defined GPU_NAME set "GPU_NAME=%%G"
)
if defined GPU_NAME (
    echo [OK] NVIDIA GPU: !GPU_NAME!
    set "GPU_FOUND=1"
) else (
    echo [INFO] No NVIDIA GPU detected. Libra TTS will use ONNX Runtime on CPU.
    set "GPU_FOUND=0"
)

if exist "%VENV_DIR%" if /i "!TTS_CLEAN!"=="1" (
    echo.
    echo Removing existing Libra TTS environment...
    rmdir /s /q "%VENV_DIR%"
    if exist "%VENV_DIR%" (
        echo [ERROR] Could not remove the existing environment.
        if not defined TTS_NOPAUSE pause
        exit /b 1
    )
)
if not exist "%APP_ROOT%\venvs" mkdir "%APP_ROOT%\venvs"
if not exist "%VENV_DIR%\Scripts\python.exe" (
    echo.
    echo Creating %VENV_NAME%...
    py -3 -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo [ERROR] Failed to create the virtual environment.
        if not defined TTS_NOPAUSE pause
        exit /b 1
    )
)

if not exist "%VENV_PY%" (
    echo [ERROR] Virtual environment Python was not found:
    echo "%VENV_PY%"
    if not defined TTS_NOPAUSE pause
    exit /b 1
)

echo.
echo [1/5] Upgrading pip, setuptools and wheel...
"%VENV_PY%" -m pip install --upgrade pip setuptools wheel --quiet
if errorlevel 1 (
    echo [ERROR] pip upgrade failed.
    if not defined TTS_NOPAUSE pause
    exit /b 1
)

echo.
echo [2/5] Installing shared application requirements...
if not exist "%REQ%" (
    echo [ERROR] Requirements file not found: %REQ%
    if not defined TTS_NOPAUSE pause
    exit /b 1
)
"%VENV_PY%" -m pip install -r "%REQ%" --quiet
if errorlevel 1 (
    echo [ERROR] Application requirements installation failed.
    if not defined TTS_NOPAUSE pause
    exit /b 1
)

if "!GPU_FOUND!"=="1" goto :install_cuda
goto :install_cpu

:install_cuda
echo.
echo [3/5] Installing PyTorch and TorchAudio with CUDA 12.6 support...
"%VENV_PY%" -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126 --quiet
if errorlevel 1 (
    echo [WARNING] CUDA PyTorch installation failed. Falling back to CPU ONNX Runtime.
    goto :install_cpu
)
"%VENV_PY%" -c "import torch,torchaudio,sys; print('[CHECK] torch',torch.__version__,'| torchaudio',torchaudio.__version__,'| CUDA:',torch.cuda.is_available()); sys.exit(0 if torch.cuda.is_available() else 1)" >nul 2>&1
if errorlevel 1 (
    echo [WARNING] CUDA is unavailable in PyTorch. Falling back to CPU ONNX Runtime.
    goto :install_cpu
)
echo [OK] CUDA PyTorch and TorchAudio are available.

echo.
echo [4/5] Installing Libra TTS with CUDA support...
"%VENV_PY%" -m pip install "libra-tts[cuda,ja] @ %LIBRA_URL%" --quiet
if errorlevel 1 (
    echo [WARNING] Libra TTS CUDA dependencies failed. Falling back to CPU ONNX Runtime.
    goto :install_cpu
)
set "LIBRA_RUNTIME=CUDA"
goto :verify

:install_cpu
set "GPU_FOUND=0"
echo.
echo [3/5] Installing CPU PyTorch and TorchAudio for the application...
"%VENV_PY%" -m pip uninstall -y torch torchaudio >nul 2>&1
"%VENV_PY%" -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu --quiet
if errorlevel 1 (
    echo [ERROR] CPU PyTorch and TorchAudio installation failed.
    if not defined TTS_NOPAUSE pause
    exit /b 1
)

echo.
echo [4/5] Installing Libra TTS with ONNX Runtime support...
"%VENV_PY%" -m pip install "libra-tts[onnx,ja] @ %LIBRA_URL%" "onnxruntime>=1.18" --quiet
if errorlevel 1 (
    echo [ERROR] Libra TTS or ONNX Runtime installation failed.
    if not defined TTS_NOPAUSE pause
    exit /b 1
)
set "LIBRA_RUNTIME=ONNX CPU"

:verify
echo.
echo [5/5] Verifying the application and Libra TTS dependencies...
"%VENV_PY%" -c "from PyQt6.QtWidgets import QApplication; import numpy,scipy,soundfile,sounddevice,librosa,torchaudio; from lingua import LanguageDetectorBuilder; from num2words import num2words; print('[OK] Shared application dependencies import OK')"
if errorlevel 1 (
    echo [ERROR] One or more shared application dependencies are missing.
    if not defined TTS_NOPAUSE pause
    exit /b 1
)
"%VENV_PY%" -c "from libra_tts import LibraTTS,Sampling; print('[OK] Libra TTS import OK')"
if errorlevel 1 (
    echo [ERROR] Libra TTS import failed.
    if not defined TTS_NOPAUSE pause
    exit /b 1
)
"%VENV_PY%" -c "import sys; sys.path.insert(0,r'%APP_ROOT%\app'); import main; print('[OK] Application startup imports OK')"
if errorlevel 1 (
    echo [ERROR] The application cannot be imported in the Libra TTS environment.
    if not defined TTS_NOPAUSE pause
    exit /b 1
)
if "!GPU_FOUND!"=="1" (
    "%VENV_PY%" -c "import torch,torchaudio; print('[OK] PyTorch',torch.__version__,'| TorchAudio',torchaudio.__version__,'| CUDA:',torch.cuda.is_available())"
) else (
    "%VENV_PY%" -c "import onnxruntime as ort,torch,torchaudio; print('[OK] ONNX Runtime',ort.__version__,'| PyTorch',torch.__version__,'| TorchAudio',torchaudio.__version__)"
)
if errorlevel 1 (
    echo [ERROR] Runtime verification failed.
    if not defined TTS_NOPAUSE pause
    exit /b 1
)

echo.
echo ============================================================
echo Libra TTS installation complete!
echo Environment: venvs\%VENV_NAME%
echo Runtime:     !LIBRA_RUNTIME!
echo Model:       %APP_ROOT%\models\libra_tts
echo The model is downloaded in the application when you select Download model.
echo ============================================================
if not defined TTS_NOPAUSE pause
exit /b 0
