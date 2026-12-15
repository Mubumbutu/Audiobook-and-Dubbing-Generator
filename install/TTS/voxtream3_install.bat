@echo off
setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8

set "ROOT=%~dp0..\.."
set "VENV_NAME=venv_voxtream3"
set "VENV_DIR=%ROOT%\venvs\%VENV_NAME%"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"
set "REQ=%~dp0voxtream3_requirements.txt"
set "TORCH_INDEX=https://download.pytorch.org/whl/cpu"
set "GPU_FOUND=0"
set "GPU_NAME=no GPU"
set "CUDA_VER=0.0"
set "CUDA_MAJOR=0"
set "CUDA_MINOR=0"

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
echo VoXtream3 - Installation
echo ============================================================
echo.

set "PY_CMD="
set "PYVER="
call "%~dp0..\_common.bat" find_python
if errorlevel 1 (
    echo [ERROR] Python 3.12 or 3.13 is required by this application.
    echo Install Python from https://www.python.org/downloads/
    if not defined TTS_NOPAUSE pause
    exit /b 1
)
for /f "tokens=2 delims= " %%V in ('!PY_CMD! --version 2^>^&1') do set "PYVER=%%V"
echo [OK] Python !PYVER!

for /f "tokens=*" %%G in ('nvidia-smi --query-gpu^=name --format^=csv^,noheader 2^>nul') do (
    if "!GPU_FOUND!"=="0" (
        set "GPU_NAME=%%G"
        set "GPU_FOUND=1"
    )
)
if "!GPU_FOUND!"=="1" (
    for /f "tokens=*" %%L in ('nvidia-smi 2^>nul ^| findstr /i /c:"CUDA"') do (
        set "SMI_LINE=%%L"
        set "SMI_LINE=!SMI_LINE:*CUDA=!"
        set "SMI_LINE=!SMI_LINE:*Version:=!"
        for /f "tokens=1 delims=| " %%W in ("!SMI_LINE!") do set "CUDA_VER=%%W"
    )
    for /f "tokens=1,2 delims=." %%A in ("!CUDA_VER!") do (
        set "CUDA_MAJOR=%%A"
        set "CUDA_MINOR=%%B"
    )
    if !CUDA_MAJOR! GEQ 13 set "TORCH_INDEX=https://download.pytorch.org/whl/cu128"
    if !CUDA_MAJOR! EQU 12 if !CUDA_MINOR! GEQ 8 set "TORCH_INDEX=https://download.pytorch.org/whl/cu128"
    if !CUDA_MAJOR! EQU 12 if !CUDA_MINOR! GEQ 6 if !CUDA_MINOR! LSS 8 set "TORCH_INDEX=https://download.pytorch.org/whl/cu126"
    echo [OK] NVIDIA GPU: !GPU_NAME!
    echo [OK] CUDA reported by driver: !CUDA_VER!
) else (
    echo [INFO] No NVIDIA GPU detected. CPU PyTorch and GGUF inference will be installed.
)
echo [OK] PyTorch wheel index: !TORCH_INDEX!

if exist "%VENV_DIR%" if /i "!TTS_CLEAN!"=="1" (
    echo.
    echo Removing existing environment...
    rmdir /s /q "%VENV_DIR%"
    if errorlevel 1 (
        echo [ERROR] Could not remove the existing environment.
        if not defined TTS_NOPAUSE pause
        exit /b 1
    )
)
if not exist "%ROOT%\venvs" mkdir "%ROOT%\venvs"
if not exist "%VENV_DIR%" (
    echo.
    echo Creating virtual environment...
    !PY_CMD! -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo [ERROR] Failed to create the virtual environment.
        if not defined TTS_NOPAUSE pause
        exit /b 1
    )
)

if not exist "%REQ%" (
    echo [ERROR] Requirements file not found: %REQ%
    if not defined TTS_NOPAUSE pause
    exit /b 1
)

if not exist "%VENV_PY%" (
    echo [ERROR] Virtual environment Python was not found: %VENV_PY%
    if not defined TTS_NOPAUSE pause
    exit /b 1
)

rem Build in a private temp folder. Windows temp cleanup can delete files from %%TEMP%% during a long build.
set "BUILD_TMP=%~d0\_vxtmp"
if not exist "%BUILD_TMP%" mkdir "%BUILD_TMP%"
if exist "%BUILD_TMP%" (
    set "TEMP=%BUILD_TMP%"
    set "TMP=%BUILD_TMP%"
    echo [OK] Temporary build folder: %BUILD_TMP%
) else (
    echo [WARNING] Could not create %BUILD_TMP%. Using the system temp folder.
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
echo [2/5] Installing PyTorch 2.8.0 and torchaudio 2.8.0...
"%VENV_PY%" -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url !TORCH_INDEX! --quiet
if errorlevel 1 (
    if /i not "!TORCH_INDEX!"=="https://download.pytorch.org/whl/cpu" (
        echo [WARNING] CUDA PyTorch installation failed. Falling back to CPU PyTorch.
        "%VENV_PY%" -m pip uninstall torch torchaudio -y --quiet
        "%VENV_PY%" -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu --quiet
        if errorlevel 1 (
            echo [ERROR] CPU PyTorch installation failed.
            if not defined TTS_NOPAUSE pause
            exit /b 1
        )
        set "TORCH_INDEX=https://download.pytorch.org/whl/cpu"
    ) else (
        echo [ERROR] PyTorch installation failed.
        if not defined TTS_NOPAUSE pause
        exit /b 1
    )
)
"%VENV_PY%" -c "import torch; print('[OK] torch', torch.__version__, '| CUDA:', torch.cuda.is_available())"
if errorlevel 1 (
    echo [ERROR] PyTorch verification failed.
    if not defined TTS_NOPAUSE pause
    exit /b 1
)

echo.
echo [3/5] Installing VoXtream3 and application dependencies...
set "CMAKE_ARGS=-DGGML_CUDA=OFF"
"%VENV_PY%" -m pip install -r "%REQ%" --prefer-binary --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu --quiet
set "PIP_RC=!errorlevel!"
set "CMAKE_ARGS="
if not "!PIP_RC!"=="0" (
    echo [ERROR] Dependency installation failed.
    echo If llama-cpp-python or a language front end failed to build, install CMake and Visual Studio C++ Build Tools, then run this installer again.
    if not defined TTS_NOPAUSE pause
    exit /b 1
)

echo.
echo [4/5] Verifying VoXtream3 runtime...
"%VENV_PY%" -c "from voxtream.generator import SpeechGenerator, SpeechGeneratorConfig; from voxtream.resources import find_file; from voxtream.utils.text.language_detection import LanguageDetector; print('[OK] VoXtream3 Python API')"
if errorlevel 1 (
    echo [ERROR] VoXtream3 import verification failed.
    if not defined TTS_NOPAUSE pause
    exit /b 1
)
"%VENV_PY%" -c "import llama_cpp; print('[OK] llama.cpp Python runtime')"
if errorlevel 1 (
    echo [ERROR] llama-cpp-python is not available. CPU inference requires this package.
    if not defined TTS_NOPAUSE pause
    exit /b 1
)
"%VENV_PY%" -c "import PyQt6, numpy, soundfile, sounddevice, huggingface_hub, requests; print('[OK] Application dependencies')"
if errorlevel 1 (
    echo [ERROR] One or more application dependencies failed verification.
    if not defined TTS_NOPAUSE pause
    exit /b 1
)

echo.
echo [5/5] Checking installed package dependencies...
"%VENV_PY%" -m pip check
if errorlevel 1 echo [WARNING] pip check reported dependency conflicts. Review the messages above.

if exist "%BUILD_TMP%" rmdir /s /q "%BUILD_TMP%" >nul 2>&1

echo.
echo ============================================================
echo VoXtream3 installation complete.
echo GPU: !GPU_NAME!
echo CUDA: !CUDA_VER!
echo Venv: venvs\%VENV_NAME%
echo Model: %ROOT%\models\voxtream3
echo Download the model from the application, then click Load model.
echo ============================================================
if not defined TTS_NOPAUSE pause
exit /b 0
