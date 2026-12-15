@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set "VENV_NAME=venv_reverb"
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
set "REQ=%~dp0reverb_requirements.txt"
set "REPO_DIR=%APP_ROOT%\repo\reverb-tts"
set "REPO_URL=https://github.com/software-mansion-labs/Reverb-TTS.git"
set "CONSTRAINTS=%TEMP%\reverb_constraints.txt"
echo ============================================================
echo Reverb TTS 297M - Installation
echo ============================================================
echo.
if not exist "%REQ%" (
    echo [ERROR] reverb_requirements.txt not found: %REQ%
    if not defined TTS_NOPAUSE pause & exit /b 1
)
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
git --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Git is not installed. It is required to get the Reverb TTS code from GitHub.
    echo Download from: https://git-scm.com/download/win
    if not defined TTS_NOPAUSE pause & exit /b 1
)
for /f "tokens=3" %%V in ('git --version 2^>^&1') do set GITVER=%%V
echo [OK] Git !GITVER!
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
set TORCH_INDEX=https://download.pytorch.org/whl/cu126
if !CUDA_MAJOR! GEQ 13 set TORCH_INDEX=https://download.pytorch.org/whl/cu130
if !CUDA_MAJOR! EQU 12 (
    if !CUDA_MINOR! LSS 6 set TORCH_INDEX=https://download.pytorch.org/whl/cu124
)
if !CUDA_MAJOR! EQU 11 set TORCH_INDEX=https://download.pytorch.org/whl/cu118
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
if not exist "%APP_ROOT%\venvs" mkdir "%APP_ROOT%\venvs"
py -3 -m venv "%VENV_DIR%"
if errorlevel 1 ( echo [ERROR] Failed to create venv. & if not defined TTS_NOPAUSE pause & exit /b 1 )
echo [OK] venv created
echo.
echo [3/10] Upgrading pip, setuptools, wheel...
"%VENV_PY%" -m pip install --upgrade pip setuptools wheel --quiet
if errorlevel 1 ( echo [ERROR] pip upgrade failed. & if not defined TTS_NOPAUSE pause & exit /b 1 )
echo [OK] pip upgraded
echo.
echo [4/10] Installing PyTorch + torchaudio (!TORCH_INDEX!)...
"%VENV_PY%" -m pip install torch==2.11.0 torchaudio==2.11.0 --index-url !TORCH_INDEX!
if errorlevel 1 (
    echo [INFO] torch 2.11.0 not available on this index - installing the newest matching pair...
    "%VENV_PY%" -m pip install torch torchaudio --index-url !TORCH_INDEX!
    if errorlevel 1 ( echo [ERROR] PyTorch installation failed. & if not defined TTS_NOPAUSE pause & exit /b 1 )
)
"%VENV_PY%" -c "import torch; print('[OK] torch', torch.__version__, '| CUDA:', torch.cuda.is_available())"
echo.
echo [5/10] Locking the PyTorch versions...
"%VENV_PY%" -m pip freeze | findstr /b /i /c:"torch==" /c:"torchaudio==" > "%CONSTRAINTS%"
type "%CONSTRAINTS%"
echo [OK] Constraints saved
echo.
echo [6/10] Installing requirements from reverb_requirements.txt...
"%VENV_PY%" -m pip install -r "%REQ%" -c "%CONSTRAINTS%" --quiet
if errorlevel 1 ( echo [ERROR] Requirements installation failed. & if not defined TTS_NOPAUSE pause & exit /b 1 )
echo [OK] Requirements installed
echo.
echo [7/10] Getting Reverb TTS code from GitHub into repo\reverb-tts...
if not exist "%APP_ROOT%\repo" mkdir "%APP_ROOT%\repo"
if exist "%REPO_DIR%\.git" (
    git -C "%REPO_DIR%" pull
) else (
    if exist "%REPO_DIR%" rmdir /s /q "%REPO_DIR%"
    git clone %REPO_URL% "%REPO_DIR%"
)
if errorlevel 1 ( echo [ERROR] Failed to get the Reverb TTS repository. & if not defined TTS_NOPAUSE pause & exit /b 1 )
echo [OK] Repository ready
echo.
echo [8/10] Installing Reverb TTS from the cloned repository...
"%VENV_PY%" -m pip install "%REPO_DIR%" -c "%CONSTRAINTS%" --extra-index-url !TORCH_INDEX!
if errorlevel 1 (
    echo [INFO] Repository install failed - trying the PyPI package...
    "%VENV_PY%" -m pip install reverb-tts -c "%CONSTRAINTS%" --extra-index-url !TORCH_INDEX!
    if errorlevel 1 ( echo [ERROR] Reverb TTS installation failed. & if not defined TTS_NOPAUSE pause & exit /b 1 )
)
echo [OK] Reverb TTS installed
echo.
echo [9/10] Checking torchcodec...
"%VENV_PY%" -c "import torchcodec" >nul 2>&1 && (
    echo [OK] torchcodec works - keeping it
) || (
    "%VENV_PY%" -m pip uninstall torchcodec -y --quiet >nul 2>&1
    echo [OK] torchcodec absent or broken - removed
)
echo.
echo [10/10] Verifying installation...
"%VENV_PY%" -c "import torch; print('[OK] torch', torch.__version__)"
if errorlevel 1 ( echo [ERROR] PyTorch verification failed. & if not defined TTS_NOPAUSE pause & exit /b 1 )
if !GPU_FOUND! EQU 1 (
    "%VENV_PY%" -c "import torch; print('[OK] CUDA available:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"
    "%VENV_PY%" -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)" || (
        echo [WARNING] PyTorch lost its CUDA build. Restore it with:
        echo           venvs\%VENV_NAME%\Scripts\pip install torch torchaudio --index-url !TORCH_INDEX! --force-reinstall
    )
)
pushd "%TEMP%"
"%VENV_PY%" -c "from reverb_tts import TTS; print('[OK] reverb_tts import OK')"
if errorlevel 1 ( popd & echo [ERROR] reverb_tts cannot be imported. & if not defined TTS_NOPAUSE pause & exit /b 1 )
popd
"%VENV_PY%" -c "import torchaudio; print('[OK] torchaudio', torchaudio.__version__)" 2>nul || echo [WARNING] torchaudio
"%VENV_PY%" -c "from PyQt6.QtWidgets import QApplication; print('[OK] PyQt6 OK')" 2>nul || echo [WARNING] PyQt6
"%VENV_PY%" -c "import soundfile; print('[OK] soundfile OK')" 2>nul || echo [WARNING] soundfile
echo.
echo ============================================================
echo Reverb TTS 297M is ready to use.
echo GPU: !GPU_NAME!
echo CUDA: !CUDA_VER!
echo Venv: %VENV_DIR%
echo Code: %REPO_DIR%
echo The model (~2.6 GB, all variants) is downloaded with the
echo "Download model" button in the application.
echo Model weights license: CC BY-NC 4.0 (non-commercial use only).
echo Transcription and speaker diarization use the shared WhisperX environment (install.bat, option [21]).
echo Vocal separation uses the shared Demucs environment (install.bat, option [22]).
echo Run start.bat to launch the application.
echo ============================================================
if not defined TTS_NOPAUSE pause
