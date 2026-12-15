@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set "VENV_NAME=venv_ogg_tts"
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
set "REPO_DIR=%APP_ROOT%\repo\ogg-tts"
set "OGG_SRC=%REPO_DIR%\ogg_tts"
set "FISH_DIR=%OGG_SRC%\fish-speech"
set "OGG_URL=https://github.com/FashionFlora/ogg-tts.git"
set "FISH_URL=https://github.com/fishaudio/fish-speech.git"
set "CONSTRAINTS=%TEMP%\ogg_tts_constraints.txt"
set "TORCH_INDEX=https://download.pytorch.org/whl/cu128"
echo ============================================================
echo OGG TTS - Installation
echo ============================================================
echo.
echo [NOTE] OGG TTS needs an NVIDIA GPU. The inference code is a research release
echo        and was not tested on Windows by its authors.
echo.
set "PY_CMD="
for %%V in (3.12 3.11 3.10) do (
    if not defined PY_CMD (
        py -%%V --version >nul 2>&1
        if not errorlevel 1 set "PY_CMD=py -%%V"
    )
)
if not defined PY_CMD (
    echo [ERROR] Python 3.10, 3.11 or 3.12 is required for OGG TTS.
    echo Download Python 3.12 from https://www.python.org/downloads/
    echo Newer versions such as 3.13 are not supported.
    if not defined TTS_NOPAUSE pause & exit /b 1
)
for /f "tokens=2 delims= " %%V in ('!PY_CMD! --version 2^>^&1') do set PYVER=%%V
echo [OK] Python !PYVER! (!PY_CMD!)
git --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Git is not installed. It is required to download the OGG TTS and Fish codec code.
    echo Download from: https://git-scm.com/download/win
    if not defined TTS_NOPAUSE pause & exit /b 1
)
for /f "tokens=3" %%V in ('git --version 2^>^&1') do set GITVER=%%V
echo [OK] Git %GITVER%
echo.
echo Detecting NVIDIA GPU...
set CUDA_VER=0.0
set CUDA_MAJOR=0
set CUDA_MINOR=0
set GPU_NAME=no GPU
nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo [ERROR] No NVIDIA GPU found. OGG TTS requires CUDA.
    if not defined TTS_NOPAUSE pause & exit /b 1
)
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
echo [OK] GPU: !GPU_NAME!
echo [OK] CUDA: !CUDA_VER!
for /f "tokens=1,2 delims=." %%A in ("!CUDA_VER!") do (
    set CUDA_MAJOR=%%A
    set CUDA_MINOR=%%B
)
set CUDA_OK=0
if !CUDA_MAJOR! GEQ 13 set CUDA_OK=1
if !CUDA_MAJOR! EQU 12 if !CUDA_MINOR! GEQ 8 set CUDA_OK=1
if "!CUDA_OK!"=="0" (
    echo [WARNING] The NVIDIA driver supports CUDA !CUDA_VER! only. PyTorch cu128 needs a driver for CUDA 12.8 or newer.
    echo [WARNING] Update the NVIDIA driver, otherwise the model may not run.
)
echo.
echo [1/9] Removing old venv (clean start)...
if exist "%VENV_DIR%" (
    if /i "!TTS_CLEAN!"=="1" rmdir /s /q "%VENV_DIR%"
    if /i "!TTS_CLEAN!"=="1" echo [OK] Old venv removed.
    if /i not "!TTS_CLEAN!"=="1" echo [OK] Existing venv kept for repair.
) else (
    echo [OK] No old venv found
)
echo.
echo [2/9] Creating new venv (%VENV_DIR%)...
if not exist "%APP_ROOT%\venvs" mkdir "%APP_ROOT%\venvs"
!PY_CMD! -m venv "%VENV_DIR%"
if errorlevel 1 ( echo [ERROR] Failed to create venv. & if not defined TTS_NOPAUSE pause & exit /b 1 )
echo [OK] venv created
echo.
echo [3/9] Upgrading pip, setuptools, wheel...
"%VENV_PY%" -m pip install --upgrade pip setuptools wheel --quiet
if errorlevel 1 ( echo [ERROR] pip upgrade failed. & if not defined TTS_NOPAUSE pause & exit /b 1 )
echo [OK] pip upgraded
echo.
echo [4/9] Installing PyTorch (CUDA 12.8, downloads ~3.5 GB, may take several minutes)...
"%VENV_PY%" -m pip install torch torchaudio --index-url %TORCH_INDEX%
if errorlevel 1 ( echo [ERROR] PyTorch installation failed. & if not defined TTS_NOPAUSE pause & exit /b 1 )
echo [OK] PyTorch installed
"%VENV_PY%" -m pip freeze | findstr /b /i /c:"torch==" /c:"torchaudio==" /c:"numpy==" > "%CONSTRAINTS%"
type "%CONSTRAINTS%"
echo.
echo [5/9] Preparing OGG TTS inference code and Fish codec code...
if not exist "%APP_ROOT%\repo" mkdir "%APP_ROOT%\repo"
if exist "%OGG_SRC%\infer_omnifish.py" (
    echo [OK] Existing OGG TTS sources found.
    if exist "%REPO_DIR%\.git" (
        git -C "%REPO_DIR%" pull --ff-only
        if errorlevel 1 echo [WARNING] OGG TTS update failed - keeping the existing sources.
    )
) else if exist "%REPO_DIR%\.git" (
    git -C "%REPO_DIR%" pull --ff-only
    if errorlevel 1 echo [WARNING] OGG TTS update failed - keeping the existing checkout.
) else if exist "%REPO_DIR%" (
    echo [ERROR] The folder "%REPO_DIR%" exists but is not a valid OGG TTS checkout.
    echo         It was not deleted. Rename or move it, then rerun this installer.
    if not defined TTS_NOPAUSE pause & exit /b 1
) else (
    git -c core.symlinks=false clone --depth 1 "%OGG_URL%" "%REPO_DIR%"
    if errorlevel 1 ( echo [ERROR] git clone of OGG TTS failed. & if not defined TTS_NOPAUSE pause & exit /b 1 )
)
if not exist "%OGG_SRC%\infer_omnifish.py" (
    echo [ERROR] infer_omnifish.py not found in %OGG_SRC%
    if not defined TTS_NOPAUSE pause & exit /b 1
)
if exist "%FISH_DIR%\fish_speech\configs\modded_dac_vq.yaml" (
    echo [OK] Existing Fish codec sources found.
    if exist "%FISH_DIR%\.git" (
        git -C "%FISH_DIR%" pull --ff-only
        if errorlevel 1 echo [WARNING] Fish codec update failed - keeping the existing sources.
    )
) else if exist "%FISH_DIR%\.git" (
    git -C "%FISH_DIR%" pull --ff-only
    if errorlevel 1 echo [WARNING] Fish codec update failed - keeping the existing checkout.
) else if exist "%FISH_DIR%" (
    rmdir "%FISH_DIR%" 2>nul
    if exist "%FISH_DIR%" (
        echo [ERROR] The folder "%FISH_DIR%" exists but is not a valid Fish codec checkout.
        echo         It was not deleted. Rename or move it, then rerun this installer.
        if not defined TTS_NOPAUSE pause & exit /b 1
    )
)
if not exist "%FISH_DIR%" (
    git clone --depth 1 "%FISH_URL%" "%FISH_DIR%"
    if errorlevel 1 ( echo [ERROR] git clone of fish-speech failed. & if not defined TTS_NOPAUSE pause & exit /b 1 )
)
if not exist "%FISH_DIR%\fish_speech\configs\modded_dac_vq.yaml" (
    echo [ERROR] Fish codec config not found in %FISH_DIR%
    if not defined TTS_NOPAUSE pause & exit /b 1
)
echo [OK] Inference code ready: %REPO_DIR%
echo.
echo [6/9] Installing application requirements from ogg_tts_requirements.txt...
if not exist "%~dp0ogg_tts_requirements.txt" (
    echo [ERROR] ogg_tts_requirements.txt not found: %~dp0ogg_tts_requirements.txt
    if not defined TTS_NOPAUSE pause & exit /b 1
)
"%VENV_PY%" -m pip install -r "%~dp0ogg_tts_requirements.txt" -c "%CONSTRAINTS%" --quiet
if errorlevel 1 ( echo [ERROR] Requirements installation failed. & if not defined TTS_NOPAUSE pause & exit /b 1 )
echo [OK] Requirements installed
echo.
echo [7/9] Installing Fish codec libraries (descript-audiotools, descript-audio-codec)...
"%VENV_PY%" -m pip install descript-audiotools descript-audio-codec --no-deps --quiet
if errorlevel 1 ( echo [ERROR] Fish codec libraries installation failed. & if not defined TTS_NOPAUSE pause & exit /b 1 )
echo [OK] Fish codec libraries installed
echo.
echo [8/9] Checking torchcodec...
"%VENV_PY%" -c "import torchcodec" >nul 2>&1 && (
    echo [OK] torchcodec works - keeping it
) || (
    "%VENV_PY%" -m pip uninstall torchcodec -y --quiet >nul 2>&1
    echo [OK] torchcodec absent or broken - removed
)
echo.
echo [9/9] Verifying installation...
"%VENV_PY%" -c "import torch; print('[OK] torch', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"
if errorlevel 1 ( echo [ERROR] PyTorch verification failed. & if not defined TTS_NOPAUSE pause & exit /b 1 )
"%VENV_PY%" -c "import transformers; print('[OK] transformers', transformers.__version__)"
if errorlevel 1 ( echo [ERROR] transformers cannot be imported. & if not defined TTS_NOPAUSE pause & exit /b 1 )
"%VENV_PY%" -c "import sys; sys.path.insert(0, r'%OGG_SRC%'); import fish_codec, infer_omnifish; import fish_speech.models.dac.modded_dac; print('[OK] OGG TTS and Fish codec modules import OK')"
if errorlevel 1 (
    echo [ERROR] OGG TTS modules cannot be imported. See the error above.
    if not defined TTS_NOPAUSE pause & exit /b 1
)
"%VENV_PY%" -c "from PyQt6.QtWidgets import QApplication; print('[OK] PyQt6 OK')" 2>nul || echo [WARNING] PyQt6
"%VENV_PY%" -c "import soundfile; print('[OK] soundfile OK')" 2>nul || echo [WARNING] soundfile
echo.
echo ============================================================
echo OGG TTS is ready to use.
echo GPU: !GPU_NAME!
echo CUDA: !CUDA_VER!
echo Venv: %VENV_DIR%
echo Inference code: %REPO_DIR%
echo The OGG TTS weights, the OmniVoice backbone and the Fish codec
echo are downloaded together by the "Download model" button (~7 GB).
echo The Fish codec is subject to the Fish Audio Community License.
echo Transcription and speaker diarization use the shared WhisperX environment (install.bat, option [21]).
echo Vocal separation uses the shared Demucs environment (install.bat, option [22]).
echo Run start.bat to launch the application.
echo ============================================================
if not defined TTS_NOPAUSE pause
