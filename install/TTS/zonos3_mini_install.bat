@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set "VENV_NAME=venv_zonos3_mini"
set "MODEL_REPO=Zyphra/ZONOS3-Mini-hf"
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

echo ============================================================
echo ZONOS3-Mini (Hugging Face Transformers, native Windows) - Installation
echo ============================================================
echo.
echo This backend runs the model directly on Windows through the
echo Hugging Face transformers port (%MODEL_REPO%).
echo WSL2, Docker and SGLang are NOT needed any more.
echo.
echo The venv created here hosts the ZONOS3-Mini model itself
echo (PyTorch + transformers).
echo.
echo The model weights are NOT downloaded here.
echo Use the 'Download model' button in the app after installation.
echo.
echo Requirements:
echo   - Windows 10/11 and Python 3.10+
echo   - Recommended: an NVIDIA GPU with recent drivers (CPU also works, slower)
echo.

echo [1/10] Checking Python...
py -3 --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH.
    echo Download Python 3.10+ from https://www.python.org/downloads/
    echo Remember to check "Add Python to PATH"!
    if not defined TTS_NOPAUSE pause & exit /b 1
)
for /f "tokens=2 delims= " %%V in ('py -3 --version 2^>^&1') do set PYVER=%%V
echo [OK] Python !PYVER!
echo.

echo [2/10] Detecting NVIDIA GPU...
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

set TORCH_INDEX=https://download.pytorch.org/whl/cpu
set TORCH_CUDA_OK=0

if !CUDA_MAJOR! GEQ 13 (
    set TORCH_INDEX=https://download.pytorch.org/whl/cu129
    set TORCH_CUDA_OK=1
) else if !CUDA_MAJOR! EQU 12 (
    if !CUDA_MINOR! GEQ 9 (
        set TORCH_INDEX=https://download.pytorch.org/whl/cu129
        set TORCH_CUDA_OK=1
    ) else if !CUDA_MINOR! GEQ 8 (
        set TORCH_INDEX=https://download.pytorch.org/whl/cu128
        set TORCH_CUDA_OK=1
    ) else if !CUDA_MINOR! GEQ 6 (
        set TORCH_INDEX=https://download.pytorch.org/whl/cu126
        set TORCH_CUDA_OK=1
    )
)

if !TORCH_CUDA_OK! EQU 0 (
    echo [WARNING] Your driver reports CUDA !CUDA_VER!, which is older than
    echo           the CUDA 12.6+ needed by the pinned PyTorch 2.8.0 wheels.
    echo           PyTorch will install as CPU-only. Update your NVIDIA driver
    echo           and re-run this installer for GPU acceleration.
    set GPU_FOUND=0
)
echo [OK] Selected wheel index: !TORCH_INDEX!
goto :gpu_done

:no_gpu
echo [INFO] No NVIDIA GPU found - PyTorch will use the CPU build.
echo        ZONOS3-Mini will run on the CPU, which is much slower.

:gpu_done
echo.

echo [3/10] Creating venv (%VENV_DIR%)...
if exist "%VENV_DIR%" (
    if /i "!TTS_CLEAN!"=="1" rmdir /s /q "%VENV_DIR%"
    if /i "!TTS_CLEAN!"=="1" echo [OK] Old venv removed.
    if /i not "!TTS_CLEAN!"=="1" echo [OK] Existing venv kept for repair.
)
py -3 -m venv "%VENV_DIR%"
if errorlevel 1 ( echo [ERROR] Failed to create venv. & if not defined TTS_NOPAUSE pause & exit /b 1 )
echo [OK] venv created
echo.

echo [4/10] Upgrading pip, setuptools, wheel...
"%VENV_PY%" -m pip install --upgrade pip setuptools wheel --quiet
if errorlevel 1 ( echo [ERROR] pip upgrade failed. & if not defined TTS_NOPAUSE pause & exit /b 1 )
echo [OK] pip upgraded
echo.

set "TORCH_PIN=torch==2.8.0"
set "TORCHAUDIO_PIN=torchaudio==2.8.0"
set "TORCHCODEC_PIN=torchcodec==0.7.0"

set "CONSTRAINTS=%TEMP%\zonos3_mini_constraints.txt"
(
    echo torch==2.8.0
    echo torchaudio==2.8.0
    echo torchcodec==0.7.0
) > "!CONSTRAINTS!"

if "!GPU_FOUND!"=="0" goto :torch_cpu
echo [5/10] Installing PyTorch (CUDA) from: !TORCH_INDEX!
echo (may take a few minutes, downloads ~2-3.5 GB)
"%VENV_PY%" -m pip install %TORCH_PIN% %TORCHAUDIO_PIN% --index-url !TORCH_INDEX! --quiet
if errorlevel 1 (
    echo [WARNING] CUDA PyTorch failed - falling back to CPU...
    set GPU_FOUND=0
    "%VENV_PY%" -m pip install %TORCH_PIN% %TORCHAUDIO_PIN% --index-url https://download.pytorch.org/whl/cpu --quiet
    if errorlevel 1 ( echo [ERROR] PyTorch installation failed. & if not defined TTS_NOPAUSE pause & exit /b 1 )
)
goto :torch_done

:torch_cpu
echo [5/10] Installing PyTorch (CPU only)...
"%VENV_PY%" -m pip install %TORCH_PIN% %TORCHAUDIO_PIN% --index-url https://download.pytorch.org/whl/cpu --quiet
if errorlevel 1 ( echo [ERROR] PyTorch installation failed. & if not defined TTS_NOPAUSE pause & exit /b 1 )

:torch_done
echo [OK] PyTorch installed
echo.

echo [6/10] Installing torchcodec (from PyPI, CPU build)...
"%VENV_PY%" -m pip install %TORCHCODEC_PIN% --no-deps --quiet
if errorlevel 1 ( echo [ERROR] torchcodec installation failed. & if not defined TTS_NOPAUSE pause & exit /b 1 )
echo [OK] torchcodec installed
echo.

echo [7/10] Setting up FFmpeg (shared build) for torchcodec...
set "FFMPEG_BIN="
set "FFMPEG_LOCAL=%APP_ROOT%\tools\ffmpeg"

if exist "%FFMPEG_LOCAL%" (
    for /f "delims=" %%D in ('dir /b /s /a-d "%FFMPEG_LOCAL%\avformat-*.dll" 2^>nul') do (
        if not defined FFMPEG_BIN set "FFMPEG_BIN=%%~dpD"
    )
)
if defined FFMPEG_BIN goto :ffmpeg_found

call :FIND_WINGET_FFMPEG
if defined FFMPEG_BIN goto :ffmpeg_found

where winget >nul 2>&1
if errorlevel 1 (
    echo [INFO] 'winget' not found - will download FFmpeg directly.
    goto :ffmpeg_download
)

echo Installing BtbN.FFmpeg.GPL.Shared.7.1 via winget...
winget install --id=BtbN.FFmpeg.GPL.Shared.7.1 -e --accept-package-agreements --accept-source-agreements
call :FIND_WINGET_FFMPEG
if defined FFMPEG_BIN goto :ffmpeg_found

:ffmpeg_download
echo [INFO] Downloading FFmpeg 7.1 shared build directly from GitHub...
if not exist "%FFMPEG_LOCAL%" mkdir "%FFMPEG_LOCAL%"
powershell -NoProfile -Command "$ProgressPreference='SilentlyContinue'; try { Invoke-WebRequest -Uri 'https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-n7.1-latest-win64-gpl-shared-7.1.zip' -OutFile '%TEMP%\ffmpeg_shared.zip' -ErrorAction Stop; Expand-Archive -Path '%TEMP%\ffmpeg_shared.zip' -DestinationPath '%FFMPEG_LOCAL%' -Force -ErrorAction Stop; exit 0 } catch { Write-Host $_.Exception.Message; exit 1 }"
del "%TEMP%\ffmpeg_shared.zip" >nul 2>&1

for /f "delims=" %%D in ('dir /b /s /a-d "%FFMPEG_LOCAL%\avformat-*.dll" 2^>nul') do (
    if not defined FFMPEG_BIN set "FFMPEG_BIN=%%~dpD"
)
if defined FFMPEG_BIN goto :ffmpeg_found

echo [WARNING] Could not set up FFmpeg shared DLLs automatically.
echo Audio encode/decode via torchcodec may fail until FFmpeg
echo is available. Download "ffmpeg-n7.1-latest-win64-gpl-shared-7.1.zip" from
echo https://github.com/BtbN/FFmpeg-Builds/releases and extract it into:
echo   %FFMPEG_LOCAL%
echo then re-run this installer.
goto :ffmpeg_done

:ffmpeg_found
if "!FFMPEG_BIN:~-1!"=="\" set "FFMPEG_BIN=!FFMPEG_BIN:~0,-1!"
echo [OK] Found FFmpeg shared build: !FFMPEG_BIN!
set "SITECUSTOMIZE=%VENV_DIR%\Lib\site-packages\sitecustomize.py"
(
    echo import os
    echo(
    echo _FFMPEG_BIN = r"!FFMPEG_BIN!"
    echo(
    echo if _FFMPEG_BIN and os.path.isdir^(_FFMPEG_BIN^):
    echo     try:
    echo         os.add_dll_directory^(_FFMPEG_BIN^)
    echo     except ^(AttributeError, OSError^):
    echo         pass
    echo     os.environ["PATH"] = _FFMPEG_BIN + os.pathsep + os.environ.get^("PATH", ""^)
) > "!SITECUSTOMIZE!"
echo [OK] Wired FFmpeg into the venv via sitecustomize.py

:ffmpeg_done
echo.

echo [8/10] Installing requirements (transformers, huggingface_hub, ...)...
if not exist "%~dp0zonos3_mini_requirements.txt" (
    echo [ERROR] zonos3_mini_requirements.txt not found: %~dp0zonos3_mini_requirements.txt
    if not defined TTS_NOPAUSE pause & exit /b 1
)
"%VENV_PY%" -m pip install -r "%~dp0zonos3_mini_requirements.txt" -c "!CONSTRAINTS!" --quiet
if errorlevel 1 (
    echo [WARNING] Install with constraints failed - retrying without constraints...
    "%VENV_PY%" -m pip install -r "%~dp0zonos3_mini_requirements.txt" --quiet
    if errorlevel 1 ( echo [ERROR] Requirements installation failed. & if not defined TTS_NOPAUSE pause & exit /b 1 )
)
echo [OK] Requirements installed
echo.

echo [9/10] Checking that the PyTorch build was not replaced...
if "!GPU_FOUND!"=="1" (
    "%VENV_PY%" -c "import sys, torch; sys.exit(0 if '+cu' in torch.__version__ else 1)" >nul 2>&1
    if errorlevel 1 (
        echo [WARNING] A CPU-only PyTorch replaced the CUDA build - restoring it...
        "%VENV_PY%" -m pip install %TORCH_PIN% %TORCHAUDIO_PIN% --index-url !TORCH_INDEX! --force-reinstall --no-deps --quiet
        if errorlevel 1 ( echo [ERROR] Could not restore CUDA PyTorch. & if not defined TTS_NOPAUSE pause & exit /b 1 )
    )
)
"%VENV_PY%" -c "import sys, torch; sys.exit(0 if torch.__version__.startswith('2.8.0') else 1)" >nul 2>&1
if errorlevel 1 (
    echo [WARNING] torch version differs from the pinned 2.8.0 - restoring pinned stack...
    "%VENV_PY%" -m pip install %TORCH_PIN% %TORCHAUDIO_PIN% --index-url !TORCH_INDEX! --force-reinstall --no-deps --quiet
)
"%VENV_PY%" -m pip install %TORCHCODEC_PIN% --force-reinstall --no-deps --quiet
echo [OK] PyTorch stack verified
echo.

echo [10/10] Installing optional text normalizer (zyphra-textnorm)...
"%VENV_PY%" -m pip install zyphra-textnorm -c "!CONSTRAINTS!" --quiet
if errorlevel 1 (
    echo [WARNING] zyphra-textnorm could not be installed on this system.
    echo           This is not fatal: ZONOS3-Mini still works, but numbers, dates
    echo           and units are then spoken as written instead of being read aloud.
) else (
    echo [OK] zyphra-textnorm installed
)
echo.

echo ============================================================
echo Verifying installed packages...
echo ============================================================
"%VENV_PY%" -c "import torch; print(f' torch {torch.__version__} | CUDA available: {torch.cuda.is_available()}')" || echo [WARNING] torch
"%VENV_PY%" -c "import torch; print(f' GPU: {torch.cuda.get_device_name(0)} | bf16: {torch.cuda.is_bf16_supported()}') if torch.cuda.is_available() else print(' GPU: none - ZONOS3-Mini will run on the CPU')" 2>nul
"%VENV_PY%" -c "import transformers; print(f' transformers {transformers.__version__}')" 2>nul || echo [WARNING] transformers
"%VENV_PY%" -c "import huggingface_hub; print(f' huggingface_hub {huggingface_hub.__version__}')" 2>nul || echo [WARNING] huggingface_hub
"%VENV_PY%" -c "import torchaudio; print(f' torchaudio {torchaudio.__version__}')" 2>nul || echo [WARNING] torchaudio
"%VENV_PY%" -c "import torchcodec; from torchcodec.encoders import AudioEncoder; print(f' torchcodec {torchcodec.__version__}')" || echo [WARNING] torchcodec (see error above)
"%VENV_PY%" -c "import soundfile; print(' soundfile OK')" 2>nul || echo [WARNING] soundfile
"%VENV_PY%" -c "from PyQt6.QtWidgets import QApplication; print(' PyQt6 OK')" 2>nul || echo [WARNING] PyQt6
"%VENV_PY%" -c "import zyphra_textnorm; print(' zyphra-textnorm OK')" 2>nul || echo [INFO] zyphra-textnorm not available - text normalization disabled
echo.

echo Testing the audio save path (torchaudio.save -^> torchcodec)...
"%VENV_PY%" -c "import torch, torchaudio, tempfile, os; p=os.path.join(tempfile.gettempdir(), '_zonos3_mini_save_test.wav'); torchaudio.save(p, torch.zeros(1, 8000), 8000); os.remove(p); print(' Audio save OK (torchcodec + FFmpeg working)')" || echo [WARNING] torchaudio.save failed - see the error above. Check that FFmpeg was set up correctly in step 7.

del "!CONSTRAINTS!" >nul 2>&1

echo.
echo ============================================================
echo ZONOS3-Mini (Transformers, native Windows) setup finished.
echo.
echo Summary:
echo   Model                : ZONOS3-Mini
echo   Model repo           : %MODEL_REPO%
echo   Venv                 : %VENV_DIR%
echo   GPU                  : !GPU_NAME!
echo   CUDA                 : !CUDA_VER!
echo   PyTorch              : !TORCH_INDEX! ^(torch/torchaudio 2.8.0, torchcodec 0.7.0^)
echo   FFmpeg for torchcodec: !FFMPEG_BIN!
echo.
echo Transcription and speaker diarization use the shared WhisperX environment (install.bat, option [21]).
echo Vocal separation uses the shared Demucs environment (install.bat, option [22]).
echo Run start.bat and select 'ZONOS3-Mini' to launch the app.
echo In the app click 'Download model' ^(~3-4 GB from Hugging Face^),
echo then 'Load model'.
echo.
echo Optional: to force CPU inference set the environment variable
echo   ZONOS3_DEVICE=cpu
echo ============================================================
if not defined TTS_NOPAUSE pause
exit /b 0

:FIND_WINGET_FFMPEG
for %%R in ("%LOCALAPPDATA%\Microsoft\WinGet\Packages" "%ProgramFiles%\WinGet\Packages") do (
    if exist "%%~R" (
        for /d %%P in ("%%~R\BtbN.FFmpeg.GPL.Shared.7.1_*") do (
            for /f "delims=" %%D in ('dir /b /s /a-d "%%~P\avformat-*.dll" 2^>nul') do (
                if not defined FFMPEG_BIN set "FFMPEG_BIN=%%~dpD"
            )
        )
    )
)
exit /b 0
