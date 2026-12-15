@echo off
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
if not defined APP_ROOT set "APP_ROOT=%~dp0..\..\"
set "VENV_NAME=venv_stable_ts"
set "VENV_DIR=%APP_ROOT%\venvs\%VENV_NAME%"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"
set "CONSTRAINTS=%TEMP%\stable_ts_constraints.txt"
set "TORCH_PIN=torch==2.8.0"
set "TORCHAUDIO_PIN=torchaudio==2.8.0"
set "STABLE_TS_PIN=stable-ts==2.19.1"
set "STATE_DIR=%APP_ROOT%\state"
set "MARKER=%STATE_DIR%\stable_ts.ok"
set "MODE=%~1"

echo ============================================================
echo Stable-TS Forced Alignment - Installation
echo ============================================================
echo.
echo This installer creates a separate environment for Stable-TS.
echo It does not modify the WhisperX environment.
echo.

where ffmpeg >nul 2>&1
if errorlevel 1 (
    echo [ERROR] FFmpeg was not found in PATH.
    echo Install FFmpeg and make sure ffmpeg.exe and ffprobe.exe are in PATH.
    echo Stable-TS requires FFmpeg to read audio files.
    pause
    exit /b 1
)
where ffprobe >nul 2>&1
if errorlevel 1 (
    echo [ERROR] ffprobe was not found in PATH.
    echo Add the FFmpeg bin directory to PATH and run this installer again.
    pause
    exit /b 1
)
echo [OK] FFmpeg and ffprobe found.
echo.

set "PY_CMD="
for %%V in (3.12 3.11 3.10) do (
    if not defined PY_CMD (
        py -%%V --version >nul 2>&1
        if not errorlevel 1 set "PY_CMD=py -%%V"
    )
)
if not defined PY_CMD (
    echo [ERROR] Python 3.10, 3.11 or 3.12 is required.
    echo Download Python 3.12 from https://www.python.org/downloads/
    echo Remember to check "Add Python to PATH"!
    pause
    exit /b 1
)
for /f "tokens=2 delims= " %%V in ('!PY_CMD! --version 2^>^&1') do set "PYVER=%%V"
echo [OK] Python !PYVER! (!PY_CMD!)
echo.

echo Detecting NVIDIA GPU...
set "TORCH_INDEX=https://download.pytorch.org/whl/cpu"
set "GPU_FOUND=0"
set "CUDA_VER=0.0"
set "CUDA_MAJOR=0"
set "CUDA_MINOR=0"
set "GPU_NAME=no GPU"
set "TORCH_CUDA_OK=0"
nvidia-smi >nul 2>&1
if errorlevel 1 goto :no_gpu
for /f "tokens=2,* delims=:" %%A in ('nvidia-smi -L 2^>nul') do (
    if "!GPU_NAME!"=="no GPU" (
        for /f "tokens=1 delims=(" %%N in ("%%A") do set "GPU_NAME=%%N"
        for /f "tokens=* delims= " %%T in ("!GPU_NAME!") do set "GPU_NAME=%%T"
    )
) 2>nul
for /f "tokens=*" %%L in ('nvidia-smi 2^>nul ^| findstr /i "CUDA Version"') do (
    for %%W in (%%L) do (
        echo %%W | findstr /r "^[0-9][0-9]*\.[0-9]" >nul 2>&1
        if not errorlevel 1 set "CUDA_VER=%%W"
    )
) 2>nul
set "GPU_FOUND=1"
echo [OK] GPU: !GPU_NAME!
echo [OK] CUDA driver version: !CUDA_VER!
for /f "tokens=1,2 delims=." %%A in ("!CUDA_VER!") do (
    set "CUDA_MAJOR=%%A"
    set "CUDA_MINOR=%%B"
)
if !CUDA_MAJOR! GEQ 13 (
    set "TORCH_INDEX=https://download.pytorch.org/whl/cu129"
    set "TORCH_CUDA_OK=1"
) else if !CUDA_MAJOR! EQU 12 (
    if !CUDA_MINOR! GEQ 9 (
        set "TORCH_INDEX=https://download.pytorch.org/whl/cu129"
        set "TORCH_CUDA_OK=1"
    ) else if !CUDA_MINOR! GEQ 8 (
        set "TORCH_INDEX=https://download.pytorch.org/whl/cu128"
        set "TORCH_CUDA_OK=1"
    ) else if !CUDA_MINOR! GEQ 6 (
        set "TORCH_INDEX=https://download.pytorch.org/whl/cu126"
        set "TORCH_CUDA_OK=1"
    )
)
if !TORCH_CUDA_OK! EQU 0 (
    echo [WARNING] CUDA !CUDA_VER! is older than the CUDA 12.6+ PyTorch wheels.
    echo [WARNING] CPU-only PyTorch will be installed.
)
echo [OK] Selected PyTorch wheel index: !TORCH_INDEX!
goto :start_install

:no_gpu
echo [INFO] No NVIDIA GPU detected. CPU-only PyTorch will be installed.

:start_install
echo.
call "%~dp0..\_common.bat" prepare_venv "%VENV_DIR%" "%VENV_PY%" "Stable-TS Alignment" "!MODE!"
if errorlevel 2 goto :cancel
if errorlevel 1 (
    echo [ERROR] Could not prepare the Stable-TS environment.
    pause
    exit /b 1
)
if not exist "%STATE_DIR%" mkdir "%STATE_DIR%"
if exist "%MARKER%" del /q "%MARKER%"
if exist "%VENV_DIR%\.stable_ts_ok" del /q "%VENV_DIR%\.stable_ts_ok"
echo.

echo [2/7] Upgrading pip, setuptools and wheel...
"%VENV_PY%" -m pip install --upgrade pip setuptools wheel
if errorlevel 1 (
    echo [ERROR] pip upgrade failed.
    pause
    exit /b 1
)
echo [OK] Packaging tools upgraded.
echo.

echo [3/7] Installing PyTorch 2.8.0 and torchaudio 2.8.0...
"%VENV_PY%" -m pip install %TORCH_PIN% %TORCHAUDIO_PIN% --index-url !TORCH_INDEX!
if errorlevel 1 (
    echo [ERROR] PyTorch installation failed.
    pause
    exit /b 1
)
"%VENV_PY%" -m pip install "numpy>=2.1.0,<2.3"
if errorlevel 1 (
    echo [ERROR] NumPy installation failed.
    pause
    exit /b 1
)
"%VENV_PY%" -m pip freeze | findstr /b /i /c:"torch==" /c:"torchaudio==" /c:"numpy==" > "%CONSTRAINTS%"
type "%CONSTRAINTS%"
echo [OK] PyTorch, torchaudio and NumPy installed.
echo.

echo [4/7] Installing Stable-TS and audio metadata support...
"%VENV_PY%" -m pip install %STABLE_TS_PIN% soundfile -c "%CONSTRAINTS%"
if errorlevel 1 (
    echo [ERROR] Stable-TS installation failed.
    pause
    exit /b 1
)
echo [OK] Stable-TS installed.
echo.

echo [5/7] Creating model and cache directories...
if not exist "%APP_ROOT%\models\stable_ts" mkdir "%APP_ROOT%\models\stable_ts"
if not exist "%APP_ROOT%\models\torch_hub" mkdir "%APP_ROOT%\models\torch_hub"
if not exist "%APP_ROOT%\models\hf_cache" mkdir "%APP_ROOT%\models\hf_cache"
echo [OK] Directories ready.
echo.

echo [6/7] Verifying installation...
"%VENV_PY%" -c "import torch, torchaudio, numpy, soundfile, stable_whisper, whisper; import importlib.metadata as m; print('[OK] torch', torch.__version__); print('[OK] torchaudio', torchaudio.__version__); print('[OK] numpy', numpy.__version__); print('[OK] stable-ts', m.version('stable-ts')); print('[OK] openai-whisper', m.version('openai-whisper')); print('[OK] CUDA:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"
if errorlevel 1 (
    echo [ERROR] Stable-TS import verification failed.
    pause
    exit /b 1
)
"%VENV_PY%" -m pip check
if errorlevel 1 (
    echo [ERROR] pip check reported dependency conflicts.
    pause
    exit /b 1
)
echo.

echo [7/7] Writing installation marker...
type nul > "%MARKER%"
type nul > "%VENV_DIR%\.stable_ts_ok"
echo [OK] Installation marker written.
echo.

echo ============================================================
echo Stable-TS Forced Alignment is ready.
echo GPU: !GPU_NAME!
echo CUDA driver version: !CUDA_VER!
echo Venv: %VENV_DIR%
echo Stable-TS: 2.19.1
echo Default model: small
echo Whisper checkpoints are downloaded on first use into models\stable_ts.
echo ============================================================
echo.
echo [NOTE] Stable-TS uses OpenAI Whisper checkpoints, not WhisperX alignment models.
echo [NOTE] A selected Whisper checkpoint is downloaded on first use by Stable-TS.
echo.
pause
endlocal
exit /b 0

:cancel
echo Installation cancelled.
endlocal
exit /b 0
