@echo off
setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul
title SaruLab Sidon - Runtime Installer

for %%I in ("%~dp0..\..") do set "APP_ROOT=%%~fI"
set "VENV_DIR=%APP_ROOT%\venvs\venv_audio_sidon"
set "MODEL_DIR=%APP_ROOT%\models\audio_enhancement\sidon"
set "RUNTIME_DIR=%APP_ROOT%\models\audio_enhancement\sidon_runtime"
set "STATE_DIR=%APP_ROOT%\state"
set "CRISP_VERSION=v0.8.55"
set "CRISP_CUDA_URL=https://github.com/CrispStrobe/CrispASR/releases/download/%CRISP_VERSION%/crispasr-windows-x86_64-cuda.zip"
set "CRISP_CPU_URL=https://github.com/CrispStrobe/CrispASR/releases/download/%CRISP_VERSION%/crispasr-windows-x86_64-cpu.zip"
set "CRISP_ARCHIVE=%TEMP%\crispasr_sidon_%RANDOM%.zip"
set "GPU_FOUND=0"
set "CUDA_RUNTIME=0"
set "PY_LAUNCHER="

del "%STATE_DIR%\audio_enhancement_sidon.ok" >nul 2>&1

:banner
cls
echo ============================================================
echo SaruLab Sidon v0.1 - GGUF Runtime Installer
echo Multilingual speech restoration - 16 kHz to 48 kHz
echo ============================================================
echo.
echo GGUF weights are NOT downloaded during installation.
echo Choose Q8_0, Q6_K, Q4_K or F16 in the Audio Enhancement panel.
echo Only the selected variant is downloaded on first processing.
echo.

:python_check
py -3.12 --version >nul 2>&1
if not errorlevel 1 set "PY_LAUNCHER=py -3.12"
if not defined PY_LAUNCHER (
    py -3.11 --version >nul 2>&1
    if not errorlevel 1 set "PY_LAUNCHER=py -3.11"
)
if not defined PY_LAUNCHER (
    echo [ERROR] Python 3.11 or 3.12 is required.
    echo Install Python and enable the Windows py launcher.
    pause
    exit /b 1
)
for /f "tokens=2" %%V in ('%PY_LAUNCHER% --version 2^>^&1') do set "PY_VERSION=%%V"
echo Selected Python: !PY_VERSION!
echo.

:venv_setup
echo [1/3] Creating the Sidon virtual environment...
if exist "%VENV_DIR%" rmdir /s /q "%VENV_DIR%"
%PY_LAUNCHER% -m venv "%VENV_DIR%"
if errorlevel 1 goto :venv_error
if not exist "%VENV_DIR%\Scripts\python.exe" goto :venv_error
set "PYTHON=%VENV_DIR%\Scripts\python.exe"
"%PYTHON%" -m pip install --upgrade pip setuptools wheel
if errorlevel 1 goto :install_error
"%PYTHON%" -m pip install "numpy==1.26.4" "scipy==1.15.3" "soundfile==0.13.1"
if errorlevel 1 goto :install_error
if not exist "%MODEL_DIR%" mkdir "%MODEL_DIR%"
echo [OK] Python environment is ready.
echo.

:gpu_detect
echo [2/3] Detecting NVIDIA GPU...
nvidia-smi >nul 2>&1
if not errorlevel 1 (
    set "GPU_FOUND=1"
    echo [OK] NVIDIA GPU detected. Downloading the self-contained CUDA runtime.
) else (
    echo [INFO] No NVIDIA GPU detected. Downloading the CPU runtime.
)
echo.

:runtime_download
echo [3/3] Downloading CrispASR runtime...
if "!GPU_FOUND!"=="1" (
    curl.exe -L --fail --retry 3 --progress-bar -o "%CRISP_ARCHIVE%" "%CRISP_CUDA_URL%"
    if errorlevel 1 (
        echo [WARNING] CUDA runtime download failed. Falling back to the CPU runtime.
        del "%CRISP_ARCHIVE%" >nul 2>&1
        curl.exe -L --fail --retry 3 --progress-bar -o "%CRISP_ARCHIVE%" "%CRISP_CPU_URL%"
        if errorlevel 1 goto :download_error
    ) else (
        set "CUDA_RUNTIME=1"
    )
) else (
    curl.exe -L --fail --retry 3 --progress-bar -o "%CRISP_ARCHIVE%" "%CRISP_CPU_URL%"
    if errorlevel 1 goto :download_error
)

:runtime_extract
if exist "%RUNTIME_DIR%" rmdir /s /q "%RUNTIME_DIR%"
mkdir "%RUNTIME_DIR%" 2>nul
powershell -NoProfile -ExecutionPolicy Bypass -Command "Expand-Archive -LiteralPath '%CRISP_ARCHIVE%' -DestinationPath '%RUNTIME_DIR%' -Force"
if errorlevel 1 goto :extract_error
del "%CRISP_ARCHIVE%" >nul 2>&1
set "CRISP_EXE="
for /r "%RUNTIME_DIR%" %%F in (crispasr.exe) do if not defined CRISP_EXE set "CRISP_EXE=%%~fF"
if not defined CRISP_EXE goto :extract_error
if not exist "%STATE_DIR%" mkdir "%STATE_DIR%"
>"%STATE_DIR%\audio_enhancement_sidon.ok" echo Runtime installed

echo.
echo ============================================================
echo Sidon runtime installation complete.
echo.
echo Python      : !PY_VERSION!
if "!CUDA_RUNTIME!"=="1" (
    echo Runtime     : CrispASR %CRISP_VERSION% - NVIDIA CUDA with CPU fallback
) else (
    echo Runtime     : CrispASR %CRISP_VERSION% - CPU
)
echo Environment : %VENV_DIR%
echo Runtime     : %RUNTIME_DIR%
echo Model files : Downloaded on first use, selected in the application
echo ============================================================
echo.
pause
exit /b 0

:venv_error
echo [ERROR] Could not create the Sidon virtual environment.
goto :failed

:install_error
echo [ERROR] Could not install Sidon Python dependencies.
goto :failed

:download_error
echo [ERROR] Could not download the CrispASR runtime.
goto :failed

:extract_error
echo [ERROR] Could not extract CrispASR or crispasr.exe is missing.
goto :failed

:failed
del "%CRISP_ARCHIVE%" >nul 2>&1
echo.
echo Sidon runtime installation failed.
pause
exit /b 1
