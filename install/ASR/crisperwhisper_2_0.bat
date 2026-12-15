@echo off
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
if not defined APP_ROOT set "APP_ROOT=%~dp0..\..\"
set "VENV_NAME=venv_crisperwhisper_2_0"
set "VENV_DIR=%APP_ROOT%\venvs\%VENV_NAME%"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"
set "CONSTRAINTS=%TEMP%\crisperwhisper_2_0_constraints.txt"
set "STATE_DIR=%APP_ROOT%\state"
set "MARKER=%STATE_DIR%\crisperwhisper_2_0.ok"
set "MODEL_REPO=nyralabs/CrisperWhisper2.0_large"
set "MODEL_DIR=%APP_ROOT%\models\crisperwhisper_2_0_large"
set "VENV_MODE=%~1"

echo ============================================================
echo CrisperWhisper 2.0 Large - Installation
echo ============================================================
echo.
echo IMPORTANT LICENSE NOTICE:
echo The standard model weights use Nyra Health's Non-Commercial Research License.
echo Commercial use requires a separate commercial license from Nyra Health.
echo Check the model card and LICENSE.md for the applicable usage terms.
echo.
call "%~dp0..\_common.bat" find_python
if errorlevel 1 (
    echo [ERROR] Python 3.12 or 3.13 is required.
    pause
    exit /b 1
)
echo [OK] Python !PYVER! (!PY_CMD!)
echo.
echo Detecting NVIDIA GPU...
call "%~dp0..\_common.bat" detect_torch
echo [OK] GPU: !GPU_NAME!
echo [OK] CUDA: !CUDA_VER!
echo [OK] PyTorch index: !TORCH_INDEX!
echo.
call "%~dp0..\_common.bat" prepare_venv "%VENV_DIR%" "%VENV_PY%" "CrisperWhisper 2.0 Large" "!VENV_MODE!"
if errorlevel 2 goto :cancel
if errorlevel 1 (echo [ERROR] Could not prepare CrisperWhisper environment.& pause& exit /b 1)
if not exist "%STATE_DIR%" mkdir "%STATE_DIR%"
if exist "%MARKER%" del /q "%MARKER%"
echo.
echo [1/6] Upgrading pip, setuptools and wheel...
"%VENV_PY%" -m pip install --upgrade pip setuptools wheel
if errorlevel 1 (echo [ERROR] pip upgrade failed.& pause& exit /b 1)
echo.
echo [2/6] Installing PyTorch and torchaudio...
"%VENV_PY%" -m pip install torch torchaudio --index-url !TORCH_INDEX!
if errorlevel 1 (echo [ERROR] PyTorch installation failed.& pause& exit /b 1)
"%VENV_PY%" -m pip freeze | findstr /b /i /c:"torch==" /c:"torchaudio==" > "%CONSTRAINTS%"
type "%CONSTRAINTS%"
echo.
echo [3/6] Installing CrisperWhisper 2.1.0 Transformers backend...
"%VENV_PY%" -m pip install "crisperwhisper[transformers]==2.1.0" -c "%CONSTRAINTS%"
if errorlevel 1 (echo [ERROR] CrisperWhisper package installation failed.& pause& exit /b 1)
echo.
echo [4/6] Installing audio dependencies...
"%VENV_PY%" -m pip install soundfile scipy huggingface_hub -c "%CONSTRAINTS%"
if errorlevel 1 (echo [ERROR] Audio dependency installation failed.& pause& exit /b 1)
echo.
echo [5/6] Verifying package imports...
"%VENV_PY%" -c "import torch, transformers, crisperwhisper; from crisperwhisper import CrisperWhisperModel; print('[OK] torch',torch.__version__,'| transformers',transformers.__version__); print('[OK] CrisperWhisperModel import')"
if errorlevel 1 (echo [ERROR] CrisperWhisper import verification failed.& pause& exit /b 1)
"%VENV_PY%" -m pip check
if errorlevel 1 (echo [ERROR] pip check found dependency conflicts.& pause& exit /b 1)
echo.
echo [6/6] Downloading %MODEL_REPO%...
if not exist "%MODEL_DIR%" mkdir "%MODEL_DIR%"
set "MODEL_REPO=%MODEL_REPO%"
set "MODEL_DIR=%MODEL_DIR%"
"%VENV_PY%" -c "import os; from huggingface_hub import snapshot_download; p=snapshot_download(repo_id=os.environ['MODEL_REPO'],local_dir=os.environ['MODEL_DIR']); print('[OK] Model files:',p)"
if errorlevel 1 (echo [ERROR] Model download failed. Re-run this installer to resume.& pause& exit /b 1)
if not exist "%MODEL_DIR%\config.json" (echo [ERROR] Model download incomplete: config.json missing.& pause& exit /b 1)
dir /b "%MODEL_DIR%\*.safetensors" >nul 2>&1
if errorlevel 1 (echo [ERROR] Model download incomplete: no safetensors weights found.& pause& exit /b 1)
type nul > "%MARKER%"
echo [OK] Installation marker written.
echo.
echo ============================================================
echo CrisperWhisper 2.0 Large is ready.
echo Venv: %VENV_DIR%
echo Model: %MODEL_DIR%
echo Backend: Transformers / PyTorch
echo Forced alignment: model.forced_align, attention timing
echo ============================================================
echo.
pause
endlocal
exit /b 0

:cancel
echo Installation cancelled.
endlocal
exit /b 0
