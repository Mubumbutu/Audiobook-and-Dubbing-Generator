@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
if not defined APP_ROOT set "APP_ROOT=%~dp0..\..\"
set "VENV_NAME=venv_moss"
set "VENV_DIR=%APP_ROOT%\venvs\%VENV_NAME%"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"
set "CONSTRAINTS=%TEMP%\moss_constraints.txt"
set "STATE_DIR=%APP_ROOT%\state"
set "MARKER=%STATE_DIR%\moss.ok"
set "MOSS_REPO=OpenMOSS-Team/MOSS-Transcribe-Diarize"
set "MOSS_DIR=%APP_ROOT%\models\moss_transcribe_diarize"
set "MOSS_PKG=https://github.com/OpenMOSS/MOSS-Transcribe-Diarize/archive/refs/heads/main.zip"
set "MOSS_MODE=both"
set "VENV_MODE="
:parse_args
if "%~1"=="" goto :args_done
if /i "%~1"=="--mode" set "MOSS_MODE=%~2" & shift & shift & goto :parse_args
if /i "%~1"=="clean" set "VENV_MODE=clean" & shift & goto :parse_args
if /i "%~1"=="keep" set "VENV_MODE=keep" & shift & goto :parse_args
echo [ERROR] Unknown argument: %~1
exit /b 2
:args_done
if /i not "!MOSS_MODE!"=="asr" if /i not "!MOSS_MODE!"=="diarize" if /i not "!MOSS_MODE!"=="both" (
    echo [ERROR] Invalid --mode "!MOSS_MODE!". Use asr, diarize or both.
    exit /b 2
)
echo ============================================================
echo MOSS-Transcribe-Diarize 0.9B - Installation ^(mode: !MOSS_MODE!^)
echo ============================================================
echo.
call "%~dp0..\_common.bat" find_python
if errorlevel 1 (
    echo [ERROR] Python 3.12 or 3.13 is required for MOSS-Transcribe-Diarize.
    echo Download Python 3.12 from https://www.python.org/downloads/
    echo Remember to check "Add Python to PATH"!
    pause & exit /b 1
)
echo [OK] Python !PYVER! (!PY_CMD!)
echo.
echo Detecting NVIDIA GPU...
call "%~dp0..\_common.bat" detect_torch
echo [OK] GPU: !GPU_NAME!
echo [OK] CUDA: !CUDA_VER!
echo [OK] Selected Wheel Index: !TORCH_INDEX!
echo.
call "%~dp0..\_common.bat" prepare_venv "%VENV_DIR%" "%VENV_PY%" "MOSS-Transcribe-Diarize" "!VENV_MODE!"
if errorlevel 2 goto :cancel
if errorlevel 1 ( echo [ERROR] Could not prepare the MOSS environment. & pause & exit /b 1 )
if not exist "%STATE_DIR%" mkdir "%STATE_DIR%"
if exist "%MARKER%" del /q "%MARKER%"
echo.
echo [1/6] Upgrading pip, setuptools, wheel...
"%VENV_PY%" -m pip install --upgrade pip setuptools wheel --quiet
if errorlevel 1 ( echo [ERROR] pip upgrade failed. & pause & exit /b 1 )
echo [OK] pip upgraded
echo.
echo [2/6] Installing PyTorch (!TORCH_INDEX!, may take several minutes)...
"%VENV_PY%" -m pip install torch torchaudio --index-url !TORCH_INDEX!
if errorlevel 1 ( echo [ERROR] PyTorch installation failed. & pause & exit /b 1 )
"%VENV_PY%" -m pip freeze | findstr /b /i /c:"torch==" /c:"torchaudio==" > "%CONSTRAINTS%"
type "%CONSTRAINTS%"
echo [OK] PyTorch installed
echo.
echo [3/6] Installing moss_transcribe_diarize and transformers...
"%VENV_PY%" -m pip install "%MOSS_PKG%" -c "%CONSTRAINTS%"
if errorlevel 1 ( echo [ERROR] moss_transcribe_diarize installation failed. & pause & exit /b 1 )
"%VENV_PY%" -m pip install huggingface_hub soundfile scipy librosa -c "%CONSTRAINTS%" --quiet
if errorlevel 1 ( echo [ERROR] Audio libraries installation failed. & pause & exit /b 1 )
echo [OK] moss_transcribe_diarize installed
echo.
echo [4/6] Verifying installation...
"%VENV_PY%" -c "import torch; print('[OK] torch', torch.__version__, '| CUDA:', torch.cuda.is_available())"
if errorlevel 1 ( echo [ERROR] PyTorch verification failed. & pause & exit /b 1 )
"%VENV_PY%" -c "import torch, transformers; from transformers import AutoModelForCausalLM, AutoProcessor; print('[OK] transformers', transformers.__version__)"
if errorlevel 1 ( echo [ERROR] transformers import failed. & pause & exit /b 1 )
"%VENV_PY%" -c "import torch; from moss_transcribe_diarize import parse_transcript; from moss_transcribe_diarize.inference_utils import build_transcription_messages, generate_transcription, resolve_device; print('[OK] moss_transcribe_diarize')"
if errorlevel 1 ( echo [ERROR] moss_transcribe_diarize import failed. & pause & exit /b 1 )
"%VENV_PY%" -m pip check
if errorlevel 1 echo [WARNING] pip check reported dependency problems.
echo.
echo [5/6] HuggingFace token...
if not defined HF_TOKEN if exist "%APP_ROOT%\.hf_token" set /p HF_TOKEN=<"%APP_ROOT%\.hf_token"
if defined HF_TOKEN (
    set "HUGGING_FACE_HUB_TOKEN=!HF_TOKEN!"
    echo [OK] Using the saved HuggingFace token
) else (
    echo [INFO] No HuggingFace token found. The model is public, downloading anonymously.
)
echo.
echo [6/6] Downloading model %MOSS_REPO% (~1.9 GB)...
if not exist "%MOSS_DIR%" mkdir "%MOSS_DIR%"
"%VENV_PY%" -c "import os; from huggingface_hub import snapshot_download; p = snapshot_download(repo_id=os.environ['MOSS_REPO'], local_dir=os.environ['MOSS_DIR']); print('[OK] Model files:', p)"
if errorlevel 1 ( echo [ERROR] Model download failed. Re-run this installer to resume. & pause & exit /b 1 )
if not exist "%MOSS_DIR%\config.json" ( echo [ERROR] Model download incomplete: config.json missing. & pause & exit /b 1 )
type nul > "%MARKER%"
echo [OK] Installation marker written
echo.
echo ============================================================
if /i "!MOSS_MODE!"=="asr" echo MOSS-Transcribe-Diarize ASR is ready to use.
if /i "!MOSS_MODE!"=="diarize" echo MOSS-Transcribe-Diarize speaker diarization is ready to use.
if /i "!MOSS_MODE!"=="both" echo MOSS-Transcribe-Diarize ASR and speaker diarization are ready to use.
echo GPU: !GPU_NAME!
echo CUDA: !CUDA_VER!
echo Venv: %VENV_DIR%
echo Model: %MOSS_DIR%
echo The environment and the model are shared by MOSS ASR and MOSS diarization.
echo Run start.bat to launch the application.
echo ============================================================
echo.
pause
endlocal
exit /b 0

:cancel
echo Installation cancelled.
endlocal
exit /b 0
