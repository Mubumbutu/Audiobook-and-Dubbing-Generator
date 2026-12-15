@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"
chcp 65001 >nul
if not defined APP_ROOT set "APP_ROOT=%~dp0..\..\"
set "WSL_DISTRO=Ubuntu"
set "MODEL_CARD=omniASR_CTC_1B_v2"
set "VENV_PYBIN=$HOME/omnilingual_asr/venv/bin/python"
set "STATE_DIR=%APP_ROOT%\state"
set "MARKER=%STATE_DIR%\omnilingual_wsl.ok"
set "CHK_PYTHON=%TEMP%\omni_check_python.py"
set "CHK_COMPAT=%TEMP%\omni_check_compat.py"
set "CHK_MODEL=%TEMP%\omni_check_model.py"
set "GPU_OK=0"

echo ============================================================
echo Omnilingual ASR - multilingual audio verification (WSL2)
echo ============================================================
echo.
echo This installer creates a separate Python environment inside WSL2
echo ^(~/omnilingual_asr/venv in the %WSL_DISTRO% distribution^).
echo It does not touch the WhisperX, Demucs or Higgs TTS 3 installations.
echo.

if exist "%MARKER%" del "%MARKER%" >nul 2>&1
if exist "%APP_ROOT%\models\.omnilingual_wsl_ok" del /q "%APP_ROOT%\models\.omnilingual_wsl_ok" >nul 2>&1
if not exist "%STATE_DIR%" mkdir "%STATE_DIR%"
if not exist "%APP_ROOT%\models" mkdir "%APP_ROOT%\models"

echo [1/9] Checking WSL2...
where wsl >nul 2>&1
if errorlevel 1 (
    echo [ERROR] The 'wsl' command was not found. Update Windows and run this installer again.
    pause & exit /b 1
)
wsl --status >nul 2>&1
if not errorlevel 1 goto :WSL_OK

echo [INFO] WSL2 is not installed yet.
net session >nul 2>&1
if errorlevel 1 (
    echo [INFO] Relaunching this installer with Administrator rights...
    powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
    echo A new Administrator window was opened. You can close this window.
    pause
    exit /b 0
)
echo [INFO] Installing WSL2 and %WSL_DISTRO%...
wsl --install -d %WSL_DISTRO% --no-launch
if errorlevel 1 (
    echo [ERROR] 'wsl --install' failed. Try in an Administrator PowerShell: wsl --install -d %WSL_DISTRO%
    pause & exit /b 1
)
echo ============================================================
echo [OK] WSL2 and %WSL_DISTRO% installed. A RESTART is required.
echo After restarting, run install.bat again and choose Install Tools -> ASR -> Omnilingual ASR.
echo ============================================================
pause
endlocal
exit /b 0
exit /b 0

:WSL_OK
echo [OK] WSL2 is available
echo.

echo [2/9] Checking WSL distribution %WSL_DISTRO%...
wsl -d %WSL_DISTRO% -- true >nul 2>&1
if not errorlevel 1 goto :DISTRO_OK

echo [INFO] Distribution %WSL_DISTRO% is not reachable yet.
net session >nul 2>&1
if errorlevel 1 (
    echo [INFO] Relaunching this installer with Administrator rights...
    powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
    echo A new Administrator window was opened. You can close this window.
    pause
    exit /b 0
)
wsl --install -d %WSL_DISTRO% 2>nul
wsl -d %WSL_DISTRO% -- true >nul 2>&1
if not errorlevel 1 goto :DISTRO_OK
echo [INFO] %WSL_DISTRO% needs a one-time first launch to create a Linux user.
echo Follow the prompts, type 'exit' when done, then run this installer again.
wsl -d %WSL_DISTRO%
pause
exit /b 0

:DISTRO_OK
echo [OK] Distribution %WSL_DISTRO% is registered
echo.

echo [3/9] Checking NVIDIA GPU passthrough inside WSL2...
wsl -d %WSL_DISTRO% -- bash -lc "nvidia-smi >/dev/null 2>&1"
if errorlevel 1 goto :GPU_MISSING
set "GPU_OK=1"
echo [OK] GPU detected inside WSL2:
wsl -d %WSL_DISTRO% -- bash -lc "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader"
goto :GPU_DONE

:GPU_MISSING
echo [WARNING] nvidia-smi failed inside WSL2.
echo   - Install an up-to-date NVIDIA driver on Windows ^(no Linux driver inside WSL2^)
echo   - Run: wsl --update
echo Without a GPU Omnilingual ASR will run on CPU and will be slow.
set /p CPU_OK="Continue with CPU only? [y/N]: "
if /i not "!CPU_OK!"=="y" (
    echo Aborted.
    pause & exit /b 1
)

:GPU_DONE
echo.

echo [4/9] Installing system packages in WSL2...
wsl -d %WSL_DISTRO% -u root -- bash -lc "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends python3 python3-venv python3-pip libsndfile1 ca-certificates"
if errorlevel 1 (
    echo [ERROR] Installing system packages failed. Check your internet connection.
    pause & exit /b 1
)
echo [OK] System packages installed
echo.

echo [5/9] Preparing the isolated Python 3.11 venv in WSL2...
wsl -d %WSL_DISTRO% -- bash -lc "test -x $HOME/omnilingual_asr/venv/bin/python"
if not errorlevel 1 (
    echo [OK] Existing Omnilingual venv found - keeping it.
) else (
    wsl -d %WSL_DISTRO% -- bash -lc "mkdir -p $HOME/omnilingual_asr && rm -rf $HOME/omnilingual_asr/bootstrap && python3 -m venv $HOME/omnilingual_asr/bootstrap"
    if errorlevel 1 (
        echo [ERROR] Failed to create the bootstrap environment.
        pause & exit /b 1
    )
    wsl -d %WSL_DISTRO% -- bash -lc "$HOME/omnilingual_asr/bootstrap/bin/python -m pip install --quiet uv"
    if errorlevel 1 (
        echo [ERROR] Failed to install uv.
        pause & exit /b 1
    )
    wsl -d %WSL_DISTRO% -- bash -lc "$HOME/omnilingual_asr/bootstrap/bin/uv venv --seed --python 3.11 $HOME/omnilingual_asr/venv"
    if errorlevel 1 (
        echo [ERROR] Failed to create the Python 3.11 venv. Check your internet connection.
        pause & exit /b 1
    )
    wsl -d %WSL_DISTRO% -- bash -lc "rm -rf $HOME/omnilingual_asr/bootstrap"
    echo [OK] Python 3.11 venv created.
)
echo.

echo [6/9] Installing omnilingual-asr ^(pulls fairseq2 and a matching PyTorch; several GB^)...
wsl -d %WSL_DISTRO% -- bash -lc "%VENV_PYBIN% -m pip install --upgrade pip setuptools wheel"
if errorlevel 1 (
    echo [ERROR] pip upgrade failed.
    pause & exit /b 1
)
wsl -d %WSL_DISTRO% -- bash -lc "%VENV_PYBIN% -m pip install omnilingual-asr==0.2.0 torch==2.8.0 torchaudio==2.8.0 pyarrow==20.0.0 soundfile"
if errorlevel 1 (
    echo [ERROR] omnilingual-asr installation failed.
    pause & exit /b 1
)
echo [OK] packages installed
wsl -d %WSL_DISTRO% -- bash -lc "%VENV_PYBIN% -m pip check"
if errorlevel 1 (
    echo [ERROR] pip check reported dependency conflicts.
    pause & exit /b 1
)
echo.

echo [7/9] Verifying Python, PyTorch and fairseq2 compatibility...
>"%CHK_COMPAT%" echo import sys
>>"%CHK_COMPAT%" echo import importlib.metadata as md
>>"%CHK_COMPAT%" echo if sys.version_info[:2] not in ((3, 10), (3, 11), (3, 12)):
>>"%CHK_COMPAT%" echo     print("[ERROR] Unsupported Python", sys.version.split()[0])
>>"%CHK_COMPAT%" echo     sys.exit(2)
>>"%CHK_COMPAT%" echo print("[OK] Python", sys.version.split()[0])
>>"%CHK_COMPAT%" echo try:
>>"%CHK_COMPAT%" echo     import torch
>>"%CHK_COMPAT%" echo except Exception as exc:
>>"%CHK_COMPAT%" echo     print("[ERROR] torch import failed:", exc)
>>"%CHK_COMPAT%" echo     sys.exit(3)
>>"%CHK_COMPAT%" echo print("[OK] torch", torch.__version__, "CUDA build", torch.version.cuda)
>>"%CHK_COMPAT%" echo cuda_ok = torch.cuda.is_available()
>>"%CHK_COMPAT%" echo print("[OK] torch.cuda.is_available:", cuda_ok)
>>"%CHK_COMPAT%" echo try:
>>"%CHK_COMPAT%" echo     import fairseq2n
>>"%CHK_COMPAT%" echo     import fairseq2
>>"%CHK_COMPAT%" echo except Exception as exc:
>>"%CHK_COMPAT%" echo     print("[ERROR] fairseq2 import failed:", exc)
>>"%CHK_COMPAT%" echo     sys.exit(5)
>>"%CHK_COMPAT%" echo print("[OK] fairseq2", md.version("fairseq2"), "fairseq2n", md.version("fairseq2n"))
>>"%CHK_COMPAT%" echo print("[OK] omnilingual-asr", md.version("omnilingual-asr"), "torchaudio", md.version("torchaudio"))
>>"%CHK_COMPAT%" echo if md.version("omnilingual-asr").startswith("0.1"):
>>"%CHK_COMPAT%" echo     print("[ERROR] omnilingual-asr 0.2.0 or newer is required for the v2 model cards")
>>"%CHK_COMPAT%" echo     sys.exit(7)
>>"%CHK_COMPAT%" echo try:
>>"%CHK_COMPAT%" echo     from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline
>>"%CHK_COMPAT%" echo except Exception as exc:
>>"%CHK_COMPAT%" echo     print("[ERROR] omnilingual_asr import failed:", exc)
>>"%CHK_COMPAT%" echo     sys.exit(6)
>>"%CHK_COMPAT%" echo print("[OK] omnilingual_asr pipeline import")
>>"%CHK_COMPAT%" echo if len(sys.argv) == 2 and sys.argv[1] == "1" and not cuda_ok:
>>"%CHK_COMPAT%" echo     sys.exit(4)
wsl -d %WSL_DISTRO% -- bash -lc "%VENV_PYBIN% - %GPU_OK%" < "%CHK_COMPAT%"
set COMPAT_RC=!errorlevel!
if "!COMPAT_RC!"=="4" (
    echo [WARNING] A GPU is present in WSL2 but PyTorch in the venv cannot use it.
    echo           Omnilingual ASR will run on CPU. Run 'wsl --update' and update the Windows NVIDIA driver.
) else if not "!COMPAT_RC!"=="0" (
    echo [ERROR] Compatibility check failed with code !COMPAT_RC!.
    echo The installed PyTorch does not match the fairseq2 native library, or an import failed.
    echo Check the fairseq2 version compatibility table and reinstall.
    pause & exit /b 1
)
echo.

echo [8/9] Downloading the model %MODEL_CARD% and running an end-to-end test...
>"%CHK_MODEL%" echo import os
>>"%CHK_MODEL%" echo import tempfile
>>"%CHK_MODEL%" echo import numpy as np
>>"%CHK_MODEL%" echo import soundfile as sf
>>"%CHK_MODEL%" echo from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline
>>"%CHK_MODEL%" echo path = os.path.join(tempfile.gettempdir(), "omni_install_test.wav")
>>"%CHK_MODEL%" echo sf.write(path, np.zeros(16000, dtype="float32"), 16000)
>>"%CHK_MODEL%" echo pipeline = ASRInferencePipeline(model_card="%MODEL_CARD%")
>>"%CHK_MODEL%" echo out = pipeline.transcribe([path], batch_size=1)
>>"%CHK_MODEL%" echo os.remove(path)
>>"%CHK_MODEL%" echo print("[OK] model loaded and test transcription finished:", len(out), "result")
wsl -d %WSL_DISTRO% -- bash -lc "%VENV_PYBIN% -" < "%CHK_MODEL%"
if errorlevel 1 (
    echo [ERROR] Model download or the test transcription failed.
    echo Check your internet connection, free disk space and GPU memory, then run this installer again.
    pause & exit /b 1
)
echo.

echo [9/9] Writing installation marker...
type nul > "%MARKER%"
type nul > "%APP_ROOT%\models\.omnilingual_wsl_ok"
del "%CHK_PYTHON%" "%CHK_COMPAT%" "%CHK_MODEL%" >nul 2>&1
echo [OK] Marker written
echo.

echo ============================================================
echo Omnilingual ASR is ready to use.
echo WSL distro : %WSL_DISTRO%
echo Venv       : ~/omnilingual_asr/venv ^(inside WSL2^)
echo Model      : %MODEL_CARD%
Other Omnilingual model cards are downloaded by the WSL runtime when first selected.
echo In the app: Audio Verification -^> select Omnilingual ASR and a model.
echo ============================================================
pause
endlocal
exit /b 0
