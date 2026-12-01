@echo off
if /i "%~1"=="find_python" goto :find_python
if /i "%~1"=="detect_torch" goto :detect_torch
if /i "%~1"=="prepare_venv" goto :prepare_venv
exit /b 2

:find_python
set "PY_CMD="
set "PYVER="
for %%V in (3.12 3.13) do (
    if not defined PY_CMD (
        py -%%V --version >nul 2>&1
        if not errorlevel 1 set "PY_CMD=py -%%V"
    )
)
if not defined PY_CMD exit /b 1
for /f "tokens=2 delims= " %%V in ('!PY_CMD! --version 2^>^&1') do set "PYVER=%%V"
if not defined PYVER exit /b 1
exit /b 0

:detect_torch
set "TORCH_INDEX=https://download.pytorch.org/whl/cpu"
set "GPU_NAME=CPU"
set "CUDA_VER=0.0"
set "CUDA_MAJOR=0"
set "CUDA_MINOR=0"

REM Check NVIDIA driver availability
nvidia-smi >nul 2>&1
if errorlevel 1 exit /b 0

REM Detect GPU name using nvidia-smi -L
REM Compatible with older NVIDIA drivers
for /f "tokens=2 delims=:" %%G in ('nvidia-smi -L 2^>nul') do (
    if "!GPU_NAME!"=="CPU" (
        for /f "tokens=1 delims=(" %%N in ("%%G") do set "GPU_NAME=%%N"
        for /f "tokens=* delims= " %%T in ("!GPU_NAME!") do set "GPU_NAME=%%T"
    )
)

REM Detect CUDA version supported by NVIDIA driver
for /f "tokens=3 delims=:" %%A in ('nvidia-smi 2^>nul ^| findstr /i "CUDA Version"') do (
    for /f "tokens=1" %%B in ("%%A") do set "CUDA_VER=%%B"
)

REM Split CUDA version
for /f "tokens=1,2 delims=." %%A in ("!CUDA_VER!") do (
    set "CUDA_MAJOR=%%A"
    set "CUDA_MINOR=%%B"
)

REM Select PyTorch 2.11.0 CUDA wheel index
if !CUDA_MAJOR! GEQ 13 (
    set "TORCH_INDEX=https://download.pytorch.org/whl/cu130"
) else if !CUDA_MAJOR! EQU 12 (
    if !CUDA_MINOR! GEQ 8 (
        set "TORCH_INDEX=https://download.pytorch.org/whl/cu128"
    ) else if !CUDA_MINOR! GEQ 6 (
        set "TORCH_INDEX=https://download.pytorch.org/whl/cu126"
    )
)

exit /b 0

:prepare_venv
set "TARGET_VENV=%~2"
set "TARGET_PY=%~3"
set "TARGET_LABEL=%~4"
set "TARGET_MODE=%~5"

if not defined PY_CMD exit /b 1
if not defined APP_ROOT exit /b 1

if /i "!TARGET_MODE!"=="clean" goto :remove_venv
if /i "!TARGET_MODE!"=="keep" goto :keep_venv

if exist "!TARGET_PY!" (
    echo.
    echo Existing environment found: !TARGET_LABEL!
    echo   [1] Repair/update packages and keep this environment
    echo   [2] Remove and create a clean environment
    echo   [0] Cancel
    set "VENV_ACTION="
    set /p "VENV_ACTION=Choose [1/2/0]: "
    if "!VENV_ACTION!"=="0" exit /b 2
    if "!VENV_ACTION!"=="2" goto :remove_venv
    if not "!VENV_ACTION!"=="1" (
        echo [ERROR] Invalid choice.
        exit /b 2
    )
    echo [OK] Keeping existing environment for repair/update.
    exit /b 0
)

if exist "!TARGET_VENV!" (
    echo [WARNING] Incomplete environment detected. Removing it before recreation.
    rmdir /s /q "!TARGET_VENV!"
    if exist "!TARGET_VENV!" exit /b 1
)
if not exist "%APP_ROOT%\venvs" mkdir "%APP_ROOT%\venvs"
!PY_CMD! -m venv "!TARGET_VENV!"
if errorlevel 1 exit /b 1
if not exist "!TARGET_PY!" exit /b 1
echo [OK] Environment created: !TARGET_VENV!
exit /b 0

:remove_venv
if exist "!TARGET_VENV!" rmdir /s /q "!TARGET_VENV!"
if exist "!TARGET_VENV!" exit /b 1
if not exist "%APP_ROOT%\venvs" mkdir "%APP_ROOT%\venvs"
!PY_CMD! -m venv "!TARGET_VENV!"
if errorlevel 1 exit /b 1
if not exist "!TARGET_PY!" exit /b 1
echo [OK] Clean environment created: !TARGET_VENV!
exit /b 0

:keep_venv
if exist "!TARGET_PY!" (
    echo [OK] Keeping existing environment for repair/update.
    exit /b 0
)
if exist "!TARGET_VENV!" rmdir /s /q "!TARGET_VENV!"
if exist "!TARGET_VENV!" exit /b 1
if not exist "%APP_ROOT%\venvs" mkdir "%APP_ROOT%\venvs"
!PY_CMD! -m venv "!TARGET_VENV!"
if errorlevel 1 exit /b 1
if not exist "!TARGET_PY!" exit /b 1
echo [OK] Environment created: !TARGET_VENV!
exit /b 0
