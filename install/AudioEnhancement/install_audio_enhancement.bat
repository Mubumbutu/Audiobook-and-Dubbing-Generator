@echo off
setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul
for %%I in ("%~dp0..\..") do set "APP_ROOT=%%~fI"
set "INSTALL_DIR=%~dp0"
set "REGISTRY=%INSTALL_DIR%audio_enhancement_registry.txt"

if not exist "%REGISTRY%" (
    echo [ERROR] Audio enhancement registry not found:
    echo "%REGISTRY%"
    pause
    exit /b 1
)

:menu
cls
echo ============================================================
echo Audio Enhancement - Model Installer
echo ============================================================
echo.
echo   [1] NVIDIA RE-USE shared Windows environment
echo       Real-time RE-USE + NemotronLabs RE-USE (PyTorch CUDA)
echo   [2] AudioSRONNX LAVASR dedicated Windows environment
echo       Bandwidth extension to 48 kHz (ONNX Runtime with automatic CUDA / CPU)
echo   [3] SaruLab Sidon v0.1 (GGUF)
echo       Multilingual speech restoration (CrispASR automatic CUDA / CPU)
echo       Select precision in the app; the chosen GGUF downloads on first use
echo   [4] MossFormer2 SR 48K (ONNX)
echo       Speech super-resolution (ONNX Runtime automatic CUDA / CPU)
echo.
echo   [0] Back
echo.
set "CHOICE="
set /p "CHOICE=Choose a model environment: "

if "!CHOICE!"=="0" exit /b 0
if "!CHOICE!"=="1" call "%INSTALL_DIR%re-use.bat"
if "!CHOICE!"=="2" call "%INSTALL_DIR%lavasr.bat"
if "!CHOICE!"=="3" call "%INSTALL_DIR%sidon.bat"
if "!CHOICE!"=="4" call "%INSTALL_DIR%mossformer2_sr.bat"
if not "!CHOICE!"=="1" if not "!CHOICE!"=="2" if not "!CHOICE!"=="3" if not "!CHOICE!"=="4" if not "!CHOICE!"=="0" (
    echo [ERROR] Invalid option.
    pause
)
goto :menu
