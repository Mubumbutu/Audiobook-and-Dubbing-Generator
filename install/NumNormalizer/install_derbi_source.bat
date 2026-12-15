@echo off
setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul
cd /d "%~dp0"

for %%I in ("%~dp0..\..") do set "APP_ROOT=%%~fI"
set "TARGET=%APP_ROOT%\repo\number_normalizer\DERBI"
set "TEMP_ROOT=%TEMP%\number_normalizer_derbi_%RANDOM%%RANDOM%"
set "ARCHIVE=%TEMP_ROOT%.zip"
set "SOURCE_URL=https://github.com/maxschmaltz/DERBI/archive/7a19a36f5e1b748e7cc684ee557bd51e44e154d4.zip"

if not exist "%APP_ROOT%\repo\number_normalizer" mkdir "%APP_ROOT%\repo\number_normalizer"
if exist "%TEMP_ROOT%" rmdir /s /q "%TEMP_ROOT%"

powershell -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; Invoke-WebRequest -Uri '%SOURCE_URL%' -OutFile '%ARCHIVE%'; Expand-Archive -LiteralPath '%ARCHIVE%' -DestinationPath '%TEMP_ROOT%' -Force; $source = Get-ChildItem -LiteralPath '%TEMP_ROOT%' -Directory | Select-Object -First 1; if (-not $source) { throw 'DERBI archive directory is missing.' }; if (-not (Test-Path (Join-Path $source.FullName 'DERBI\derbi.py'))) { throw 'DERBI Python package directory is missing.' }; if (Test-Path '%TARGET%') { Remove-Item -LiteralPath '%TARGET%' -Recurse -Force }; New-Item -ItemType Directory -Path '%TARGET%' -Force | Out-Null; Copy-Item -Path (Join-Path $source.FullName '*') -Destination '%TARGET%' -Recurse -Force; if (-not (Test-Path (Join-Path '%TARGET%' 'DERBI\derbi.py'))) { throw 'DERBI source installation is incomplete.' }; $router = Get-ChildItem -LiteralPath '%TARGET%' -Filter 'Router.json' -Recurse -File | Select-Object -First 1; if (-not $router) { throw 'DERBI Router.json is missing from the source archive.' }; Write-Host '[OK] DERBI source installed to %TARGET%'; Write-Host ('[OK] DERBI rules: ' + $router.FullName)"
set "RESULT=!ERRORLEVEL!"
if exist "%ARCHIVE%" del /q "%ARCHIVE%"
if exist "%TEMP_ROOT%" rmdir /s /q "%TEMP_ROOT%"
if not "!RESULT!"=="0" (
    echo [ERROR] Could not download or install DERBI source.
    exit /b 1
)
exit /b 0
