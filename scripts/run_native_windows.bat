@echo off
REM SPDX-License-Identifier: CC-BY-NC-SA-4.0
REM Say-A FITQ 2.0 Native One-Click Launcher (Windows x64 — Zero Python, Zero PyTorch)
REM
REM Double-click to launch Say-A on http://127.0.0.1:8877/
REM Or pass options:
REM   run_native_windows.bat 4.00bpw
REM   run_native_windows.bat --vram-cap 6144
REM   run_native_windows.bat --cloudflare-tunnel
setlocal enabledelayedexpansion
chcp 65001 >nul

set "SCRIPT_DIR=%~dp0"
if "%SCRIPT_DIR:~-1%"=="\" set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"
for %%I in ("%SCRIPT_DIR%\..") do set "REPO_ROOT=%%~fI"

set "VARIANT=2.73bpw"
set "EXPLICIT_VARIANT=0"
set "WANT_TUNNEL=0"
set "EXTRA_ARGS="

:parse_args
if "%~1"=="" goto done_args
if /I "%~1"=="2.73" (
  set "VARIANT=2.73bpw"
  set "EXPLICIT_VARIANT=1"
) else if /I "%~1"=="2.73bpw" (
  set "VARIANT=2.73bpw"
  set "EXPLICIT_VARIANT=1"
) else if /I "%~1"=="4.0" (
  set "VARIANT=4.00bpw"
  set "EXPLICIT_VARIANT=1"
) else if /I "%~1"=="4.00" (
  set "VARIANT=4.00bpw"
  set "EXPLICIT_VARIANT=1"
) else if /I "%~1"=="4.00bpw" (
  set "VARIANT=4.00bpw"
  set "EXPLICIT_VARIANT=1"
) else (
  if /I "%~1"=="--cloudflare-tunnel" set "WANT_TUNNEL=1"
  set "EXTRA_ARGS=!EXTRA_ARGS! %1"
)
shift
goto parse_args
:done_args

set "PORT=%SAY_A_PORT%"
if "%PORT%"=="" set "PORT=8877"
set "HOST=%SAY_A_HOST%"
if "%HOST%"=="" set "HOST=127.0.0.1"

REM 1) Locate say-a.exe (same folder first for flat release packages)
set "BIN=%SAY_A_BIN%"
if "%BIN%"=="" (
  for %%P in (
    "%SCRIPT_DIR%\say-a.exe"
    "%REPO_ROOT%\say-a.exe"
    "%REPO_ROOT%\build-win\say-a.exe"
    "%REPO_ROOT%\native\fitq2\build-release\say-a.exe"
    "%REPO_ROOT%\native\fitq2\build-native\say-a.exe"
    "%SCRIPT_DIR%\say-a-fitq2.exe"
    "%REPO_ROOT%\build-win\say-a-fitq2.exe"
  ) do (
    if exist "%%~P" if "!BIN!"=="" set "BIN=%%~fP"
  )
)

if "%BIN%"=="" (
  echo [Say-A] say-a.exe not found.
  echo         Place say-a.exe next to this script or download from GitHub Releases.
  pause
  exit /b 1
)

REM 2) Locate self-contained checkpoint (includes drama3_codec.safetensors)
set "MODEL_DIR=%SAY_A_MODEL_DIR%"
if "%MODEL_DIR%"=="" (
  for %%B in ("%SCRIPT_DIR%\models" "%REPO_ROOT%\models" "%CD%\models" "%SCRIPT_DIR%") do (
    if exist "%%~B\drama3-fitq2-%VARIANT%\fitq_manifest.json" if "!MODEL_DIR!"=="" set "MODEL_DIR=%%~fB\drama3-fitq2-%VARIANT%"
  )
)
REM Only fall back to the other local variant (or any valid checkpoint in models/) during automatic discovery.
if "%MODEL_DIR%"=="" if "%EXPLICIT_VARIANT%"=="0" (
  for %%V in ("drama3-fitq2-2.73bpw" "drama3-fitq2-4.00bpw") do (
    for %%B in ("%SCRIPT_DIR%\models" "%REPO_ROOT%\models" "%CD%\models" "%SCRIPT_DIR%") do (
      if exist "%%~B\%%~V\fitq_manifest.json" if "!MODEL_DIR!"=="" set "MODEL_DIR=%%~fB\%%~V"
    )
  )
)
if "%MODEL_DIR%"=="" if "%EXPLICIT_VARIANT%"=="0" (
  for %%B in ("%SCRIPT_DIR%\models" "%REPO_ROOT%\models" "%CD%\models") do (
    if exist "%%~B\fitq_manifest.json" if "!MODEL_DIR!"=="" set "MODEL_DIR=%%~fB"
    if "!MODEL_DIR!"=="" if exist "%%~B" (
      for /d %%D in ("%%~B\*") do (
        if exist "%%~D\fitq_manifest.json" if "!MODEL_DIR!"=="" set "MODEL_DIR=%%~fD"
      )
    )
  )
)

if "%MODEL_DIR%"=="" (
  set "TARGET_DIR=%SCRIPT_DIR%\models\drama3-fitq2-%VARIANT%"
  set "HF_REPO=applepines/drama3-fitq2-%VARIANT%"
  echo [Say-A] No local checkpoint found. Trying to download !HF_REPO!...
  where hf >nul 2>&1
  if !ERRORLEVEL! EQU 0 (
    hf download !HF_REPO! --local-dir "!TARGET_DIR!"
    if exist "!TARGET_DIR!\fitq_manifest.json" set "MODEL_DIR=!TARGET_DIR!"
  ) else (
    where huggingface-cli >nul 2>&1
    if !ERRORLEVEL! EQU 0 (
      huggingface-cli download !HF_REPO! --local-dir "!TARGET_DIR!"
      if exist "!TARGET_DIR!\fitq_manifest.json" set "MODEL_DIR=!TARGET_DIR!"
    )
  )
)

if "%MODEL_DIR%"=="" (
  echo [Say-A] Please download a checkpoint first:
  echo         pip install -U huggingface_hub
  echo         hf download applepines/drama3-fitq2-%VARIANT% --local-dir "%SCRIPT_DIR%\models\drama3-fitq2-%VARIANT%"
  pause
  exit /b 1
)

REM 3) Auto-generate API key if --cloudflare-tunnel is requested without SAY_A_API_KEY
set "AUTO_GENERATED_KEY=0"
set "STDOUT_IS_TTY=0"
if "%WANT_TUNNEL%"=="1" if "%SAY_A_API_KEY%"=="" (
  for /f "usebackq delims=" %%K in (`powershell -NoProfile -Command "-join ((48..57)+(65..90)+(97..122) | Get-Random -Count 24 | ForEach-Object {[char]$_})"`) do set "SAY_A_API_KEY=%%K"
  set "AUTO_GENERATED_KEY=1"
  powershell -NoProfile -Command "if (-not [Console]::IsOutputRedirected) { exit 0 } else { exit 1 }"
  if not errorlevel 1 set "STDOUT_IS_TTY=1"
)

echo ================================================================
echo  Say-A (Windows)
echo  Binary : !BIN!
echo  Model  : !MODEL_DIR!
echo  Console: http://!HOST!:!PORT!/
echo  Docs   : http://!HOST!:!PORT!/docs
if "%SAY_A_API_KEY%"=="" (
  echo  Auth   : None ^(local 127.0.0.1 only - no password required^)
) else if "%AUTO_GENERATED_KEY%"=="1" (
  echo  Auth   : Enabled ^(auto-generated for tunnel^)
  if "%STDOUT_IS_TTY%"=="1" (
    echo  Pass   : !SAY_A_API_KEY!
  ) else (
    echo  Pass   : ^(suppressed on non-interactive stdout; set SAY_A_API_KEY explicitly^)
  )
) else (
  echo  Auth   : Enabled ^(using configured SAY_A_API_KEY^)
)
echo ================================================================

"%BIN%" serve -m "%MODEL_DIR%" --host "%HOST%" --port "%PORT%" %EXTRA_ARGS%
if %ERRORLEVEL% NEQ 0 pause
endlocal
