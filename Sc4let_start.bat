@echo off
setlocal
rem ============================================================
rem  Sc4let_start.bat
rem  Builds (if needed) and starts the Spud engine from THIS
rem  folder (D:\LLM\Spud).
rem
rem  Your Rust / Python / HIP toolchain is NOT in the default
rem  locations, so the "EDIT ME" block below points to where
rem  they actually live. Change a path here if something moves.
rem ============================================================

rem ---- EDIT ME: toolchain + model paths ----
set "ROCM_PATH=C:\Python311\Lib\site-packages\_rocm_sdk_core"
set "CARGO_BIN=C:\Users\Administrator\.cargo\bin"
set "PYTHON_DIR=C:\Python311"
set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvarsall.bat"
set "MODEL=C:\LLM\UD-Q4_K_XL\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.spud"
set "MTP=C:\LLM\model\mtp\mtp-Qwen4-35B-A3B-Q4_K.gguf"
set "DEFAULT_PORT=9000"
set "CTX=262144"
rem ------------------------------------------

rem ---- Port selection ----
rem Pass the port as the first argument (Sc4let_start.bat 9001), or type it
rem when asked below. Just press Enter to use DEFAULT_PORT above.
set "PORT=%~1"
set "PORT_FROM_ARG="
if defined PORT set "PORT_FROM_ARG=1"

:port_prompt
if not defined PORT (
  set /p "PORT=Port to run on [%DEFAULT_PORT%] (Enter = default): "
)
if not defined PORT set "PORT=%DEFAULT_PORT%"

rem Validate: whole number 1..65535.
echo(%PORT%| findstr /r /x "[0-9][0-9]*" >nul 2>&1
if errorlevel 1 goto port_bad
if %PORT% LSS 1 goto port_bad
if %PORT% GTR 65535 goto port_bad
goto port_ok

:port_bad
echo [Sc4let] Invalid port "%PORT%". Enter a whole number from 1 to 65535.
set "PORT="
if defined PORT_FROM_ARG (
  echo [Sc4let] Fix the port argument and run again.
  pause
  exit /b 1
)
goto port_prompt

:port_ok

rem ---- GPU selection ----
rem Spud runs on the gfx1201 GPU. SPUD_HIP_DEVICE picks the HIP ordinal.
rem Pass it as the second argument (Sc4let_start.bat 9000 0), or choose below.
rem Default 0 = your RX 9070 XT.
set "GPU=%~2"
set "GPU_FROM_ARG="
if defined GPU set "GPU_FROM_ARG=1"

if not exist "%ROCM_PATH%\bin\hipInfo.exe" goto gpu_nolist
echo [Sc4let] Available HIP GPUs:
powershell -NoProfile -Command "$l = & '%ROCM_PATH%\bin\hipInfo.exe' 2>$null; for($i=0;$i -lt $l.Count;$i++){ if($l[$i] -match '^device#\s+(\d+)'){ $o=$Matches[1]; for($j=$i+1;$j -lt $l.Count;$j++){ if($l[$j] -match '^Name:\s+(.+)$'){ '{0} = {1}' -f $o,$Matches[1].Trim(); break } } } }"
goto gpu_prompt
:gpu_nolist
echo [Sc4let] hipInfo not found - skipping GPU list.
:gpu_prompt
if not defined GPU (
  set /p "GPU=GPU ordinal [0]: "
)
if not defined GPU set "GPU=0"

rem Validate: nonnegative whole number.
echo(%GPU%| findstr /r /x "[0-9][0-9]*" >nul 2>&1
if errorlevel 1 goto gpu_bad
goto gpu_ok

:gpu_bad
echo [Sc4let] Invalid GPU ordinal "%GPU%". Enter a whole number like 0 or 1.
set "GPU="
if defined GPU_FROM_ARG (
  echo [Sc4let] Fix the GPU argument and run again.
  pause
  exit /b 1
)
goto gpu_prompt

:gpu_ok
set "SPUD_HIP_DEVICE=%GPU%"
echo [Sc4let] Using GPU ordinal %GPU%.

rem Spud root = the folder this .bat lives in (trailing backslash included).
set "SPUD_ROOT=%~dp0"
set "EXE=%SPUD_ROOT%target\release\spud.exe"

rem Put the non-default toolchain on PATH so cargo / hipcc are found.
set "PATH=%CARGO_BIN%;%PYTHON_DIR%;%ROCM_PATH%\bin;%PATH%"
set "NUM_JOBS=8"
set "CARGO_TERM_COLOR=never"

cd /d "%SPUD_ROOT%"

rem Build only when the binary is missing (later runs start instantly).
if exist "%EXE%" goto run

echo [Sc4let] spud.exe not found - building it now.
echo [Sc4let] First build compiles all crates + GPU kernels and can take a while.
call "%VCVARS%" x64 >nul 2>&1
if errorlevel 1 (
  echo [Sc4let] ERROR: vcvarsall.bat failed - cannot build.
  pause
  exit /b 1
)
cd /d "%SPUD_ROOT%"
cargo build --release -p spud --features spud/portable
if errorlevel 1 (
  echo [Sc4let] ERROR: build failed.
  pause
  exit /b 1
)

:run
if not exist "%EXE%" (
  echo [Sc4let] ERROR: spud.exe still missing after build.
  pause
  exit /b 1
)
echo [Sc4let] starting Spud engine on 127.0.0.1:%PORT% ...
"%EXE%" serve --model "%MODEL%" --ctx %CTX% --environment default --mtp "%MTP%" --queue-size 2 --model-id spud --host 127.0.0.1 --port %PORT% --trust-loopback
set "RC=%errorlevel%"
if not "%RC%"=="0" (
  echo [Sc4let] engine exited with code %RC%.
  pause
)
endlocal