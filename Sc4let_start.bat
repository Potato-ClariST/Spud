@echo off
setlocal
rem ============================================================
rem  Sc4let_start.bat
rem  Builds (if needed) and starts the Spud engine from THIS folder.
rem
rem  The toolchain paths - Rust, Python, HIP/ROCm and MSVC vcvars -
rem  are AUTO-DETECTED at startup. When several installs of the same
rem  tool are found, you get a menu to choose one. If a tool cannot
rem  be found at all, you are asked to paste its path.
rem
rem  The MODEL, MTP and vision (mmproj) files are picked from the
rem  MODEL_ROOT folder below (default: a "model" folder next to this
rem  .bat). You choose which model / MTP / vision file to use; if a
rem  folder is missing or empty, a file picker pops up instead.
rem
rem  The context window (ctx) is a menu choice: 128k / 256k / 512k / 1m.
rem ============================================================

rem ---- Model folder + misc settings (edit these if needed) ----
rem MODEL_ROOT is the folder that holds your models. The .spud model files
rem live directly inside it, MTP companions in MODEL_ROOT\mtp and vision
rem projectors in MODEL_ROOT\mmproj. Default: a "model" folder next to this
rem .bat. Point it somewhere else (e.g. C:\LLM\model) if your files live there.
set "MODEL_ROOT=%~dp0model"
set "DEFAULT_PORT=9000"

rem ---- Auto-detect the toolchain ----
call :detect_cargo
call :select_candidate "Rust / cargo bin folder"
if defined _SELECTED set "CARGO_BIN=%_SELECTED%"
if defined CARGO_BIN goto tool_cargo_ok
echo [Sc4let] Could not auto-detect Rust / cargo.
call :prompt_path "the Rust cargo bin folder that contains cargo.exe"
set "CARGO_BIN=%_PROMPT_RESULT%"
:tool_cargo_ok

call :detect_python
call :select_candidate "Python installation folder"
if defined _SELECTED set "PYTHON_DIR=%_SELECTED%"
if defined PYTHON_DIR goto tool_python_ok
echo [Sc4let] Could not auto-detect Python.
call :prompt_path "the Python installation folder that contains python.exe"
set "PYTHON_DIR=%_PROMPT_RESULT%"
:tool_python_ok

call :detect_rocm
call :select_candidate "HIP / ROCm install"
if defined _SELECTED set "ROCM_PATH=%_SELECTED%"
if defined ROCM_PATH goto tool_rocm_ok
echo [Sc4let] Could not auto-detect HIP / ROCm.
call :prompt_path "the ROCm folder that contains bin\hipInfo.exe"
set "ROCM_PATH=%_PROMPT_RESULT%"
:tool_rocm_ok

call :detect_vcvars
call :select_candidate "MSVC vcvarsall.bat"
if defined _SELECTED set "VCVARS=%_SELECTED%"
if defined VCVARS goto tool_vcvars_ok
echo [Sc4let] Could not auto-detect MSVC vcvarsall.bat.
call :prompt_path "the vcvarsall.bat file inside your Visual Studio install"
set "VCVARS=%_PROMPT_RESULT%"
:tool_vcvars_ok

echo [Sc4let] Toolchain detected:
echo [Sc4let]   Rust   : %CARGO_BIN%
echo [Sc4let]   Python : %PYTHON_DIR%
echo [Sc4let]   HIP    : %ROCM_PATH%
echo [Sc4let]   MSVC   : %VCVARS%

rem ---- Model / MTP / vision selection ----
rem The model, MTP and vision (mmproj) files are picked from MODEL_ROOT.
rem Each folder is scanned: one file -> auto-selected, several -> a menu,
rem missing/empty folder -> a file picker pops up. MTP and vision are
rem optional: cancel the picker (or answer "n" to vision) to run without them.

echo [Sc4let] Looking for model files in: %MODEL_ROOT%

rem -- model (required) --
call :pick_file "%MODEL_ROOT%" "*.spud" "model" "Select the Spud model file" "Spud model (*.spud)|*.spud|All files (*.*)|*.*"
if defined _PICKED goto model_ok
echo [Sc4let] ERROR: no model file selected - cannot start without a model.
pause
exit /b 1
:model_ok
set "MODEL=%_PICKED%"
echo [Sc4let] Model : %MODEL%

rem -- MTP (optional) --
call :pick_file "%MODEL_ROOT%\mtp" "*.gguf" "MTP file" "Select the MTP companion GGUF" "GGUF file (*.gguf)|*.gguf|All files (*.*)|*.*"
if defined _PICKED goto mtp_ok
set "MTP="
echo [Sc4let] MTP   : none - running without MTP.
goto mtp_done
:mtp_ok
set "MTP=%_PICKED%"
echo [Sc4let] MTP   : %MTP%
:mtp_done

rem -- external vision projector (optional - ask first) --
rem --mmproj is an EXTERNAL vision projector, supported ONLY for Muse Glimmer /
rem NemoChonk models (the engine rejects it for anything else with "projector
rem and target are incompatible"). Qwen4 and other packs with vision BUILT IN
rem must NOT get --mmproj. Default is NO - press Enter unless your model truly
rem needs the external projector file.
echo [Sc4let] NOTE: --mmproj = external vision projector, for Muse Glimmer / NemoChonk ONLY.
echo [Sc4let]         Qwen4 models have vision BUILT IN - press Enter (no) for those.
set "MMPROJ="
:vision_ask
set "USE_VISION="
set /p "USE_VISION=Attach external vision projector (--mmproj)? [y/N]: "
if "%USE_VISION%"=="" set "USE_VISION=N"
echo(%USE_VISION%| findstr /b /i "y" >nul && goto vision_pick
echo(%USE_VISION%| findstr /b /i "n" >nul && goto vision_done
echo [Sc4let] Please answer Y or N.
goto vision_ask
:vision_pick
call :pick_file "%MODEL_ROOT%\mmproj" "*.gguf" "vision projector (mmproj) file" "Select the vision projector GGUF" "GGUF file (*.gguf)|*.gguf|All files (*.*)|*.*"
if defined _PICKED goto vision_ok
echo [Sc4let] Vision projector: none selected - running without it.
goto vision_done
:vision_ok
set "MMPROJ=%_PICKED%"
echo [Sc4let] Vision projector: %MMPROJ%
:vision_done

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

rem ---- Context window (ctx) selection ----
rem Choose how large a context the engine reserves. Bigger ctx = more RAM/VRAM.
echo [Sc4let] Select the context window size:
echo [Sc4let]   [1] 128k  = 131072 tokens
echo [Sc4let]   [2] 256k  = 262144 tokens   (default)
echo [Sc4let]   [3] 512k  = 524288 tokens
echo [Sc4let]   [4] 1m    = 1048576 tokens
:ctx_prompt
set "CTX="
set "CTX_CHOICE="
set /p "CTX_CHOICE=Context size [2 = 256k] (Enter = default): "
if "%CTX_CHOICE%"=="" set "CTX_CHOICE=2"
if "%CTX_CHOICE%"=="1" set "CTX=131072"
if "%CTX_CHOICE%"=="2" set "CTX=262144"
if "%CTX_CHOICE%"=="3" set "CTX=524288"
if "%CTX_CHOICE%"=="4" set "CTX=1048576"
if not defined CTX (
  echo [Sc4let] Invalid choice "%CTX_CHOICE%". Enter 1, 2, 3 or 4.
  goto ctx_prompt
)
echo [Sc4let] Using ctx = %CTX% tokens.

rem Spud root = the folder this .bat lives in (trailing backslash included).
set "SPUD_ROOT=%~dp0"
set "EXE=%SPUD_ROOT%target\release\spud.exe"

rem Put the detected toolchain on PATH so cargo / hipcc are found.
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
rem Build the optional --mtp / --mmproj arguments (empty = flag omitted).
set "MTP_ARG="
set "MMPROJ_ARG="
if defined MTP set MTP_ARG=--mtp "%MTP%"
if defined MMPROJ set MMPROJ_ARG=--mmproj "%MMPROJ%"
echo [Sc4let] starting Spud engine on 127.0.0.1:%PORT% ...
"%EXE%" serve --model "%MODEL%" --ctx %CTX% --environment default %MTP_ARG% --queue-size 2 --model-id spud --host 127.0.0.1 --port %PORT% %MMPROJ_ARG% --trust-loopback
set "RC=%errorlevel%"
if not "%RC%"=="0" (
  echo [Sc4let] engine exited with code %RC%.
  pause
)
endlocal
exit /b %RC%

rem ============================================================
rem  Detection subroutines (called above; not part of the main flow)
rem ============================================================

:detect_cargo
set "CAND_COUNT=0"
for %%i in (1 2 3 4 5 6 7 8 9) do set "CAND_%%i="
if exist "%USERPROFILE%\.cargo\bin\cargo.exe" call :add_candidate "%USERPROFILE%\.cargo\bin"
for /f "delims=" %%i in ('where cargo.exe 2^>nul') do call :add_candidate "%%~dpi"
goto :eof

:detect_python
set "CAND_COUNT=0"
for %%i in (1 2 3 4 5 6 7 8 9) do set "CAND_%%i="
for /d %%D in ("C:\Python3*") do (
  if exist "%%D\python.exe" call :add_candidate "%%D"
)
for /d %%D in ("%LOCALAPPDATA%\Programs\Python\Python3*") do (
  if exist "%%D\python.exe" call :add_candidate "%%D"
)
rem Skip the Microsoft Store alias stub from where python.exe - a real Python
rem install path never contains WindowsApps.
for /f "delims=" %%i in ('where python.exe 2^>nul') do (
  echo %%i| findstr /i /c:"WindowsApps" >nul || call :add_candidate "%%~dpi"
)
goto :eof

:detect_rocm
set "CAND_COUNT=0"
for %%i in (1 2 3 4 5 6 7 8 9) do set "CAND_%%i="
rem The ROCm that ships as a Python package is listed first (it is what the
rem working Spud build uses); standalone AMD installs follow.
if defined PYTHON_DIR (
  if exist "%PYTHON_DIR%\Lib\site-packages\_rocm_sdk_core\bin\hipInfo.exe" call :add_candidate "%PYTHON_DIR%\Lib\site-packages\_rocm_sdk_core"
)
for /d %%D in ("C:\Program Files\AMD\ROCm\*") do (
  if exist "%%D\bin\hipInfo.exe" call :add_candidate "%%D"
)
goto :eof

:detect_vcvars
set "CAND_COUNT=0"
for %%i in (1 2 3 4 5 6 7 8 9) do set "CAND_%%i="
for /d %%D in ("C:\Program Files (x86)\Microsoft Visual Studio\*") do (
  for /d %%E in ("%%D\*") do (
    if exist "%%E\VC\Auxiliary\Build\vcvarsall.bat" call :add_candidate "%%E\VC\Auxiliary\Build\vcvarsall.bat"
  )
)
for /d %%D in ("C:\Program Files\Microsoft Visual Studio\*") do (
  for /d %%E in ("%%D\*") do (
    if exist "%%E\VC\Auxiliary\Build\vcvarsall.bat" call :add_candidate "%%E\VC\Auxiliary\Build\vcvarsall.bat"
  )
)
goto :eof

:add_candidate
rem %~1 = candidate path. Strips a trailing backslash (so "C:\Foo\" and
rem "C:\Foo" count as the same install), skips duplicates, appends to
rem CAND_1..CAND_9 and bumps CAND_COUNT.
set "_CAND_IN=%~1"
if "%_CAND_IN:~-1%"=="\" set "_CAND_IN=%_CAND_IN:~0,-1%"
if /i "%CAND_1%"=="%_CAND_IN%" goto :eof
if /i "%CAND_2%"=="%_CAND_IN%" goto :eof
if /i "%CAND_3%"=="%_CAND_IN%" goto :eof
if /i "%CAND_4%"=="%_CAND_IN%" goto :eof
if /i "%CAND_5%"=="%_CAND_IN%" goto :eof
if /i "%CAND_6%"=="%_CAND_IN%" goto :eof
if /i "%CAND_7%"=="%_CAND_IN%" goto :eof
if /i "%CAND_8%"=="%_CAND_IN%" goto :eof
if /i "%CAND_9%"=="%_CAND_IN%" goto :eof
set /a CAND_COUNT+=1
if "%CAND_COUNT%"=="1" set "CAND_1=%_CAND_IN%"
if "%CAND_COUNT%"=="2" set "CAND_2=%_CAND_IN%"
if "%CAND_COUNT%"=="3" set "CAND_3=%_CAND_IN%"
if "%CAND_COUNT%"=="4" set "CAND_4=%_CAND_IN%"
if "%CAND_COUNT%"=="5" set "CAND_5=%_CAND_IN%"
if "%CAND_COUNT%"=="6" set "CAND_6=%_CAND_IN%"
if "%CAND_COUNT%"=="7" set "CAND_7=%_CAND_IN%"
if "%CAND_COUNT%"=="8" set "CAND_8=%_CAND_IN%"
if "%CAND_COUNT%"=="9" set "CAND_9=%_CAND_IN%"
goto :eof

:select_candidate
rem %~1 = label. Picks from the CAND_* list built by the last :detect_* call.
rem One candidate -> auto-selected. Several -> menu. None -> _SELECTED stays
rem empty and the caller falls back to :prompt_path.
set "_SELECTED="
if not defined CAND_COUNT goto :eof
if "%CAND_COUNT%"=="0" goto :eof
if "%CAND_COUNT%"=="1" (
  set "_SELECTED=%CAND_1%"
  goto :eof
)
:sel_menu
echo [Sc4let] More than one %~1 found - choose one:
echo [Sc4let]   [1] %CAND_1%
if %CAND_COUNT% GEQ 2 echo [Sc4let]   [2] %CAND_2%
if %CAND_COUNT% GEQ 3 echo [Sc4let]   [3] %CAND_3%
if %CAND_COUNT% GEQ 4 echo [Sc4let]   [4] %CAND_4%
if %CAND_COUNT% GEQ 5 echo [Sc4let]   [5] %CAND_5%
if %CAND_COUNT% GEQ 6 echo [Sc4let]   [6] %CAND_6%
if %CAND_COUNT% GEQ 7 echo [Sc4let]   [7] %CAND_7%
if %CAND_COUNT% GEQ 8 echo [Sc4let]   [8] %CAND_8%
if %CAND_COUNT% GEQ 9 echo [Sc4let]   [9] %CAND_9%
set "SEL="
set /p "SEL=Choice [1] (Enter = default): "
if "%SEL%"=="" set "SEL=1"
echo(%SEL%| findstr /r /x "[0-9][0-9]*" >nul 2>&1
if errorlevel 1 goto sel_bad
if %SEL% LSS 1 goto sel_bad
if %SEL% GTR %CAND_COUNT% goto sel_bad
set "_SELECTED="
if "%SEL%"=="1" set "_SELECTED=%CAND_1%"
if "%SEL%"=="2" set "_SELECTED=%CAND_2%"
if "%SEL%"=="3" set "_SELECTED=%CAND_3%"
if "%SEL%"=="4" set "_SELECTED=%CAND_4%"
if "%SEL%"=="5" set "_SELECTED=%CAND_5%"
if "%SEL%"=="6" set "_SELECTED=%CAND_6%"
if "%SEL%"=="7" set "_SELECTED=%CAND_7%"
if "%SEL%"=="8" set "_SELECTED=%CAND_8%"
if "%SEL%"=="9" set "_SELECTED=%CAND_9%"
if not defined _SELECTED goto sel_bad
goto :eof
:sel_bad
echo [Sc4let] Invalid choice.
goto sel_menu

:prompt_path
rem %~1 = description of what to paste. Keeps asking until the user gives a
rem path that exists. The accepted path is left in %_PROMPT_RESULT%.
set "_PROMPT_RESULT="
:pp_loop
set "_PROMPT_IN="
set /p "_PROMPT_IN=  [Sc4let] Paste the full path to %~1: "
if not exist "%_PROMPT_IN%" (
  echo    [Sc4let] Not found: "%_PROMPT_IN%"  - please try again.
  goto pp_loop
)
set "_PROMPT_RESULT=%_PROMPT_IN%"
goto :eof

:scan_dir
rem %~1 = folder to scan, %~2 = extension filter (e.g. *.spud). Fills
rem CAND_1..CAND_9 with the full paths found (sorted by name) and sets
rem CAND_COUNT. A missing folder or no match leaves CAND_COUNT=0.
set "CAND_COUNT=0"
for %%i in (1 2 3 4 5 6 7 8 9) do set "CAND_%%i="
for /f "delims=" %%F in ('dir /b /on "%~1\%~2" 2^>nul') do call :add_candidate "%~1\%%F"
goto :eof

:pick_file
rem %~1 = folder, %~2 = extension filter, %~3 = label (for the menu),
rem %~4 = popup title, %~5 = popup file filter.
rem Picks one file: scans %~1; one match -> auto, several -> menu,
rem none/missing -> :popup_pick. The result path is left in _PICKED
rem (empty when nothing was chosen).
set "_PICKED="
call :scan_dir "%~1" "%~2"
if "%CAND_COUNT%"=="0" goto pf_popup
call :select_candidate "%~3"
if defined _SELECTED set "_PICKED=%_SELECTED%"
goto :eof
:pf_popup
echo [Sc4let] No %~3 found in "%~1" - opening a file picker...
call :popup_pick "%~4" "%~5"
if defined _PICKED goto :eof
echo [Sc4let] No %~3 selected - skipping.
goto :eof

:popup_pick
rem %~1 = dialog title, %~2 = file filter. Shows a Windows file picker
rem (OpenFileDialog). The chosen path is left in _PICKED; if the user
rem cancels, _PICKED stays empty. Starts in MODEL_ROOT when it exists.
set "_PICKED="
for /f "usebackq delims=" %%i in (`powershell -NoProfile -Command "Add-Type -AssemblyName System.Windows.Forms; $d = New-Object System.Windows.Forms.OpenFileDialog; $d.Title = '%~1'; $d.Filter = '%~2'; if (Test-Path '%MODEL_ROOT%') { $d.InitialDirectory = '%MODEL_ROOT%' }; if ($d.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { Write-Output $d.FileName }"`) do set "_PICKED=%%i"
goto :eof