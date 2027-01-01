@echo off
setlocal DisableDelayedExpansion
rem Double-click, drag a supported GGUF or Spud v2 pack here, or run Spud.cmd --help.
set "SPUD=%~dp0target\release\spud.exe"
if not defined ROCM_PATH if defined VIRTUAL_ENV if exist "%VIRTUAL_ENV%\Lib\site-packages\_rocm_sdk_devel\bin\amdhip64_7.dll" set "ROCM_PATH=%VIRTUAL_ENV%\Lib\site-packages\_rocm_sdk_devel"
if not defined ROCM_PATH if exist "%USERPROFILE%\.venv-rocm\Lib\site-packages\_rocm_sdk_devel\bin\amdhip64_7.dll" set "ROCM_PATH=%USERPROFILE%\.venv-rocm\Lib\site-packages\_rocm_sdk_devel"
if not exist "%SPUD%" goto build
rem A crash exits with a negative code, which "if errorlevel 1" misses.
"%SPUD%" chat --help >nul 2>nul
if %errorlevel% equ 0 goto launch
:build
echo Building Spud with Rust and HIP ...
cargo build --manifest-path "%~dp0Cargo.toml" --locked --release --target-dir "%~dp0target" -p spud --features hip
if %errorlevel% neq 0 goto failed
:launch
rem Store one filename per variable before enabling delayed expansion.
rem Expand them after cmd has finished parsing metacharacters.
set "SPUD_N=0"
set "SPUD_EXE=%~dp0target\release\spud.exe"
:next_arg
if "%~1"=="" goto run_chat
set /a SPUD_N+=1 >nul
set "SPUD_ARG_%SPUD_N%=%~1"
shift /1
goto next_arg
:run_chat
setlocal EnableDelayedExpansion
set "SPUD_ARGS="
for /l %%I in (1,1,!SPUD_N!) do set SPUD_ARGS=!SPUD_ARGS! "!SPUD_ARG_%%I!"
"!SPUD_EXE!" chat !SPUD_ARGS!
if %errorlevel% equ 0 exit /b 0
:failed
echo Check the error above and the setup instructions in README.md.
pause
exit /b 1
