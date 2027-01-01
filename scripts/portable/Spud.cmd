@echo off
setlocal DisableDelayedExpansion
rem Browser chat, without a build step. Pass a supported GGUF or Spud v2 pack first.
rem Store one filename per variable before enabling delayed expansion.
rem Expand them after cmd has finished parsing metacharacters.
set "SPUD_N=0"
set "SPUD_EXE=%~dp0spud.exe"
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
echo Check the error above and START-HERE.txt.
pause
exit /b 1
