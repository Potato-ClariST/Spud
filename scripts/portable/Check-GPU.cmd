@echo off
setlocal
echo Reference display driver 32.0.32029.2010, HIP 71726434. Minimum WHQL package unverified.
rem A crash exits with a negative code, which "if errorlevel 1" misses.
"%~dp0spud.exe" hardware
if %errorlevel% neq 0 goto failed
echo Look for "device_supported": true above. A model is not required for this check.
pause
exit /b 0
:failed
echo Update the AMD graphics driver and restart Windows. See START-HERE.txt.
pause
exit /b 1
