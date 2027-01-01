@echo off
setlocal
if not "%VSCMD_VER%"=="1" if exist "C:\Program Files\Microsoft Visual Studio\18\Community\Common7\Tools\VsDevCmd.bat" call "C:\Program Files\Microsoft Visual Studio\18\Community\Common7\Tools\VsDevCmd.bat" -arch=x64
if errorlevel 1 exit /b 1
cmake --build "%~dp0..\..\build" --config Release -j 20 --target llama-server test-tiered-cache %*
if errorlevel 1 exit /b 1
exit /b 0
