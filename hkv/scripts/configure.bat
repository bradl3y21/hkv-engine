@echo off
rem Portable Windows Ninja + CUDA configure for this fork (tested with VS 2026 / VS18 and CUDA 13.5 on RTX 5080 / sm_120a).
rem Optional env vars:
rem   HK_VSDEVCMD  - full path to VsDevCmd.bat (auto-detected for VS 18/2022 below)
rem   HKV_CUDA_NVCC - full path to nvcc.exe if nvcc is not already on PATH
setlocal
set "VSDEV=%HKV_VSDEVCMD%"
if not defined VSDEV if exist "C:\Program Files\Microsoft Visual Studio\18\Community\Common7\Tools\VsDevCmd.bat" set "VSDEV=C:\Program Files\Microsoft Visual Studio\18\Community\Common7\Tools\VsDevCmd.bat"
if not defined VSDEV if exist "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" set "VSDEV=C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat"
if defined VSDEV if not "%VSCMD_VER%"=="1" call "%VSDEV%" -arch=x64

set "ROOT_DIR=%~dp0..\.."
if not exist "%ROOT_DIR%\CMakeLists.txt" set "ROOT_DIR=%~dp0"

set "NVCC_ARG="
if defined HKV_CUDA_NVCC set "NVCC_ARG=-DCMAKE_CUDA_COMPILER=%HKV_CUDA_NVCC%"

cmake -S "%ROOT_DIR%" -B "%ROOT_DIR%\build" -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DBUILD_SHARED_LIBS=OFF ^
  -DGGML_CUDA=ON ^
  -DGGML_CUDA_FA=ON ^
  -DGGML_NATIVE=ON ^
  -DGGML_CUDA_GRAPHS=ON ^
  -DLLAMA_CURL=OFF ^
  -DLLAMA_OPENSSL=OFF ^
  -DLLAMA_BUILD_EXAMPLES=OFF ^
  -DLLAMA_BUILD_TESTS=ON ^
  -DLLAMA_BUILD_SERVER=ON ^
  -DLLAMA_BUILD_TOOLS=ON ^
  -DLLAMA_BUILD_UI=OFF ^
  -DLLAMA_BUILD_MTMD=OFF ^
  -DCMAKE_CUDA_ARCHITECTURES=120a-real ^
  %NVCC_ARG% ^
  "-DGGML_CUDA_FA_QUANTS=f16-f16;bf16-bf16;q4_0-q4_0;q8_0-q8_0;q4_1-q4_1"
if errorlevel 1 exit /b 1
exit /b 0
