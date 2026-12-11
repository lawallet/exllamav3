@echo off
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1
set MAX_JOBS=8
set CUDA_HOME=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8
set TORCH_CUDA_ARCH_LIST=8.9;12.0
set DISTUTILS_USE_SDK=1
set EXLLAMA_EXT_COMPRESS=require
set EXLLAMA_NOCOMPILE=
set PYTHONPATH=
set CUDA_VISIBLE_DEVICES=2,1,0
set EXL3_NGRAM_STREAM=1
set EXL3_WDDM_MEMORY=1
set EXL3_NATIVE_PLAN=1
set EXL3_TP_REDUCE_THREADS=1
set PYTHONDONTWRITEBYTECODE=1
cd /d "%~dp0.."
set V172_BUILD_DIR=native-results\v1.7.2-integration\package
if not "%~1"=="" set V172_BUILD_DIR=native-results\v1.7.2-integration\%~1
if not exist "%V172_BUILD_DIR%" mkdir "%V172_BUILD_DIR%"
"D:\tabbyAPI\venv\Scripts\python.exe" util\v172_build.py build --build-base "%V172_BUILD_DIR%\build" > "%V172_BUILD_DIR%\build.log" 2>&1
exit /b %errorlevel%

