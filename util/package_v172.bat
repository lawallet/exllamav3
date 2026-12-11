@echo off
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1
set CUDA_HOME=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8
set DISTUTILS_USE_SDK=1
set TORCH_CUDA_ARCH_LIST=8.9;12.0
set MAX_JOBS=8
set CUDA_VISIBLE_DEVICES=2,1,0
set EXL3_WDDM_MEMORY=1
set EXL3_NATIVE_PLAN=1
set EXL3_TP_REDUCE_THREADS=1
set EXL3_NGRAM_STREAM=1
set EXLLAMA_EXT_COMPRESS=require
set EXLLAMA_NOCOMPILE=
set PYTHONPATH=
set PYTHONDONTWRITEBYTECODE=1
cd /d "%~dp0.."
"D:\tabbyAPI\venv\Scripts\python.exe" -I util\package_v172.py %*
exit /b %errorlevel%
