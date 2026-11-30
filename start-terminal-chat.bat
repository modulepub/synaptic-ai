@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
where python >nul 2>nul
if %errorlevel%==0 (
  set "PY=python"
) else (
  set "PY=C:\Users\gongshi\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe"
)
set PYTHONUTF8=1
"%PY%" run.py chat
pause
