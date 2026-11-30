@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

rem Prefer Python on PATH; fall back to the bundled runtime.
where python >nul 2>nul
if %errorlevel%==0 (
  set "PY=python"
) else (
  set "PY=C:\Users\gongshi\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe"
)

set PYTHONUTF8=1
echo.
echo   uont - local chat UI
echo   -------------------------------
echo   Starting... browser URL will be printed below.
echo.

"%PY%" run.py web --port 8777
echo.
echo Server stopped. Press any key to close.
pause >nul
