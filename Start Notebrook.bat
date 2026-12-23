@echo off
rem Starts Notebrook. The first time, it gets uv (which brings Python) and opens the setup page, which installs everything else (app/launch.py).
rem Everything stays in this folder: uv, Python and their downloads in tools\. Closing this window stops Notebrook.
setlocal
cd /d "%~dp0"
title Notebrook
set "UV_PYTHON_INSTALL_DIR=%CD%\tools\python"
set "UV_CACHE_DIR=%CD%\tools\uv-cache"
set "UV_PYTHON_PREFERENCE=only-managed"
rem a Python or environment that happens to be active elsewhere is not used
for %%v in (VIRTUAL_ENV CONDA_PREFIX PYTHONHOME PYTHONPATH UV_PYTHON UV_PROJECT_ENVIRONMENT) do set "%%v="
set "PATH=%CD%\tools\uv;%CD%\tools\git\cmd;%CD%\tools\ffmpeg\bin;%PATH%"
if exist "tools\uv\uv.exe" goto start

rem uv 0.11.24, the version tested; its checksum is the one its makers publish
echo Getting uv, which brings Python (24 MB)...
if not exist tools mkdir tools
curl.exe -L --fail --retry 5 --retry-all-errors -s -o "tools\uv.zip" "https://github.com/astral-sh/uv/releases/download/0.11.24/uv-x86_64-pc-windows-msvc.zip" || goto nouv
certutil -hashfile "tools\uv.zip" SHA256 | findstr /i /c:"af9573a2e36f7020b18ec5fdde20117aae74bbad3f4acb3dc3fc03319f1aa083" >nul || goto nouv
if not exist "tools\uv" mkdir "tools\uv"
rem Windows' own tar, which reads zip files (Git's, if it comes first on the PATH, doesn't)
"%SystemRoot%\System32\tar.exe" -xf "tools\uv.zip" -C "tools\uv" || goto nouv
del "tools\uv.zip"

:start
uv run --no-project --python 3.11 --with pyyaml==6.0.3 --with psutil==7.2.2 python -m app.launch %*
if errorlevel 1 pause
exit /b

:nouv
echo.
echo uv could not be downloaded. Check the internet connection, then start Notebrook again.
del "tools\uv.zip" 2>nul
pause
exit /b 1
