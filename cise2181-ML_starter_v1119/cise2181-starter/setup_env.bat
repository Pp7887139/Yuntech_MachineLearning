@echo off
rem CISE2181 environment setup for Windows cmd.
rem Double-click this file, or run it from cmd inside the repository folder.
setlocal
cd /c "%~dp0"
set UV_CACHE_DIR = C:\uv-cache
echo === CISE2181 environment setup ===

rem Keep uv's download cache and Python on D: when it exists (C: may be reset on ST301).
if not defined UV_CACHE_DIR if exist C:\ set "UV_CACHE_DIR=C:\uv-cache"
if not defined UV_PYTHON_INSTALL_DIR if exist c:\ set "UV_PYTHON_INSTALL_DIR=C:\uv-python"

rem A conda environment that is switched on can confuse the setup.
if defined CONDA_PREFIX echo Note: a conda environment is active. uv ignores it and uses .venv in this folder.

where uv >nul 2>nul
if errorlevel 1 (
  echo uv not found. Installing uv for this user...
  powershell -NoProfile -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  set "PATH=%USERPROFILE%\.local\bin;%PATH%"
)
uv --version
if errorlevel 1 (
  echo [ERROR] uv is still not available. Close this window, open a new cmd and run setup_env.bat again.
  goto :fail
)

echo.
echo === Installing packages (first time: several GB for PyTorch, please wait) ===
uv sync
if errorlevel 1 (
  echo [ERROR] uv sync failed. See "Troubleshooting" in README.md.
  goto :fail
)

echo.
echo === Checking the environment ===
uv run python check_env.py
if errorlevel 1 goto :fail

echo.
echo Done. Start Jupyter with:  uv run jupyter lab
endlocal
pause
exit /b 0

:fail
endlocal
pause
exit /b 1
