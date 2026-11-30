@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Missing .venv. Follow the setup instructions in README.md.
    exit /b 1
)
if not exist "data\features.npz" (
    echo Missing data. Run .venv\Scripts\python.exe scripts\prepare_data.py first.
    exit /b 1
)
if not exist "data\images.npz" (
    echo Missing images. Run .venv\Scripts\python.exe scripts\prepare_data.py first.
    exit /b 1
)
set "JUPYTER_CONFIG_DIR=%CD%\.venv\jupyter-config"
set "JUPYTER_RUNTIME_DIR=%CD%\.venv\jupyter-runtime"
set "JUPYTER_PREFER_ENV_PATH=1"
set "PATH=%CD%\.venv\Scripts;%PATH%"
set "IPYTHONDIR=%CD%\.venv\ipython"
set "MPLCONFIGDIR=%CD%\.venv\matplotlib"
".venv\Scripts\python.exe" -m jupyterlab starter.ipynb %*
exit /b %errorlevel%
