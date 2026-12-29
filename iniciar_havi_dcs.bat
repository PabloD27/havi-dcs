@echo off
chcp 65001 >nul
setlocal

cd /d "%~dp0"

set "PYTHON_EXE="
if exist "%USERPROFILE%\.conda\envs\havi-dcs\python.exe" (
    set "PYTHON_EXE=%USERPROFILE%\.conda\envs\havi-dcs\python.exe"
) else if exist "%USERPROFILE%\miniforge3\envs\havi-dcs\python.exe" (
    set "PYTHON_EXE=%USERPROFILE%\miniforge3\envs\havi-dcs\python.exe"
) else if exist "%USERPROFILE%\miniconda3\envs\havi-dcs\python.exe" (
    set "PYTHON_EXE=%USERPROFILE%\miniconda3\envs\havi-dcs\python.exe"
) else (
    set "PYTHON_EXE=python"
)

echo Iniciando havi-dcs (UI v0)...
echo Usando Python: "%PYTHON_EXE%"

"%PYTHON_EXE%" -c "import streamlit" >nul 2>&1
if errorlevel 1 (
    echo.
    echo [ERROR] Streamlit no esta instalado en este entorno.
    echo Ejecuta: "%PYTHON_EXE%" -m pip install streamlit
    pause
    exit /b 1
)

"%PYTHON_EXE%" -m streamlit run "%~dp0app\ui_v0.py"
if errorlevel 1 (
    echo.
    echo [ERROR] La aplicacion se cerro con errores.
    pause
)