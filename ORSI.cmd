@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "ORSI_ROOT=%~dp0"
set "ORSI_BUILDER=%ORSI_ROOT%packaging\build-portable-runtime.ps1"
set "ORSI_POWERSHELL=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
if exist "%SystemRoot%\Sysnative\WindowsPowerShell\v1.0\powershell.exe" set "ORSI_POWERSHELL=%SystemRoot%\Sysnative\WindowsPowerShell\v1.0\powershell.exe"
set "PATH=%ORSI_ROOT%runtime\development-tools\python;%ORSI_ROOT%runtime\python;%ORSI_ROOT%runtime\development-tools\node;%ORSI_ROOT%runtime\python\git\cmd;%ORSI_ROOT%runtime\development-tools\git\cmd;%PATH%"
if /I "%~1"=="skill" goto skill
if /I "%~1"=="--verify-bootstrap" goto verify
if not exist "%ORSI_BUILDER%" goto prebuilt

"%ORSI_POWERSHELL%" -NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "%ORSI_BUILDER%" -Launch
if errorlevel 1 goto failed
exit /b 0

:verify
if not exist "%ORSI_BUILDER%" (
    echo O.R.S.I. setup files are missing. Extract the complete source ZIP to run setup verification.
    exit /b 1
)
"%ORSI_POWERSHELL%" -NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "%ORSI_BUILDER%"
exit /b %errorlevel%

:prebuilt
rem Portable exports contain a prepared runtime and omit the source installer.
set "ORSI_PYTHON=%ORSI_ROOT%runtime\python\pythonw.exe"
if not exist "%ORSI_ROOT%runtime\READY.txt" goto failed
if not exist "%ORSI_PYTHON%" goto failed
cd /d "%ORSI_ROOT%" || goto failed
set "PATH=%ORSI_ROOT%runtime\python\Lib\site-packages\nvidia\cu13\bin\x86_64;%PATH%"
start "O.R.S.I." "%ORSI_PYTHON%" -I -B -m app.main
if errorlevel 1 goto failed
exit /b 0

:failed
echo O.R.S.I. could not start. Extract the complete source ZIP before running ORSI.cmd.
echo Setup log, if setup could write it: "%ORSI_ROOT%runtime\.bootstrap\install.log"
pause
exit /b 1

:skill
if exist "%ORSI_BUILDER%" (
    "%ORSI_POWERSHELL%" -NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -File "%ORSI_BUILDER%" -Quiet
    if errorlevel 1 exit /b 1
)
set "ORSI_PYTHON=%ORSI_ROOT%runtime\python\python.exe"
if not exist "%ORSI_PYTHON%" (
    echo O.R.S.I portable console runtime is missing.
    exit /b 1
)
"%ORSI_PYTHON%" -I -B "%ORSI_ROOT%app\main.py" %*
exit /b %errorlevel%
