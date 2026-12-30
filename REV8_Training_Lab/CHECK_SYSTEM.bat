@echo off
cd /d "%~dp0"
set PYTHONHOME=
set PYTHONPATH=
set PYTHONNOUSERSITE=1
set PATH=%~dp0runtime;%SystemRoot%\System32;%SystemRoot%
runtime\python.exe -B -u lab.py --check
pause
