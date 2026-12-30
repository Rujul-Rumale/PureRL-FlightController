@echo off
cd /d "%~dp0"
set PYTHONHOME=
set PYTHONPATH=
set PYTHONNOUSERSITE=1
set PATH=%~dp0runtime;%SystemRoot%\System32;%SystemRoot%
echo Starting REV8 Flight Lab. A previous session will resume automatically.
echo Keep this window open.
echo The dashboard will open automatically. First launch may take a minute.
runtime\python.exe -B -u lab.py --auto
pause
