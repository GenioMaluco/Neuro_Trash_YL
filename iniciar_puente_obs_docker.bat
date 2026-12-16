@echo off
title Puente OBS / VDO.Ninja -> Docker (Neuro_Trash_YL)
cd /d "%~dp0"
if exist ".env\Scripts\python.exe" (
    ".env\Scripts\python.exe" puente_obs_docker.py --kind obs --port 8090
) else (
    python puente_obs_docker.py --kind obs --port 8090
)
pause
