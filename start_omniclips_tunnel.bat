@echo off
title OmniClips Studio - Local Server + Cloudflare Tunnel
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\start_omniclips_tunnel.ps1"
if errorlevel 1 (
    echo.
    pause
)
