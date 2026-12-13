# RTSP live run on this Windows PC (RTX 3070): go2rtc -> API :8000 -> camera worker @15 FPS.
# Usage:  powershell -ExecutionPolicy Bypass -File .\run-rtsp.ps1 [-NoCamera]
param([switch]$NoCamera)

$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$env:PLATE_DEVICE = '0'                       # cuda:0 detector (YOLO11n fine-tune)
$env:PLATE_DETECTOR_MODEL = 'models/plate_detector.engine'  # TensorRT FP16 export (fallback: models/plate_detector.pt)
$env:PLATE_RTSP_URL = 'rtsp://127.0.0.1:8554/camera'
$env:OPENCV_FFMPEG_CAPTURE_OPTIONS = 'rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;0|probesize;65536|analyzeduration;0'
$py = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
New-Item -ItemType Directory -Force runtime | Out-Null

function Test-Port($port) { [bool](Get-NetTCPConnection -State Listen -LocalPort $port -ErrorAction SilentlyContinue) }

if (-not (Test-Port 8554)) {
    Start-Process -FilePath .\go2rtc.exe -WorkingDirectory $PSScriptRoot `
        -RedirectStandardOutput runtime\go2rtc.log -RedirectStandardError runtime\go2rtc.err.log -WindowStyle Hidden
    Start-Sleep -Seconds 2
    Write-Host 'go2rtc started (8554/1984, config go2rtc.yaml)'
} else { Write-Host 'go2rtc already listening on 8554' }

if (-not (Test-Port 8000)) {
    Start-Process -FilePath $py -ArgumentList '-m','uvicorn','app:app','--host','127.0.0.1','--port','8000' `
        -WorkingDirectory $PSScriptRoot -RedirectStandardOutput runtime\api.log `
        -RedirectStandardError runtime\api.err.log -WindowStyle Hidden
    Write-Host 'API starting on http://127.0.0.1:8000 ...'
} else { Write-Host 'API already listening on 8000' }

if (-not $NoCamera) {
    # --fps 15 (66.7 ms budget); --burst 1: picking sharpest of 3 frames from a 25 FPS source
    # spans ~120 ms and would cap throughput near 8 FPS; temporal voting covers sharpness selection.
    # Temporal dedup 30 s lives in temporal.py; --save stores evidence.
    Start-Process -FilePath $py -ArgumentList 'scripts\camera.py','--source','rtsp://127.0.0.1:8554/camera','--fps','15','--burst','1','--save' `
        -WorkingDirectory $PSScriptRoot -RedirectStandardOutput runtime\camera.log `
        -RedirectStandardError runtime\camera.err.log -WindowStyle Hidden
    Write-Host 'Camera worker started @15 FPS (--save) -> runtime\camera.log'
}
Write-Host 'Web UI: http://127.0.0.1:8000  |  Live tab uses /api/live.mjpg (buffer=1)'
