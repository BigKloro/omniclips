$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$Port = 8000
$ServerLog = Join-Path $ProjectRoot "data\omniclips_server.log"
$ServerErrLog = Join-Path $ProjectRoot "data\omniclips_server.err.log"

$GeneratedToken = $false
if ([string]::IsNullOrWhiteSpace($env:OMNICLIPS_API_TOKEN)) {
    $tokenBytes = New-Object byte[] 32
    $rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
    try {
        $rng.GetBytes($tokenBytes)
    } finally {
        $rng.Dispose()
    }
    $env:OMNICLIPS_API_TOKEN = -join ($tokenBytes | ForEach-Object { $_.ToString("x2") })
    $GeneratedToken = $true
}

Write-Host ""
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  OmniClips Studio - Local Backend + Cloudflare Tunnel" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""

if (-not (Test-Path $PythonExe)) {
    Write-Host "[ERROR] Virtual environment not found at: $PythonExe" -ForegroundColor Red
    Write-Host "Create it first with: uv venv .venv --python 3.11 && uv pip install -e ." -ForegroundColor Yellow
    exit 1
}

$Cloudflared = Get-Command cloudflared -ErrorAction SilentlyContinue
if (-not $Cloudflared) {
    Write-Host "[ERROR] 'cloudflared' is not installed or not on PATH." -ForegroundColor Red
    Write-Host "Install it with:" -ForegroundColor Yellow
    Write-Host "  winget install --id Cloudflare.cloudflared" -ForegroundColor White
    Write-Host "Then reopen this launcher." -ForegroundColor Yellow
    exit 1
}

$DataDir = Join-Path $ProjectRoot "data"
if (-not (Test-Path $DataDir)) {
    New-Item -ItemType Directory -Path $DataDir -Force | Out-Null
}

$ServerProc = $null

try {
    $AlreadyHealthy = $false
    try {
        $resp = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/api/health" -TimeoutSec 2
        if ($resp.status -eq "ok") {
            $AlreadyHealthy = $true
        }
    } catch {
        $AlreadyHealthy = $false
    }

    if ($AlreadyHealthy) {
        Write-Host "[1/2] OmniClips backend is already running on http://127.0.0.1:$Port" -ForegroundColor Green
        if ($GeneratedToken) {
            Write-Host "[WARN] Backend was already running before this launcher generated a token; restart it with OMNICLIPS_API_TOKEN set if remote tunnel auth fails." -ForegroundColor Yellow
        }
    } else {
        Write-Host "[1/2] Starting OmniClips FastAPI backend on http://127.0.0.1:$Port ..." -ForegroundColor Yellow
        $ServerProc = Start-Process `
            -FilePath $PythonExe `
            -ArgumentList @("-m", "uvicorn", "web.bridge:app", "--host", "127.0.0.1", "--port", "$Port") `
            -WorkingDirectory $ProjectRoot `
            -RedirectStandardOutput $ServerLog `
            -RedirectStandardError $ServerErrLog `
            -PassThru `
            -WindowStyle Hidden

        $Ready = $false
        for ($i = 0; $i -lt 30; $i++) {
            if ($ServerProc.HasExited) {
                Write-Host "[ERROR] FastAPI server exited unexpectedly. Last errors:" -ForegroundColor Red
                if (Test-Path $ServerErrLog) {
                    Get-Content $ServerErrLog -Tail 25
                }
                exit 1
            }
            try {
                $resp = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/api/health" -TimeoutSec 2
                if ($resp.status -eq "ok") {
                    $Ready = $true
                    break
                }
            } catch {
                Start-Sleep -Milliseconds 500
            }
        }

        if (-not $Ready) {
            Write-Host "[ERROR] Backend did not become healthy within 15 seconds." -ForegroundColor Red
            if (Test-Path $ServerErrLog) {
                Get-Content $ServerErrLog -Tail 25
            }
            exit 1
        }
        Write-Host "[1/2] Local backend READY at http://127.0.0.1:$Port (logs: data\omniclips_server.log)" -ForegroundColor Green
    }

    Write-Host "[2/2] Starting Cloudflare Quick Tunnel..." -ForegroundColor Yellow
    Write-Host "      Press Ctrl+C to stop both the tunnel and the local server." -ForegroundColor DarkGray
    Write-Host ""

    $ErrorActionPreference = "Continue"
    if (Get-Variable -Name PSNativeCommandUseErrorActionPreference -ErrorAction SilentlyContinue) {
        $PSNativeCommandUseErrorActionPreference = $false
    }

    $UrlAnnounced = $false
    & $Cloudflared.Source tunnel --url "http://127.0.0.1:$Port" 2>&1 | ForEach-Object {
        $line = if ($_ -is [System.Management.Automation.ErrorRecord]) { $_.ToString() } else { "$_" }
        if (-not $UrlAnnounced -and $line -match "(https://[a-z0-9-]+\.trycloudflare\.com)") {
            $TunnelUrl = $Matches[1]
            $UrlAnnounced = $true
            try {
                Set-Clipboard -Value $TunnelUrl
                $CopiedNote = "(COPIED TO CLIPBOARD)"
            } catch {
                $CopiedNote = ""
            }
            Write-Host ""
            Write-Host "============================================================" -ForegroundColor Green
            Write-Host "  OMNICLIPS TUNNEL READY $CopiedNote" -ForegroundColor Green
            Write-Host "  Tunnel URL:   $TunnelUrl" -ForegroundColor White
            Write-Host "  Access Token: $($env:OMNICLIPS_API_TOKEN)" -ForegroundColor Yellow
            Write-Host "  Local UI:     http://127.0.0.1:$Port" -ForegroundColor Cyan
            Write-Host "  Paste the Tunnel URL + Access Token into your Vercel app's Connection Pill." -ForegroundColor Gray
            Write-Host "============================================================" -ForegroundColor Green
            Write-Host ""
        } else {
            Write-Host $line -ForegroundColor DarkGray
        }
    }
}
finally {
    Write-Host ""
    Write-Host "Shutting down OmniClips Studio..." -ForegroundColor Yellow
    if ($ServerProc -and -not $ServerProc.HasExited) {
        try {
            Stop-Process -Id $ServerProc.Id -Force -ErrorAction SilentlyContinue
            Write-Host "Stopped local FastAPI backend (PID $($ServerProc.Id))." -ForegroundColor Green
        } catch {
            # Ignore cleanup errors
        }
    }
}
