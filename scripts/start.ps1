param([int]$ApiPort = 8017, [int]$UiPort = 8517)
$ErrorActionPreference = 'Stop'
$rootPath = Split-Path $PSScriptRoot -Parent
$pythonPath = Join-Path $rootPath '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) { throw 'Run scripts\setup.ps1 first.' }
$logPath = Join-Path $rootPath 'artifacts\logs'
New-Item -ItemType Directory -Force -Path $logPath | Out-Null
foreach ($port in @($ApiPort, $UiPort)) {
    if (Get-NetTCPConnection -State Listen -LocalPort $port -ErrorAction SilentlyContinue) { throw "Port $port is already in use. Choose another port or stop this project's server." }
}
$env:CHIPINSPECT_API_URL = "http://127.0.0.1:$ApiPort"
$apiProcess = Start-Process -FilePath $pythonPath -ArgumentList @('-m','uvicorn','app.main:app','--host','127.0.0.1','--port',"$ApiPort") -WorkingDirectory $rootPath -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $logPath 'api.log') -RedirectStandardError (Join-Path $logPath 'api-error.log')
$uiProcess = Start-Process -FilePath $pythonPath -ArgumentList @('-m','streamlit','run','ui/dashboard.py','--server.address','127.0.0.1','--server.port',"$UiPort") -WorkingDirectory $rootPath -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $logPath 'ui.log') -RedirectStandardError (Join-Path $logPath 'ui-error.log')
@{ api = $apiProcess.Id; ui = $uiProcess.Id; apiPort = $ApiPort; uiPort = $UiPort } | ConvertTo-Json | Set-Content (Join-Path $rootPath 'artifacts\servers.json')
$startupDeadline = (Get-Date).AddSeconds(60)
$started = $false
while ((Get-Date) -lt $startupDeadline) {
    try {
        $apiHealth = Invoke-WebRequest -Uri "http://127.0.0.1:$ApiPort/health" -TimeoutSec 2
        $uiHealth = Invoke-WebRequest -Uri "http://127.0.0.1:$UiPort/_stcore/health" -TimeoutSec 2
        if ($apiHealth.StatusCode -eq 200 -and $uiHealth.StatusCode -eq 200) { $started = $true; break }
    } catch { }
    if ($apiProcess.HasExited -or $uiProcess.HasExited) { break }
    Start-Sleep -Milliseconds 300
}
if (-not $started) {
    & (Join-Path $PSScriptRoot 'stop.ps1')
    throw "Application startup failed. Check the API and UI logs in $logPath."
}
Write-Output "Dashboard: http://127.0.0.1:$UiPort"
Write-Output "API docs: http://127.0.0.1:$ApiPort/docs"
