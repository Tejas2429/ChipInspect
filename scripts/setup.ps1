$ErrorActionPreference = 'Stop'
$rootPath = Split-Path $PSScriptRoot -Parent
Set-Location -LiteralPath $rootPath
py -3.12 -m venv .venv
if ($LASTEXITCODE -ne 0) { throw 'Python 3.12 is required. Install it and rerun this script.' }
& .venv\Scripts\python.exe -m pip install -r requirements-cpu.txt
if ($LASTEXITCODE -ne 0) { throw 'CPU PyTorch installation failed.' }
& .venv\Scripts\python.exe -m pip install -r requirements.lock
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
Write-Output 'Setup complete. See README.md for dataset preparation and model training.'
