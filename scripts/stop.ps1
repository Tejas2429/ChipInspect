$ErrorActionPreference = 'Stop'
$rootPath = Split-Path $PSScriptRoot -Parent
$statePath = Join-Path $rootPath 'artifacts\servers.json'
if (Test-Path -LiteralPath $statePath) {
    $state = Get-Content -LiteralPath $statePath | ConvertFrom-Json
    foreach ($processId in @($state.api, $state.ui)) {
        # Windows venv launchers may have a real interpreter child. Stop only our recorded tree.
        Get-CimInstance Win32_Process -Filter "ParentProcessId = $processId" -ErrorAction SilentlyContinue | Where-Object {
            $_.Name -like 'python*' -and ($_.CommandLine -like '*app.main:app*' -or $_.CommandLine -like '*ui/dashboard.py*')
        } | ForEach-Object { Stop-Process -Id $_.ProcessId -ErrorAction SilentlyContinue }
        $processInfo = Get-CimInstance Win32_Process -Filter "ProcessId = $processId" -ErrorAction SilentlyContinue
        if ($processInfo -and ($processInfo.CommandLine -like '*app.main:app*' -or $processInfo.CommandLine -like '*ui/dashboard.py*')) {
            Stop-Process -Id $processId -ErrorAction SilentlyContinue
        }
    }
    Remove-Item -LiteralPath $statePath
}
