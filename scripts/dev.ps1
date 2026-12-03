#Requires -Version 5.1
$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
$frontend = Join-Path $root 'frontend'
$python = Join-Path $root '.venv/Scripts/python.exe'
$vite = 'node_modules/vite/bin/vite.js'
$node = Get-Command node -CommandType Application -ErrorAction SilentlyContinue

if (-not $node -or -not (Test-Path -LiteralPath $python -PathType Leaf) -or
    -not (Test-Path -LiteralPath (Join-Path $frontend $vite) -PathType Leaf)) {
    throw 'Missing local dependencies. See the setup steps in README.md.'
}

[ValidateRange(1, 65535)][int]$apiPort = if ($env:OPTILAB_API_PORT) { $env:OPTILAB_API_PORT } else { 8000 }
[ValidateRange(1, 65535)][int]$uiPort = if ($env:OPTILAB_UI_PORT) { $env:OPTILAB_UI_PORT } else { 5173 }

$backendProcess = $null
$frontendProcess = $null
try {
    $backendProcess = Start-Process -FilePath $python -WorkingDirectory $root -NoNewWindow -PassThru `
        -ArgumentList '-m', 'uvicorn', 'optilab.api.server:app', '--host', '127.0.0.1', '--port', $apiPort
    $frontendProcess = Start-Process -FilePath $node.Source -WorkingDirectory $frontend -NoNewWindow -PassThru `
        -ArgumentList $vite, '--host', '127.0.0.1', '--port', $uiPort, '--strictPort'

    # Wait for either server without blocking PowerShell's Ctrl+C handler.
    while (-not $backendProcess.HasExited -and -not $frontendProcess.HasExited) {
        Start-Sleep -Milliseconds 200
    }
    $exitCode = if ($backendProcess.HasExited) { $backendProcess.ExitCode } else { $frontendProcess.ExitCode }
} finally {
    foreach ($server in $backendProcess, $frontendProcess) {
        if ($null -ne $server -and -not $server.HasExited) {
            Stop-Process -InputObject $server -ErrorAction SilentlyContinue
        }
    }
}

exit $exitCode
