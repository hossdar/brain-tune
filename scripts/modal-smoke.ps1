<#
.SYNOPSIS
Compile the Modal apps and run the offline acceptance suite.
#>
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $projectRoot '.venv\Scripts\python.exe'
Push-Location -LiteralPath $projectRoot
try {
    # Local import and fake-transport tests exercise app registration, HTTP,
    # tenant isolation, and lifecycle handling without Modal credentials.
    & $python -m compileall -q modal modal_plane
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $python -m unittest discover -s tests/modal_plane -v
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}
