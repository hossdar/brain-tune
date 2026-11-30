<#
.SYNOPSIS
Prepare the Modal workspace and save the Secret values written by setup.
#>
[CmdletBinding()]
param()

$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $python -PathType Leaf)) {
    throw 'Install the project dependencies in .venv first.'
}

Push-Location -LiteralPath $root
try {
    & $python -m scripts.setup_modal_workspace
    $setupExitCode = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $setupExitCode
