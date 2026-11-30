<#
.SYNOPSIS
Plan, check, or deploy a Modal target against an explicit profile and environment.

.DESCRIPTION
Plan prints the selected commands using local model and resource settings.
Check reads environment, Volume, Dict, Secret, and dashboard names.
Deploy runs those checks, then deploys only the selected target.
LoraModels selects adapter-serving models and, for SFT, which models accept training jobs.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [ValidateNotNullOrEmpty()]
    [string]$Profile,

    [Parameter(Mandatory)]
    [ValidateNotNullOrEmpty()]
    [string]$Environment,

    [ValidateSet('Plan', 'Check', 'Deploy')]
    [string]$Mode = 'Plan',

    [ValidateSet('Dashboard', 'Inference', 'Sft', 'Both')]
    [string]$Target = 'Both',

    [ValidateRange(2, 1200)]
    [int]$DashboardIdleSeconds = 60,

    [string[]]$InferenceModels = @('qwen3-0.6b'),
    [AllowEmptyCollection()]
    [string[]]$LoraModels = @('qwen3-0.6b'),

    [ValidateNotNullOrEmpty()]
    [string]$Tag = 'sft-v1'
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\python.exe'
$modal = Join-Path $root '.venv\Scripts\modal.exe'
$deployInference = $Target -in @('Inference', 'Both')
$deploySft = $Target -in @('Sft', 'Both')

if ($PSBoundParameters.ContainsKey('DashboardIdleSeconds') -and $Target -ne 'Dashboard') {
    throw '-DashboardIdleSeconds requires -Target Dashboard.'
}

function Invoke-ModalCommand {
    param([string[]]$Arguments)
    & $modal @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Modal CLI failed while executing '$($Arguments[0])'."
    }
}

function Read-ModalList {
    param([string[]]$Arguments)
    $output = Invoke-ModalCommand ($Arguments + '--json')
    return ($output -join [Environment]::NewLine | ConvertFrom-Json)
}

function Assert-WorkspaceNames {
    param([string]$Kind, [string[]]$Required, [string[]]$Actual)
    $missing = @($Required | Where-Object { $_ -cnotin $Actual })
    if ($missing.Count) {
        throw "Missing $($Kind) in environment '$Environment': $($missing -join ', ')."
    }
}

if (!(Test-Path -LiteralPath $python -PathType Leaf) -or !(Test-Path -LiteralPath $modal -PathType Leaf)) {
    throw 'Install the local project virtual environment and pinned Modal CLI first.'
}

# Import settings only. Dojo's dashboard name comes from the installed package,
# and resource names come from the same module the apps use at deployment.
$readConfig = @"
import json
from modal_dojo.common.dashboard import DASHBOARD_APP_NAME
from modal_plane import config as c

print(json.dumps({
    "models": list(c.MODELS),
    "inference_app": c.INFERENCE_APP,
    "sft_app": c.SFT_APP,
    "dojo_dashboard": DASHBOARD_APP_NAME,
    "inference_volumes": [c.HF_VOLUME, c.ADAPTER_VOLUME],
    "dataset_volume": c.DATASET_VOLUME,
    "inference_dict": c.ADAPTERS_DICT,
    "sft_dicts": [c.DATASETS_DICT, c.JOBS_DICT, c.CLAIMS_DICT],
}))
"@

# Restore the caller environment after passing the release settings to Modal.
# UTF-8 keeps CLI JSON and output readable.
$managed = @('ENABLED_INFERENCE_MODELS', 'ENABLED_LORA_MODELS', 'SFT_USE_HUGGINGFACE_SECRET', 'PYTHONUTF8')
$saved = @{}
foreach ($name in $managed) {
    $saved[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
}

Push-Location -LiteralPath $root
try {
    $env:PYTHONUTF8 = '1'
    if ($Target -eq 'Dashboard') {
        Write-Host "Mode $Mode | Profile $Profile | Environment $Environment | Target Dashboard"
        Write-Host "Dashboard minimum containers: 0 | Idle window: $DashboardIdleSeconds seconds"
        Write-Host 'Dashboard maintenance schedules: disabled'
        if ($Mode -eq 'Plan') { return }

        $environments = @(Read-ModalList @('environment', 'list', '--profile', $Profile))
        Assert-WorkspaceNames 'environment' @($Environment) @($environments.name)
        if ($Mode -eq 'Check') {
            Write-Host "Dashboard environment '$Environment' exists."
            return
        }

        & $python -m scripts.deploy_dojo_dashboard --profile $Profile --environment $Environment --idle-seconds $DashboardIdleSeconds
        if ($LASTEXITCODE -ne 0) { throw 'Dojo Dashboard deployment failed.' }
        return
    }

    $manifest = & $python -c $readConfig
    if ($LASTEXITCODE -ne 0) { throw 'Could not read the local application settings.' }
    $config = $manifest | ConvertFrom-Json

    foreach ($model in $LoraModels) {
        if ($model -cnotin $config.models) { throw "Unknown LoRA model '$model'." }
    }
    if ($deployInference) {
        if (!$InferenceModels.Count) { throw 'Select at least one inference model.' }
        foreach ($model in $InferenceModels) {
            if ($model -cnotin $config.models) { throw "Unknown model '$model'." }
        }
        foreach ($model in $LoraModels) {
            if ($model -cnotin $InferenceModels) { throw "LoRA model '$model' has no enabled inference origin." }
        }
    }

    $scope = @('--profile', $Profile, '--env', $Environment)
    $volumes = @($config.inference_volumes)
    $dicts = @($config.inference_dict)
    $secrets = @('sft-saas-keys', 'sft-publisher')
    if ($deploySft) {
        $volumes += $config.dataset_volume
        $dicts += $config.sft_dicts
        $secrets += @('sft-relay', 'sft-dojo-sdk')
    }

    $deployments = @()
    if ($deployInference) {
        $deployments += @{ Name = $config.inference_app; Entrypoint = 'modal/inference_service.py' }
    }
    if ($deploySft) {
        $deployments += @{ Name = $config.sft_app; Entrypoint = 'modal/sft_service.py' }
    }
    $release = @('deploy') + $scope + @('--strategy', 'rolling', '--tag', $Tag)

    Write-Host "Mode $Mode | Profile $Profile | Environment $Environment | Target $Target"
    Write-Host "Required Volumes: $($volumes -join ', ')"
    Write-Host "Required Dicts: $($dicts -join ', ')"
    Write-Host "Required Secrets: $($secrets -join ', ')"
    if ($deploySft) {
        Write-Host "Required deployed dashboard: $($config.dojo_dashboard)"
        Write-Host "SFT models: $($LoraModels -join ', ')"
    }
    if ($deployInference) {
        Write-Host "Inference models: $($InferenceModels -join ', ') | LoRA models: $($LoraModels -join ', ')"
    }
    foreach ($app in $deployments) { Write-Host "modal $($release -join ' ') $($app.Entrypoint)" }
    if ($Mode -eq 'Plan') { return }

    # Workspace checks inspect names and app state. Secret values and GPU quota
    # are reviewed in the workspace using the deployment prerequisites.
    $environments = @(Read-ModalList @('environment', 'list', '--profile', $Profile))
    Assert-WorkspaceNames 'environment' @($Environment) @($environments.name)
    $volumeList = @(Read-ModalList (@('volume', 'list') + $scope))
    $dictList = @(Read-ModalList (@('dict', 'list') + $scope))
    $secretList = @(Read-ModalList (@('secret', 'list') + $scope))
    Assert-WorkspaceNames 'Volumes' $volumes @($volumeList.Name)
    Assert-WorkspaceNames 'Dicts' $dicts @($dictList.Name)
    Assert-WorkspaceNames 'Secrets' $secrets @($secretList.Name)
    if ($deploySft) {
        $apps = @(Read-ModalList (@('app', 'list') + $scope))
        $activeApps = @($apps | Where-Object { $_.State -eq 'deployed' })
        Assert-WorkspaceNames 'Dojo Dashboard app' @($config.dojo_dashboard) @($activeApps.Description)
    }

    Write-Host 'Workspace name and dashboard checks passed.'
    if ($Mode -eq 'Check') { return }

    # A first deployment can run in two passes so the private origins are
    # available before the SFT relay secret is filled in.
    $env:ENABLED_INFERENCE_MODELS = $InferenceModels -join ','
    # A comma preserves an explicitly empty list in Windows PowerShell 5.1.
    $env:ENABLED_LORA_MODELS = if ($LoraModels.Count) { $LoraModels -join ',' } else { ',' }
    $env:SFT_USE_HUGGINGFACE_SECRET = if ('huggingface-secret' -cin $secretList.Name) { '1' } else { '0' }
    foreach ($app in $deployments) {
        Write-Host "Deploying $($app.Name)"
        Invoke-ModalCommand ($release + $app.Entrypoint)
    }
} finally {
    foreach ($name in $managed) {
        [Environment]::SetEnvironmentVariable($name, $saved[$name], 'Process')
    }
    Pop-Location
}
