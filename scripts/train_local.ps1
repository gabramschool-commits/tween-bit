# Tween-Bit - train and evaluate everything on your own Windows PC.
#
# Run from the project folder, after scripts\setup_local.ps1:
#     powershell -ExecutionPolicy Bypass -File scripts\train_local.ps1               full run
#     powershell -ExecutionPolicy Bypass -File scripts\train_local.ps1 -Ablations    full run + the two ablations
#     powershell -ExecutionPolicy Bypass -File scripts\train_local.ps1 -Quick        5-10 minute test with tiny settings
#     powershell -ExecutionPolicy Bypass -File scripts\train_local.ps1 -Status       show what is done and what is left
#
# You can stop it any time (Ctrl+C, or just shut the PC down) and run the same command again:
# finished steps are skipped and an interrupted training run continues from its last finished epoch.

param(
    [switch]$Quick,
    [switch]$Ablations,
    [switch]$Status,
    [switch]$Force,
    [switch]$NoFlow,
    [int]$Epochs = 15,
    [int]$Batch = 64,
    [int]$Workers = 2
)

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    Write-Host "The Python environment (.venv) is missing. Run this first:" -ForegroundColor Red
    Write-Host "    powershell -ExecutionPolicy Bypass -File scripts\setup_local.ps1"
    exit 1
}

$flags = @("--epochs", "$Epochs", "--batch", "$Batch", "--workers", "$Workers")
if ($Quick)     { $flags += "--quick" }
if ($Ablations) { $flags += "--ablations" }
if ($Status)    { $flags += "--status" }
if ($Force)     { $flags += "--force" }
if ($NoFlow)    { $flags += "--no-flow" }

& $Py -m tweenbit.pipeline @flags
exit $LASTEXITCODE
