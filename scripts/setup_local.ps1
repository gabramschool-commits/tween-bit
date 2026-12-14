# Tween-Bit - one-time setup for training on your own Windows PC (NVIDIA GPU).
#
# Run from the project folder (the one that contains tweenbit\ and requirements.txt):
#     powershell -ExecutionPolicy Bypass -File scripts\setup_local.ps1
#
# What it does:
#   1. checks the NVIDIA GPU and which CUDA version its driver supports
#   2. checks Python (3.10 to 3.13)
#   3. creates a private Python environment in .venv\
#   4. installs PyTorch with GPU support (the build that matches your driver) and the other packages
#   5. unzips tween-bit-data.zip into data\tweenbit\ if the dataset is not there yet
#   6. prints a final check
#
# Safe to run again: finished parts are skipped.

param(
    [string]$Cuda = "",      # force a PyTorch build, e.g. -Cuda cu126 (default: picked from your driver)
    [string]$DataZip = ""    # path to tween-bit-data.zip if it is somewhere unusual
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

function Say($text)  { Write-Host "`n== $text" -ForegroundColor Cyan }
function Ok($text)   { Write-Host "   OK  $text" -ForegroundColor Green }
function Warn($text) { Write-Host "   !!  $text" -ForegroundColor Yellow }
function Fail($text) { Write-Host "`n   XX  $text`n" -ForegroundColor Red; exit 1 }

if (-not (Test-Path "tweenbit\train.py")) {
    Fail "Run this from the project folder (the one with tweenbit\ and requirements.txt). Current folder: $Root"
}

# ---------------------------------------------------------------- 1. GPU
Say "1/6  Checking the NVIDIA GPU"
$driverCuda = $null
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    $smi = (& nvidia-smi | Out-String)
    if ($smi -match "CUDA Version:\s*([0-9]+\.[0-9]+)") { $driverCuda = [version]$Matches[1] }
    $gpu = (& nvidia-smi "--query-gpu=name,memory.total" "--format=csv,noheader" | Select-Object -First 1)
    Ok "GPU: $gpu"
    if ($driverCuda) { Ok "Your driver supports CUDA up to $driverCuda" }
} else {
    Warn "nvidia-smi was not found. Install or update the NVIDIA driver (nvidia.com/drivers), then run this again."
    Warn "Without it, training runs on the CPU, which is far too slow for the full dataset."
}

# pick the PyTorch build: newest one the driver can run
if (-not $Cuda) {
    if     ($driverCuda -and $driverCuda -ge [version]"13.2") { $Cuda = "cu132" }
    elseif ($driverCuda -and $driverCuda -ge [version]"13.0") { $Cuda = "cu130" }
    elseif ($driverCuda -and $driverCuda -ge [version]"12.6") { $Cuda = "cu126" }
    elseif ($driverCuda) {
        $Cuda = "cu126"
        Warn "Your driver is older than CUDA 12.6. If the GPU check at the end fails, update the NVIDIA driver."
    } else { $Cuda = "cpu" }
}
Ok "PyTorch build to install: $Cuda"

# ---------------------------------------------------------------- 2. Python
Say "2/6  Checking Python"
if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Fail "Python was not found. Install Python 3.12 from python.org and tick 'Add python.exe to PATH', then open a NEW PowerShell window."
}
$pyver = (& python -c "import sys; print('%d.%d' % sys.version_info[:2])")
if (-not $pyver) {
    Fail "The 'python' command is only the Microsoft Store shortcut. Install Python 3.12 from python.org and tick 'Add python.exe to PATH', then open a NEW PowerShell window."
}
if ([version]$pyver -lt [version]"3.10") { Fail "Python $pyver is too old. Install Python 3.12 from python.org." }
if ([version]$pyver -gt [version]"3.13") { Warn "Python $pyver is very new; if PyTorch fails to install, install Python 3.12." }
Ok "Python $pyver"

# ---------------------------------------------------------------- 3. environment
Say "3/6  Creating the Python environment (.venv)"
$Py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    & python -m venv .venv
    if ($LASTEXITCODE -ne 0) { Fail "Could not create .venv" }
    Ok "Created .venv"
} else { Ok ".venv already exists" }
& $Py -m pip install --upgrade pip --quiet
if ($LASTEXITCODE -ne 0) { Fail "pip upgrade failed (check your internet connection)" }

# ---------------------------------------------------------------- 4. packages
Say "4/6  Installing PyTorch ($Cuda) and the other packages (a few minutes, about 3 GB)"
$probe = "exec('try:\n import torch\n print(torch.cuda.is_available())\nexcept Exception:\n print(False)')"
$haveCuda = (& $Py -c $probe)
if ($haveCuda -eq "True") {
    Ok "PyTorch with GPU support is already installed"
} else {
    if ($Cuda -ne "cpu") {
        # replace a CPU-only build if one is installed
        & $Py -m pip uninstall -y torch torchvision --quiet
    }
    & $Py -m pip install torch torchvision --index-url "https://download.pytorch.org/whl/$Cuda"
    if ($LASTEXITCODE -ne 0) { Fail "PyTorch install failed. Try: powershell -ExecutionPolicy Bypass -File scripts\setup_local.ps1 -Cuda cu126" }
}
& $Py -m pip install -r requirements.txt --quiet
if ($LASTEXITCODE -ne 0) { Fail "Installing requirements.txt failed" }
Ok "Packages installed"

# ---------------------------------------------------------------- 5. dataset
Say "5/6  Dataset"
if (Test-Path "data\tweenbit\train.npz") {
    Ok "data\tweenbit\ already present"
} else {
    $candidates = @($DataZip,
                    (Join-Path $Root "tween-bit-data.zip"),
                    (Join-Path (Split-Path -Parent $Root) "tween-bit-data.zip"),
                    (Join-Path $env:USERPROFILE "Downloads\tween-bit-data.zip")) | Where-Object { $_ }
    $zip = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
    if ($zip) {
        Ok "Unzipping $zip"
        Expand-Archive -Path $zip -DestinationPath $Root -Force
    } else {
        Warn "tween-bit-data.zip not found. Building the dataset from the LPC sprites instead (about 8 minutes, needs git)."
        & $Py -m tweenbit.build_dataset --download
        if ($LASTEXITCODE -ne 0) { Fail "Dataset build failed. Put tween-bit-data.zip in your Downloads folder and run this again." }
    }
}
if (-not (Test-Path "data\tweenbit\train.npz")) { Fail "data\tweenbit\train.npz is still missing" }
& $Py -c "import json; s=json.load(open('data/tweenbit/stats.json')); [print('   %-5s %6d triplets  sha1 %s' % (k, v['triplets_gap1_and_gap2'], v['frames_sha1'])) for k, v in s['splits'].items()]"

# ---------------------------------------------------------------- 6. final check
Say "6/6  Final check"
& $Py -c "import torch, torchvision, numpy, PIL, matplotlib; print('   torch', torch.__version__, '| GPU available:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU')"
$gpuOk = (& $Py -c $probe)
if ($gpuOk -eq "True") {
    Write-Host "`nSetup complete. Next:  powershell -ExecutionPolicy Bypass -File scripts\train_local.ps1`n" -ForegroundColor Green
} else {
    Warn "PyTorch cannot see the GPU. Update the NVIDIA driver, then run this script again (it will reinstall PyTorch)."
    Warn "You can still test everything quickly on the CPU with:  scripts\train_local.ps1 -Quick"
}
