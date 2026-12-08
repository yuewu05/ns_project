param(
    [string]$Python = "python",
    [switch]$ReuseInstalledPackages,
    [switch]$DownloadAssets,
    [switch]$WithTrainingData,
    [switch]$NoProxy,
    [string]$TorchIndexUrl = "https://download.pytorch.org/whl/cpu",
    [string]$Endpoint = "https://huggingface.co"
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $projectRoot
try {
    if (-not (Test-Path -LiteralPath '.venv/Scripts/python.exe')) {
        if ($ReuseInstalledPackages) { & $Python -m venv --system-site-packages .venv }
        else { & $Python -m venv .venv }
        if ($LASTEXITCODE -ne 0) { throw 'Failed to create environment' }
    }
    if ($ReuseInstalledPackages) {
        # Add missing archive readers locally; do not modify the parent Conda environment.
        & .venv/Scripts/python.exe -m pip install h5py==3.12.1 hdf5plugin==5.0.0 zstandard==0.23.0
    } else {
        & .venv/Scripts/python.exe -m pip install torch==2.3.0 torchvision==0.18.0 --index-url $TorchIndexUrl
        if ($LASTEXITCODE -ne 0) { throw 'PyTorch installation failed' }
        & .venv/Scripts/python.exe -m pip install -r requirements.txt
    }
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
    if ($WithTrainingData -and -not $DownloadAssets) {
        throw '-WithTrainingData requires -DownloadAssets'
    }
    if ($DownloadAssets) {
        $fetchArgs = @('scripts/fetch_assets.py', '--endpoint', $Endpoint)
        if ($NoProxy) { $fetchArgs += '--no-proxy' }
        if ($WithTrainingData) { $fetchArgs += '--with-training-data' }
        & .venv/Scripts/python.exe @fetchArgs
        if ($LASTEXITCODE -ne 0) { throw 'Asset download failed' }
    } else {
        $fetchArgs = @('scripts/fetch_assets.py', '--sources-only')
        if ($NoProxy) { $fetchArgs += '--no-proxy' }
        & .venv/Scripts/python.exe @fetchArgs
        if ($LASTEXITCODE -ne 0) { throw 'Source dependency download failed' }
    }
} finally { Pop-Location }
