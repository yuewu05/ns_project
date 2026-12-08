param(
    [string]$Python = "python",
    [switch]$ReuseInstalledPackages,
    [switch]$DownloadAssets,
    [switch]$WithTrainingData,
    [switch]$NoProxy,
    [ValidateSet('cpu', 'cuda121')]
    [string]$Accelerator = 'cpu',
    [string]$TorchIndexUrl = '',
    [string]$Endpoint = "https://huggingface.co"
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $projectRoot
try {
    if ($TorchIndexUrl) {
        if ($PSBoundParameters.ContainsKey('Accelerator')) { throw 'Choose -Accelerator or -TorchIndexUrl, not both' }
        switch ($TorchIndexUrl.TrimEnd('/')) {
            'https://download.pytorch.org/whl/cpu' { $Accelerator = 'cpu' }
            'https://download.pytorch.org/whl/cu121' { $Accelerator = 'cuda121' }
            default { throw 'Supported TorchIndexUrl values are the official cpu and cu121 indexes' }
        }
    }
    if ($ReuseInstalledPackages -and $Accelerator -ne 'cpu') {
        throw 'CUDA installation requires the isolated install mode; omit -ReuseInstalledPackages'
    }
    if ($WithTrainingData -and -not $DownloadAssets) {
        throw '-WithTrainingData requires -DownloadAssets'
    }
    if (-not (Test-Path -LiteralPath '.venv/Scripts/python.exe')) {
        if ($ReuseInstalledPackages) { & $Python -m venv --system-site-packages .venv }
        else { & $Python -m venv .venv }
        if ($LASTEXITCODE -ne 0) { throw 'Failed to create environment' }
    }
    if ($ReuseInstalledPackages) {
        # Add missing archive readers locally; do not modify the parent Conda environment.
        & .venv/Scripts/python.exe -m pip install h5py==3.12.1 hdf5plugin==5.0.0 zstandard==0.23.0
    } else {
        $requirementsFile = if ($Accelerator -eq 'cuda121') { 'requirements-cuda121.txt' } else { 'requirements-cpu.txt' }
        & .venv/Scripts/python.exe -m pip install -r $requirementsFile
    }
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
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
