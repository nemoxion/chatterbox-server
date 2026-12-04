param(
    [string]$Python = 'python',
    [ValidateSet('auto', 'cuda', 'xpu')][string]$Device = 'auto', # cuda = NVIDIA, xpu = Intel Arc
    [switch]$SkipModels,
    [switch]$Alignment
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if ($Device -eq 'auto') {
    $gpus = @((Get-CimInstance Win32_VideoController).Name)
    if ($gpus -match 'NVIDIA') { $Device = 'cuda' }
    elseif ($gpus -match 'Intel.*Arc') { $Device = 'xpu' }
    else { throw "No NVIDIA or Intel Arc GPU found ($($gpus -join ', ')). Pass -Device cuda or -Device xpu to override." }
}
Write-Output "Setting up for $Device"
& $Python -c "import sys; assert sys.version_info[:2] == (3, 11), 'Use Python 3.11 for this pinned Windows setup'"
if ($LASTEXITCODE -ne 0) { throw 'Python 3.11 is required. Pass -Python with its executable path.' }
if (-not (Test-Path -LiteralPath '.venv\Scripts\python.exe')) {
    & $Python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Environment creation failed' }
}
$envPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
& $envPython -c "import sys; assert sys.version_info[:2] == (3, 11)"
if ($LASTEXITCODE -ne 0) { throw 'Existing virtual environment must use Python 3.11' }
& $envPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw 'pip upgrade failed' }
if ($Device -eq 'cuda') {
    $lockFile = 'requirements-windows-cu124.lock.txt'
    & $envPython scripts/download_artifacts.py --group cuda
    if ($LASTEXITCODE -ne 0) { throw 'CUDA download failed' }
    & $envPython -m pip install '.downloads/torch-2.6.0+cu124-cp311-cp311-win_amd64.whl' '.downloads/torchaudio-2.6.0+cu124-cp311-cp311-win_amd64.whl'
} else {
    $lockFile = 'requirements-windows-xpu.lock.txt'
    & $envPython -m pip install torch==2.11.0+xpu torchaudio==2.11.0+xpu --index-url https://download.pytorch.org/whl/xpu
}
if ($LASTEXITCODE -ne 0) { throw 'PyTorch installation failed' }
& $envPython -m pip install -r $lockFile
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
& $envPython -m pip install --no-deps -e .
if ($LASTEXITCODE -ne 0) { throw 'Chatterbox installation failed' }
& $envPython -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Dependency check failed' }
& $envPython -c "import torch; gpu = torch.$Device; assert gpu.is_available(), '$Device unavailable'; print(gpu.get_device_name(0))"
if ($LASTEXITCODE -ne 0) { throw 'GPU verification failed. Update the graphics driver and try again.' }
if (-not $SkipModels) {
    & $envPython scripts/download_artifacts.py --group models
    if ($LASTEXITCODE -ne 0) { throw 'Model download failed' }
}
if ($Alignment) {
    & $envPython scripts/download_artifacts.py --group alignment
    if ($LASTEXITCODE -ne 0) { throw 'Alignment model download failed' }
}
Write-Output 'Setup complete. Run .\Start.ps1 to start the server.'
