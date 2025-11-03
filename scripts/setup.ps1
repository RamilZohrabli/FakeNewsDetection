param(
  [string]$PyVersion = ""  # e.g., "3.11" to force that interpreter via 'py -3.11'
)

$ErrorActionPreference = "Stop"

# Resolve Python launcher/executable
function Resolve-Python {
  if (Get-Command py -ErrorAction SilentlyContinue) {
    if ($PyVersion -and $PyVersion.Trim() -ne '') {
      return @{ exe = 'py'; args = @("-$PyVersion") }
    }
    return @{ exe = 'py'; args = @() }
  }
  elseif (Get-Command python -ErrorAction SilentlyContinue) {
    return @{ exe = 'python'; args = @() }
  }
  else {
    throw "Python not found in PATH. Install Python from python.org and try again."
  }
}

$py = Resolve-Python
$pyExe = $py.exe
$pyArgs = $py.args

function Invoke-Py {
  param(
    [Parameter(Mandatory=$true)][string[]]$Args,
    [switch]$ThrowOnError
  )
  & $pyExe @pyArgs @Args
  $code = $LASTEXITCODE
  if ($ThrowOnError -and $code -ne 0) {
    throw "Python exited with code $code for: $($Args -join ' ')"
  }
  return $code
}

function Invoke-Python {
  param([string]$Code)
  $Code | & $pyExe @pyArgs -
}

Write-Host "==> Python info" -ForegroundColor Cyan
Invoke-Py -Args @('-V') | Out-Null

Write-Host "==> Creating virtual environment (.venv)" -ForegroundColor Cyan
Invoke-Py -Args @('-m','venv','.venv') | Out-Null

$activate = Join-Path (Get-Location) ".venv\Scripts\Activate.ps1"
if (-not (Test-Path $activate)) {
  throw "Activation script not found: $activate"
}
. $activate

# Ensure UTF-8 console for Python
$env:PYTHONIOENCODING = "utf-8"

# After activating venv, force all python invocations to use venv's interpreter
$venvPython = Join-Path (Get-Location) ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) { throw "Venv python not found: $venvPython" }
$pyExe = $venvPython
$pyArgs = @()

Write-Host "==> Upgrading pip/setuptools/wheel" -ForegroundColor Cyan
Invoke-Py -Args @('-m','pip','install','--upgrade','pip','setuptools','wheel') -ThrowOnError | Out-Null

function Install-TorchGpu {
  param([string]$CudaTag)
  Write-Host "==> Installing PyTorch (GPU build: $CudaTag)" -ForegroundColor Cyan
  Invoke-Py -Args @('-m','pip','install','--index-url',"https://download.pytorch.org/whl/$CudaTag",'torch','torchvision','torchaudio') -ThrowOnError | Out-Null
}

function Install-TorchCpu {
  Write-Host "==> Installing PyTorch (CPU build)" -ForegroundColor Yellow
  Invoke-Py -Args @('-m','pip','install','--index-url','https://download.pytorch.org/whl/cpu','torch','torchvision','torchaudio') -ThrowOnError | Out-Null
}

# Warn about Python 3.13 potential wheel gaps
$verLine = & $pyExe @pyArgs '-V' 2>&1  # e.g., "Python 3.13.9"
if ($verLine) {
  $parts = $verLine -split '\s+'
  if ($parts.Length -ge 2) {
    $fullVer = $parts[1]
    $majMin = ($fullVer -split '\.')[0..1] -join '.'
  }
}
$ver = $majMin
if ($ver -and [version]$ver -ge [version]'3.13') {
  Write-Warning "Python $ver detected. Some wheels (e.g., scikit-learn) or CUDA builds may not be available yet. If installs fail, rerun with: -PyVersion 3.11"
}

# Try GPU wheels first (RTX 3060 supports CUDA 12.x)
$torchOk = $false
$cudaTags = @("cu124", "cu121")
foreach ($tag in $cudaTags) {
  try {
    Install-TorchGpu -CudaTag $tag
    $code = Invoke-Py -Args @('-c','import torch')
    if ($code -eq 0) {
      $torchOk = $true
      break
    } else {
      Write-Warning "PyTorch import failed after install attempt for $tag."
    }
  }
  catch {
    Write-Warning "PyTorch install for $tag failed: $($_.Exception.Message)"
  }
}

if (-not $torchOk) {
  try {
    Install-TorchCpu
    $code = Invoke-Py -Args @('-c','import torch')
    if ($code -ne 0) { throw "PyTorch CPU import failed after install." }
  }
  catch {
    Write-Error "PyTorch installation failed. If you're on Python $ver, consider installing Python 3.11 and rerun: scripts\\setup.ps1 -PyVersion 3.11"
    exit 1
  }
}

Write-Host "==> Installing project requirements (prefer wheels)" -ForegroundColor Cyan
try {
  Invoke-Py -Args @('-m','pip','install','--only-binary',':all:', '-r','requirements.txt') -ThrowOnError | Out-Null
}
catch {
  Write-Warning "Wheel-only install failed, retrying with source allowed (may be slow or fail)."
  try {
    Invoke-Py -Args @('-m','pip','install','-r','requirements.txt') -ThrowOnError | Out-Null
  }
  catch {
    Write-Error "Dependency installation failed. If using Python $ver, install Python 3.11 and rerun setup with: -PyVersion 3.11"
    exit 1
  }
}

# Prepare train/validation split if missing
if ((-not (Test-Path -Path 'data\train.csv')) -or (-not (Test-Path -Path 'data\validation.csv'))) {
  Write-Host "==> Creating train/validation split from raw datasets" -ForegroundColor Cyan
  # Run as module so that top-level package imports (utils.*) resolve correctly
  Invoke-Py -Args @('-m','utils.split_data','--datasets','all') -ThrowOnError | Out-Null
}

Write-Host "==> Verifying CUDA availability" -ForegroundColor Cyan
$verify = @"
import torch
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("Device:", torch.cuda.get_device_name(0))
    print("Capability:", torch.cuda.get_device_capability(0))
"@
Invoke-Python -Code $verify

Write-Host "✓ Setup complete." -ForegroundColor Green
