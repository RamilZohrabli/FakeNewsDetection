param(
  [string]$ApiKey = "",
  [int]$Port = 8000,
  [string]$BindHost = "0.0.0.0"
)

$ErrorActionPreference = "Stop"

# Activate venv
$activate = Join-Path (Get-Location) ".venv\Scripts\Activate.ps1"
if (-not (Test-Path $activate)) { throw "Venv not found. Run scripts/setup.ps1 first." }
. $activate

if ($ApiKey) {
  $env:API_KEY = $ApiKey
}

Write-Host ("Starting API on http://{0}:{1} (API key set: {2})" -f $BindHost, $Port, [bool]$ApiKey) -ForegroundColor Cyan
uvicorn app.main:app --host $BindHost --port $Port
