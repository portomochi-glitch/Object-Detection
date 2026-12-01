<#
.SYNOPSIS
  Run on the OFFLINE Windows PC, inside the sar-vehicle-obb folder copied from the PC where
  scripts\offline_pack.ps1 ran. Creates .venv, installs everything from offline\wheels without
  internet, checks the models and runs the unit tests.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\offline_install.ps1
  powershell -ExecutionPolicy Bypass -File scripts\offline_install.ps1 -Python 3.12 -SkipTests
#>
param(
    [string]$Python = "3.11",
    [switch]$SkipTests
)
$ErrorActionPreference = "Stop"

function Invoke-Native {
    $exe, $rest = $args
    & $exe @rest
    if ($LASTEXITCODE -ne 0) { throw "failed ($LASTEXITCODE): $exe $rest" }
}

$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$wheels = Join-Path $repo "offline\wheels"
$constraints = Join-Path $repo "offline\constraints.txt"
if (-not (Test-Path $wheels)) { throw "offline\wheels not found: run scripts\offline_pack.ps1 on a PC with internet and copy the folder again" }

Write-Host "== 1/4 models"
foreach ($f in Get-ChildItem weights\* -Include *.pt, *.onnx) {
    if ($f.Length -lt 1MB) { throw "$($f.Name) is a Git LFS pointer, not the model: run offline_pack.ps1 (git lfs pull) and copy again" }
    Write-Host ("   ok  {0}  {1:N1} MB" -f $f.Name, ($f.Length / 1MB))
}

Write-Host "== 2/4 virtual environment (.venv, Python $Python)"
if (-not (Test-Path .venv\Scripts\python.exe)) { Invoke-Native py "-$Python" -m venv .venv }
$vpy = Join-Path $repo ".venv\Scripts\python.exe"

Write-Host "== 3/4 install from offline\wheels (no internet)"
$pip = @($vpy, "-m", "pip", "install", "--no-index", "--find-links", $wheels)
if (Test-Path $constraints) { $pip += @("-c", $constraints) }
Invoke-Native @pip --upgrade pip "setuptools>=68" wheel
Invoke-Native @pip torch torchvision
Invoke-Native @pip -e ".[all]"

Write-Host "== 4/4 checks"
$env:SARVD_OFFLINE = "1"
Invoke-Native $vpy -c "import torch, ultralytics, sarvd; print('   torch', torch.__version__, '| CUDA GPU:', torch.cuda.is_available(), '| ultralytics', ultralytics.__version__)"
if (-not $SkipTests) { Invoke-Native $vpy -m pytest -q }

Write-Host @"

Installed. In every new PowerShell window:
  cd $repo
  .venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope Process Bypass
  `$env:SARVD_OFFLINE = "1"
  sarvd predict -w weights\yolo26s_robust.pt <images> --target-spacing 0.25 --device 0 --out runs\predict
(no NVIDIA GPU: --device cpu). Full workflow: docs\offline_inference.md
"@
