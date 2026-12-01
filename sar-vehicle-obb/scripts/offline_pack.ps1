<#
.SYNOPSIS
  Run on a Windows PC WITH internet. Collects everything sarvd needs on an offline Windows PC:
  the trained models (Git LFS) and every Python wheel, into weights\ and offline\.
  Then copy the whole sar-vehicle-obb folder to the offline PC and run scripts\offline_install.ps1 there.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\offline_pack.ps1              # offline PC has an NVIDIA GPU
  powershell -ExecutionPolicy Bypass -File scripts\offline_pack.ps1 -Cpu         # offline PC has no NVIDIA GPU
  powershell -ExecutionPolicy Bypass -File scripts\offline_pack.ps1 -Python 3.12 # offline PC runs Python 3.12

.NOTES
  -Python must be the Python version installed on the OFFLINE PC (wheels are version specific), and that
  version must also be installed here (py launcher: "py -0" lists them).
#>
param(
    [string]$Python = "3.11",
    [switch]$Cpu,
    [string]$Cuda = "cu124"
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
New-Item -ItemType Directory -Force $wheels | Out-Null

Write-Host "== 1/3 trained models (Git LFS)"
Invoke-Native git lfs install
Invoke-Native git lfs pull
$models = @(Get-ChildItem weights\* -Include *.pt, *.onnx)
if ($models.Count -eq 0) { throw "no models in weights\ - is this the sived-scene-split branch (or main after the merge)?" }
foreach ($f in $models) {
    if ($f.Length -lt 1MB) { throw "$($f.Name) is $($f.Length) bytes: still a Git LFS pointer. Install git-lfs (https://git-lfs.com) and re-run." }
    Write-Host ("   ok  {0}  {1:N1} MB" -f $f.Name, ($f.Length / 1MB))
}

Write-Host "== 2/3 Python $Python wheels"
$py = @("py", "-$Python")
Invoke-Native @py -c "import sys; print('   using Python', sys.version.split()[0])"
$index = if ($Cpu) { "https://download.pytorch.org/whl/cpu" } else { "https://download.pytorch.org/whl/$Cuda" }
Invoke-Native @py -m pip download -d $wheels pip "setuptools>=68" wheel
Invoke-Native @py -m pip download -d $wheels torch torchvision --index-url $index

# Pin the torch build just downloaded, so neither the download below nor the offline install swaps it for
# a newer CPU-only torch from PyPI.
$tag = if ($Cpu) { "cpu" } else { $Cuda }
$pins = foreach ($pkg in "torch", "torchvision") {
    $whl = Get-ChildItem $wheels -Filter "$pkg-*.whl" | Where-Object { [uri]::UnescapeDataString($_.Name) -match "\+$tag-" } |
        Sort-Object LastWriteTime | Select-Object -Last 1
    if (-not $whl) { throw "no $pkg wheel for $tag in $wheels" }
    "$pkg==" + [uri]::UnescapeDataString($whl.Name).Split("-")[1]
}
$constraints = Join-Path $repo "offline\constraints.txt"
$pins | Set-Content -Encoding ascii $constraints
Write-Host "   pinned: $($pins -join ', ')"
Invoke-Native @py -m pip download -d $wheels --find-links $wheels -c $constraints ".[all]"

Write-Host "== 3/3 done"
$size = (Get-ChildItem $wheels -Recurse | Measure-Object Length -Sum).Sum / 1GB
Write-Host ("   offline\wheels: {0:N1} GB" -f $size)
Write-Host @"

Next:
  1. Copy this whole folder ($repo) to the offline PC, e.g. to C:\sar-vehicle-obb
     (USB drive; robocopy "$repo" E:\sar-vehicle-obb /E /XD .git .venv runs data).
  2. On the offline PC (Python $Python installed):
       cd C:\sar-vehicle-obb
       powershell -ExecutionPolicy Bypass -File scripts\offline_install.ps1 -Python $Python
"@
