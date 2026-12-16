$ErrorActionPreference = "Stop"
$TargetDir = Join-Path $HOME "HINA-AI"
if (-not (Test-Path $TargetDir)) {
    git clone https://github.com/DynamicalStudios-Pvt-Ltd/HINA-AI.git $TargetDir
} else {
    Push-Location $TargetDir
    git pull --ff-only
    Pop-Location
}
Push-Location $TargetDir
$VenvDir = Join-Path $TargetDir ".venv"
if (-not (Test-Path $VenvDir)) {
    python -m venv $VenvDir
}
& (Join-Path $VenvDir "Scripts\pip.exe") install --upgrade pip wheel
& (Join-Path $VenvDir "Scripts\pip.exe") install -r requirements.txt
& (Join-Path $VenvDir "Scripts\pip.exe") install -e . --no-build-isolation --no-deps
Write-Host "H.I.N.A. CLI installed! Run: $VenvDir\Scripts\hina.exe doctor"
Pop-Location
