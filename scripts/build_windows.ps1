param(
    [switch]$SkipInstall
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$venv = Join-Path $root ".build-venv"
$venvPython = Join-Path $venv "Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    Write-Host "Creating build environment..."
    python -m venv $venv
    if ($LASTEXITCODE -ne 0) { throw "Could not create .build-venv" }
}

if (-not $SkipInstall) {
    Write-Host "Installing dependencies..."
    & $venvPython -m pip install --disable-pip-version-check -r (Join-Path $root "requirements.txt") -r (Join-Path $root "requirements-build.txt")
    if ($LASTEXITCODE -ne 0) { throw "Could not install build dependencies" }
}

Write-Host "Building single-file Windows executable..."
& $venvPython -m PyInstaller --clean --noconfirm `
    --distpath (Join-Path $root "dist") `
    --workpath (Join-Path $root "build") `
    (Join-Path $root "packaging\ContentPipeline.spec")
if ($LASTEXITCODE -ne 0) { throw "PyInstaller build failed" }

$exe = Join-Path $root "dist\ContentPipeline.exe"
if (-not (Test-Path $exe)) { throw "Executable not found: $exe" }
Write-Host "Built: $exe"
