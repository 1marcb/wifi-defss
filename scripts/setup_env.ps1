# One-time laptop setup for the WiFi CSI project (Windows / PowerShell).
#
#   powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1
#
# What it does:
#   1. Creates the virtual environment OUTSIDE OneDrive (%USERPROFILE%\venvs\wifi-env)
#      so OneDrive does not try to sync ~20k package files.
#   2. Installs requirements.txt (which also installs this repo in editable mode).
#   3. Registers a Jupyter kernel called "wifi-env" for the notebooks.
#   4. Creates the dataset folder (%USERPROFILE%\wifi-csi-data), also outside OneDrive.
#   5. Writes requirements-lock.txt with the exact versions installed.

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$VenvDir  = Join-Path $env:USERPROFILE "venvs\wifi-env"
$DataDir  = if ($env:WIFI_CSI_DATA) { $env:WIFI_CSI_DATA } else { Join-Path $env:USERPROFILE "wifi-csi-data" }
$Py       = Join-Path $VenvDir "Scripts\python.exe"

Write-Host "Repo:  $RepoRoot"
Write-Host "Venv:  $VenvDir"
Write-Host "Data:  $DataDir"

if (-not (Test-Path $Py)) {
    Write-Host "`n[1/5] Creating virtual environment..."
    python -m venv $VenvDir
} else {
    Write-Host "`n[1/5] Virtual environment already exists."
}

Write-Host "`n[2/5] Installing packages..."
& $Py -m pip install --upgrade pip
Push-Location $RepoRoot
try { & $Py -m pip install -r requirements.txt } finally { Pop-Location }

Write-Host "`n[3/5] Registering Jupyter kernel 'wifi-env'..."
& $Py -m ipykernel install --user --name wifi-env --display-name "Python (wifi-env)"

Write-Host "`n[4/5] Creating data folders..."
foreach ($sub in @("signfi", "widar3", "captures")) {
    New-Item -ItemType Directory -Force -Path (Join-Path $DataDir $sub) | Out-Null
}

Write-Host "`n[5/5] Writing requirements-lock.txt..."
& $Py -m pip freeze --exclude-editable | Out-File -Encoding utf8 (Join-Path $RepoRoot "requirements-lock.txt")

Write-Host "`nDone. Activate with:  $VenvDir\Scripts\Activate.ps1"
Write-Host "Then run the tests:   pytest"
