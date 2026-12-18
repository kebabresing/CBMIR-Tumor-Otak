param(
    [string]$ProfileName = "neuroretrieve"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

Write-Host "=== Deploy NeuroRetrieve ke Modal (Profile: $ProfileName) ===" -ForegroundColor Cyan

$profilesOut = modal profile list 2>&1 | Out-String
if ($profilesOut -notmatch "(?m)\b$([regex]::Escape($ProfileName))\b") {
    Write-Host "Profile '$ProfileName' belum ada. Membuka browser login untuk akun Modal baru..." -ForegroundColor Yellow
    Write-Host "(Profil lama kamu seperti 'azamriardani' tetap aman & tidak terganti.)" -ForegroundColor DarkGray
    modal token new --profile $ProfileName --no-activate
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "[1/5] Membuat/memeriksa Modal Volume 'neuroretrieve-data'..." -ForegroundColor Cyan
modal volume create --profile $ProfileName neuroretrieve-data 2>$null | Out-Null

Write-Host "[2/5] Memastikan frontend produksi sudah ter-build..." -ForegroundColor Cyan
if (-not (Test-Path "dashboard\frontend\dist\index.html")) {
    Push-Location "dashboard\frontend"
    npm run build
    if ($LASTEXITCODE -ne 0) { Pop-Location; exit $LASTEXITCODE }
    Pop-Location
}

Write-Host "[3/5] Mengunggah 45 model .pth (~1 GB) dan dataset zip (~839 MB) ke Modal Volume..." -ForegroundColor Cyan
modal volume put --profile $ProfileName -f neuroretrieve-data "codeocean_capsule\data\saved_models" "/saved_models"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

modal volume put --profile $ProfileName -f neuroretrieve-data "brain_tumor_data\brainTumorDataPublic.zip" "/brainTumorDataPublic.zip"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[4/5] Mengekstrak dataset & pre-warm cache pada GPU T4 Modal..." -ForegroundColor Cyan
modal run --profile $ProfileName "dashboard/modal_app.py::prepare_volume"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[5/5] Deploy web endpoint NeuroRetrieve..." -ForegroundColor Cyan
modal deploy --profile $ProfileName "dashboard/modal_app.py"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`nSelesai! Cek URL live *.modal.run di output atas." -ForegroundColor Green
