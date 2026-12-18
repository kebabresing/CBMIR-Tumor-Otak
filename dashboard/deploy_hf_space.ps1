param(
    [string]$SpaceId = "rt5080s/neuroretrieve"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

Write-Host "=== Deploy NeuroRetrieve Static Space ke Hugging Face ($SpaceId) ===" -ForegroundColor Cyan

if (-not (Test-Path "dashboard\hf_space\index.html") -or -not (Test-Path "dashboard\hf_space\static-data\meta.json")) {
    Write-Host "Bundle dashboard\hf_space belum lengkap! Jalankan export_static_bundle.py + npm run build:static terlebih dahulu." -ForegroundColor Red
    exit 1
}

$who = hf auth whoami 2>&1 | Out-String
if ($LASTEXITCODE -ne 0 -or $who -match "Not logged in") {
    Write-Host "Belum login ke Hugging Face CLI. Jalankan login (masukkan Write Access Token dari https://huggingface.co/settings/tokens)..." -ForegroundColor Yellow
    hf auth login
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "Mengunggah dashboard/hf_space ke Space '$SpaceId'..." -ForegroundColor Cyan
hf upload $SpaceId "dashboard\hf_space" . --repo-type space --commit-message "Deploy NeuroRetrieve Static Dashboard"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$parts = $SpaceId.Split("/")
if ($parts.Length -eq 2) {
    $url = "https://huggingface.co/spaces/$($parts[0])/$($parts[1])"
    Write-Host "`nSelesai! Buka Space kamu di: $url" -ForegroundColor Green
}
