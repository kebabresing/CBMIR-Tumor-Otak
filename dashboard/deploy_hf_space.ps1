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

python -c "
from huggingface_hub import HfApi
api = HfApi()
print('Login aktif sebagai:', api.whoami()['name'])
" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Token Hugging Face belum ada atau sudah tidak valid. Membuka login CLI..." -ForegroundColor Yellow
    Write-Host "Salin Write Token dari https://huggingface.co/settings/tokens lalu paste di sini." -ForegroundColor DarkGray
    hf auth login
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "Mengunggah dashboard/hf_space ke Space '$SpaceId' via HfApi.upload_folder..." -ForegroundColor Cyan
python -c "
import sys
from huggingface_hub import HfApi
space_id = sys.argv[1]
api = HfApi()
if not api.repo_exists(repo_id=space_id, repo_type='space'):
    api.create_repo(repo_id=space_id, repo_type='space', space_sdk='static', exist_ok=True)
res = api.upload_folder(
    folder_path='dashboard/hf_space',
    repo_id=space_id,
    repo_type='space',
    commit_message='Deploy NeuroRetrieve Static Dashboard',
)
print('Commit URL:', res)
" $SpaceId
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$parts = $SpaceId.Split("/")
if ($parts.Length -eq 2) {
    $spaceUrl = "https://huggingface.co/spaces/$($parts[0])/$($parts[1])"
    $directUrl = "https://$($parts[0].ToLower())-$($parts[1].ToLower()).static.hf.space"
    Write-Host "`nSelesai! Halaman Space: $spaceUrl" -ForegroundColor Green
    Write-Host "Direct App URL: $directUrl" -ForegroundColor Green
}
