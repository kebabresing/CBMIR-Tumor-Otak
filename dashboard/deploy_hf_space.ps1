param(
    [string]$SpaceId = "rt5080s/neuroretrieve"
)

$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot
python "dashboard\scripts\deploy_hf_space.py" $SpaceId
exit $LASTEXITCODE
