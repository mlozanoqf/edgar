$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$drive = $repoRoot.Substring(0, 1).ToLower()
$rest = $repoRoot.Substring(2) -replace "\\", "/"
$wslRepo = "/mnt/$drive$rest"

Write-Host "Running validation in WSL for $wslRepo"
wsl bash -lc "cd '$wslRepo' && bash run_validation.sh"
exit $LASTEXITCODE
