param([switch]$Evaluation)
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')
python scripts/validate_submission.py ros2_ws/src/hanyang_autonomy
if ($LASTEXITCODE -ne 0) { throw 'Invalid participant package' }
docker compose up -d --force-recreate --wait --wait-timeout 30 ros
if ($LASTEXITCODE -ne 0) { throw 'ROS endpoint startup failed' }
docker compose up -d --force-recreate participant
if ($LASTEXITCODE -ne 0) { throw 'Participant startup failed' }
$player = Join-Path $PWD 'simulator/ORDA_Qualifier.exe'
if (!(Test-Path $player)) { throw 'Official Windows player is missing' }
$playerArgs = @('--quality-high','--result-dir',('"' + (Join-Path $PWD 'results') + '"'))
if ($Evaluation) { $playerArgs += '--evaluation' }
Start-Process $player -ArgumentList $playerArgs
docker compose logs -f participant
