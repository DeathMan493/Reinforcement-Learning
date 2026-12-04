param([string]$OutputRoot = 'runs/study_small_frozen_20261015', [switch]$Continue)
$ErrorActionPreference = 'Stop'
$projectDir = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectDir
$pythonPath = Join-Path $projectDir '.venv\Scripts\python.exe'
$studyArgs = @('-m','warehouse_marl','suite','--config','configs/study_small.json','--seeds','10','11','12','--output',$OutputRoot,'--test-episodes','50')
if ($Continue) { $studyArgs += '--skip-completed' }
& $pythonPath @studyArgs
if ($LASTEXITCODE -ne 0) { throw "Study failed with exit code $LASTEXITCODE" }
& $pythonPath scripts/audit_study.py $OutputRoot
if ($LASTEXITCODE -ne 0) { throw "Study audit failed with exit code $LASTEXITCODE" }
