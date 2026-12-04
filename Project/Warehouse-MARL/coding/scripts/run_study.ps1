param([string]$OutputRoot = 'runs/study', [switch]$Continue)
$ErrorActionPreference = 'Stop'
$projectDir = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectDir
$pythonPath = Join-Path $projectDir '.venv\Scripts\python.exe'
$studyArgs = @('-m','warehouse_marl','suite','--config','configs/study.json','--output',$OutputRoot,'--test-episodes','50')
if ($Continue) { $studyArgs += '--skip-completed' }
& $pythonPath @studyArgs
if ($LASTEXITCODE -ne 0) { throw "Study command failed with exit code $LASTEXITCODE" }

