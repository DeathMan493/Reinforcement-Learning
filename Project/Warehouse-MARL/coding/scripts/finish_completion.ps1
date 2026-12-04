$ErrorActionPreference = 'Stop'
$codingPath = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $codingPath
$pythonPath = Join-Path $codingPath '.venv\Scripts\python.exe'
$completionPath = 'runs/completion_20261015'
$suiteStatus = Get-Content -LiteralPath "$completionPath/replication/suite_status.json" -Raw | ConvertFrom-Json
if ($suiteStatus.status -ne 'completed') { throw 'Finish the replication suite before running completion checks.' }
& $pythonPath -m pytest -q --junitxml "$completionPath/code_tests.xml"
if ($LASTEXITCODE -ne 0) { throw 'Code tests failed.' }
& $pythonPath -m ruff check warehouse_marl tests scripts
if ($LASTEXITCODE -ne 0) { throw 'Code checks failed.' }
& $pythonPath -m warehouse_marl plot --root runs/study_small_frozen_20261015 --additional-root "$completionPath/replication" --output "$completionPath/pooled_analysis"
if ($LASTEXITCODE -ne 0) { throw 'Pooled analysis failed.' }
& $pythonPath scripts/record_completion_results.py
if ($LASTEXITCODE -ne 0) { throw 'Experiment completion audit failed.' }
