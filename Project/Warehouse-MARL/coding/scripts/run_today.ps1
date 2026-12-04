param(
    [string]$OutputRoot = 'runs/today',
    [switch]$SkipTests,
    [switch]$SkipPilots
)
$ErrorActionPreference = 'Stop'
$projectDir = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectDir
$pythonPath = Join-Path $projectDir '.venv\Scripts\python.exe'
function Invoke-ProjectPython {
    param([string[]]$PythonArguments)
    & $pythonPath @PythonArguments
    if ($LASTEXITCODE -ne 0) { throw "Project command failed with exit code $LASTEXITCODE" }
}
if (-not $SkipTests) {
    Invoke-ProjectPython -PythonArguments @('-m','pytest','-q')
}
Invoke-ProjectPython -PythonArguments @('-m','warehouse_marl','doctor','--config','configs/pilot.json','--output',"$OutputRoot/hardware.json")
Invoke-ProjectPython -PythonArguments @('-m','warehouse_marl','smoke','--output',"$OutputRoot/smoke")
if (-not $SkipPilots) {
    foreach ($method in @('iql','vdn','vdn_curriculum')) {
        Invoke-ProjectPython -PythonArguments @('-m','warehouse_marl','train','--config','configs/pilot.json','--condition',$method,'--output',"$OutputRoot/pilots/$method")
    }
    Invoke-ProjectPython -PythonArguments @('-m','warehouse_marl','plot','--root',"$OutputRoot/pilots")
    Invoke-ProjectPython -PythonArguments @('-m','warehouse_marl','demo','--checkpoint',"$OutputRoot/pilots/vdn_curriculum/final.pt",'--output',"$OutputRoot/demo")
}

