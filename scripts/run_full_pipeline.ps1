param(
    [string]$Python = "E:\Yolo\yolov9_gpu\python.exe",
    [string]$CondaExe = "E:\Yolo\miniconda3\Scripts\conda.exe",
    [string]$ScriptPath = ""
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$ResolvedScript = if ([string]::IsNullOrWhiteSpace($ScriptPath)) {
    Join-Path $ProjectRoot 'scripts\complete_pending_tasks.py'
} else {
    $ScriptPath
}

$LogDir = Join-Path $PSScriptRoot 'research_output\logs'
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$Timestamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$Outfile = Join-Path $LogDir "run_full_pipeline_$Timestamp.log"

Write-Host "[$(Get-Date -Format o)] [startup] run_full_pipeline.ps1 starting"
Write-Host "[$(Get-Date -Format o)] [startup] Python=$Python"
Write-Host "[$(Get-Date -Format o)] [startup] Script=$ResolvedScript"

Push-Location $ProjectRoot
try {
    & $Python -u "$ResolvedScript" 2>&1 | Tee-Object -FilePath $Outfile
} finally {
    Pop-Location
}