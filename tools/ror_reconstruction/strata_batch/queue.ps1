[CmdletBinding()]
param(
    [ValidateSet('Start','Status','Pause','Retry')]
    [string] $Action = 'Start',
    [ValidateRange(1,12)]
    [int] $Batch = 6,
    [ValidateRange(0,2000)]
    [int] $Limit = 0
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..\..')).Path
$python = Join-Path $root '.venv\Scripts\python.exe'
$script = 'tools\ror_reconstruction\strata_batch\run.py'
$results = 'D:\Develop\Rise of Rome\.tools\ror_reconstruction\refinement\experiments\strata_all_v1'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "Project environment missing at $python"
}
if ($Action -eq 'Status' -or $Action -eq 'Pause') {
    & $python -B -u (Join-Path $root $script) $Action.ToLowerInvariant()
    if ($LASTEXITCODE) {throw 'Queue command failed'}
    if ($Action -eq 'Status') {Write-Output (Join-Path $results 'index.html')}
    return
}
$logs = Join-Path $results 'logs'
New-Item -ItemType Directory -Force -Path $logs | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
$stdout = Join-Path $logs "$stamp.log"
$stderr = Join-Path $logs "$stamp.err"
$mode = if ($Action -eq 'Retry') {'retry'} else {'run'}
$arguments = @('-B','-u',$script,$mode,'--batch',"$Batch",'--limit',"$Limit")
$process = Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $root -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput $stdout -RedirectStandardError $stderr
if ($process.WaitForExit(3400) -and $process.ExitCode -ne 0) {
    throw (Get-Content -LiteralPath $stderr -Raw)
}
[PSCustomObject]@{Process=$process.Id; Log=$stdout; Errors=$stderr; Report=(Join-Path $results 'index.html')}
