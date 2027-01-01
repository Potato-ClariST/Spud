# Execute matched CPU/GPU configurations serially. Use separate write-once labels.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Root,
    [string]$Lab = 'sharedpref',
    [ValidateSet('costs','speed','repeat','trace')][string]$Stage = 'speed',
    [string]$Tasks = 'story,math,code,2k,8k,rust,holdout',
    [int]$Round = 12,
    [int]$First = 1,
    [int]$Count = 4,
    [string]$Prefix = 'compare',
    [ValidateRange(0,2)][int]$Schedule = 0,
    [ValidateRange(0,39)][int]$FromLayer = 0,
    [switch]$Early,
    [switch]$DeferHalf
)
$ErrorActionPreference = 'Stop'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$d = Join-Path $Root $Lab
$manifest = Import-Csv (Join-Path $d 'binary.csv')
$expected = Import-Csv (Join-Path $Root 'intpref/pin-profile.csv')
if ($First -lt 1 -or $Count -lt 1 -or $Prefix -notmatch '^[a-z0-9-]+$') { throw 'Invalid series' }
if ($Stage -in 'trace','costs' -and $Count -ne 1) { throw 'Use one pair per diagnostic series' }
$series = Join-Path $d "$Prefix-$Stage-$First"
if (Test-Path -LiteralPath "$series.json") { throw 'Retain previous series' }
$records = @()
for ($pair = $First; $pair -lt $First+$Count; $pair++) {
    $order = if ($pair % 2 -eq 1) { 'AB' } else { 'BA' }
    foreach ($arm in $order.ToCharArray()) {
        $label = "$Prefix-$Stage-$pair-$arm"
        $out = Join-Path $d $label
        if ((Test-Path -LiteralPath $out) -or (Test-Path -LiteralPath "$out.log")) { throw "Retain $label" }
        $flags = @($Root,$label,'--lab',$Lab,'--pinned','--tasks',$Tasks,'--round',"$Round")
        if ($arm -eq 'B') { $flags += @('--mode','iq3','--reuse','--header','--min-pairs','1') }
        if ($Stage -in 'trace','costs') { $flags += "--$Stage" }
        if ($Lab -eq 'overlap' -and $arm -eq 'B') {
            $flags += @('--schedule',"$Schedule",'--from-layer',"$FromLayer")
            if ($Early) { $flags += '--early' }
            if ($DeferHalf) { $flags += '--defer' }
        }
        $records += [pscustomobject]@{ pair=$pair; order=$order; arm="$arm"; label=$label; flags=$flags }
    }
}
$records | ConvertTo-Json -Depth 6 | Set-Content "$series.json" -Encoding utf8
Get-FileHash -LiteralPath $PSCommandPath,'tests/wmma/prefill_runs.py','tests/wmma/replay.py','tests/bench_spud_long.py' |
    Export-Csv "$series-sha.csv" -Encoding utf8
foreach ($job in $records) {
    foreach ($entry in @($manifest)+@($expected)) {
        if ((Get-FileHash -LiteralPath $entry.Path).Hash -ne $entry.Hash) { throw "Changed file $($entry.Path)" }
    }
    $out = Join-Path $d $job.label
    $flags = $job.flags
    Get-Date -Format o | Set-Content "$out-start.txt"
    python -u tests/wmma/prefill_runs.py @flags *> "$out.log"
    $rc = $LASTEXITCODE
    Get-Date -Format o | Set-Content "$out-done.txt"
    Get-Content "$out.log" -Tail 9
    if ($rc) { Write-Warning "Review $out.log" }
}
Get-Date -Format o
