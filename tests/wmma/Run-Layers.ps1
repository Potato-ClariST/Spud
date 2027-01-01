# One control per block. Share it across matched contrasts, never as separate observations.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Root,
    [int]$Round = 15,
    [int]$First = 1,
    [int]$Count = 6
)
$ErrorActionPreference = 'Stop'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$d = Join-Path $Root 'overlap'
$bin = Import-Csv (Join-Path $d 'binary.csv')
$profile = Import-Csv (Join-Path $Root 'intpref/pin-profile.csv')
$keys = @{ full=0; iq3s=8; tail=32; last=39 }
$orders = @(
    'fp full iq3s tail last',
    'last tail iq3s full fp',
    'fp tail last full iq3s',
    'iq3s full last tail fp',
    'fp iq3s last tail full',
    'full tail last iq3s fp'
)
$series = Join-Path $d "layers-$First"
if ($First -lt 1 -or $Count -lt 1 -or $First+$Count -gt 7) { throw 'Review planned block' }
if (Test-Path -LiteralPath "$series.json") { throw 'Retain existing work' }
$records = @()
for ($pair = $First; $pair -lt $First+$Count; $pair++) {
    $order = if ($pair % 2 -eq 1) { 'AB' } else { 'BA' }
    foreach ($variant in $orders[$pair-1].Split(' ')) {
        $label = "layers-$pair-$variant"
        $out = Join-Path $d $label
        if ((Test-Path -LiteralPath $out) -or (Test-Path -LiteralPath "$out.log")) { throw "Retain $label" }
        $flags = @($Root,$label,'--lab','overlap','--pinned','--tasks','story,math,code,2k,8k,rust,holdout','--round',"$Round")
        $arm = 'A'
        if ($variant -ne 'fp') {
            $arm = 'B'
            $flags += @('--mode','iq3','--reuse','--header','--min-pairs','1','--early','--defer','--schedule','2','--from-layer',"$($keys[$variant])")
        }
        $records += [pscustomobject]@{pair=$pair;order=$order;variant=$variant;arm=$arm;label=$label;flags=$flags}
    }
}
$records | ConvertTo-Json -Depth 6 | Set-Content "$series.json" -Encoding utf8
Get-FileHash -LiteralPath $PSCommandPath,'tests/wmma/prefill_runs.py','tests/wmma/replay.py','tests/bench_spud_long.py',
    'tests/wmma/shared_results.py','tests/wmma/layer_results.py' |
    Export-Csv "$series-sha.csv" -Encoding utf8
foreach ($job in $records) {
    foreach ($entry in @($bin)+@($profile)) {
        if ((Get-FileHash -LiteralPath $entry.Path).Hash -ne $entry.Hash) { throw "Changed file $($entry.Path)" }
    }
    $out = Join-Path $d $job.label
    $flags = $job.flags
    Get-Date -Format o | Set-Content "$out-start.txt"
    python -u tests/wmma/prefill_runs.py @flags *> "$out.log"
    $rc = $LASTEXITCODE
    Get-Date -Format o | Set-Content "$out-done.txt"
    Get-Content "$out.log" -Tail 2
    if ($rc) { Write-Warning "Review $out.log" }
}
Get-Date -Format o
