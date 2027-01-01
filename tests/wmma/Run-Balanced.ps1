# This wrapper exclusively runs the sealed profile and binaries. It does not build, fit or select.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string] $Root,
    [ValidateSet("prepare","numeric","archive","quality","speed","score")][string[]] $Groups =
        @("prepare","archive","quality","speed","numeric","score"),
    [ValidateSet("base","repeat","serial","trial")][string[]] $Numeric = @("base","trial","repeat","serial"),
    [switch] $NumericReplay
)
$ErrorActionPreference = 'Stop'
$dir = (Resolve-Path -LiteralPath $Root).Path
$data = if ($NumericReplay) { "$dir/numeric-r2" } else { "$dir/data" }
$logs = if ($NumericReplay) { $data } else { $dir }
$env:PYTHONUTF8 = '1'
$env:LOCALAPPDATA = Join-Path $dir 'private'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:SPUD_CODE_PROBE = $null
$env:SPUD_REPLAY_ROUTES = $null
$cfg = Get-Content "$dir/freeze.json" -Raw | ConvertFrom-Json
if ($cfg.mode -ne 'balanced' -or $cfg.default_change -or
    (Get-FileHash "$dir/freeze.json").Hash -ne '02072D2B23799C6B50AC94667673D86950F8B3382A1BD26AFC656E152BBADBE5') {
    throw 'Check approved selection'
}
$plan = Get-Content "$dir/qa-development.json" -Raw | ConvertFrom-Json
foreach ($group in $Groups) {
    Write-Output "$(Get-Date -Format o) $group"
    $needData = if ($group -eq 'prepare') {'0'} else {'1'}
    python -c "import sys;sys.path.insert(0,'tests/wmma');from acceptance import check_files;from pathlib import Path; check_files(Path(sys.argv[1]),sys.argv[2]=='1')" $dir $needData
    if ($LASTEXITCODE) {throw 'Check sealed files'}
    if ($NumericReplay) {
        if ($group -notin 'numeric','score') {throw 'Replay accepts only numeric and score'}
        python -u tests/wmma/numeric_replay.py $dir
        if ($LASTEXITCODE) {throw 'Check independent replay'}
    }
    if ($group -eq 'prepare') {
        if (Test-Path "$dir/data") {throw 'Keep original data'}
        python -u tests/wmma/independent.py $dir *> "$dir/prepare.log"
        if ($LASTEXITCODE) {throw 'Check preparation'}
    } elseif ($group -eq 'numeric') {
        $env:SPUD_TEST_MODEL = (Resolve-Path -LiteralPath $plan.cases.base.model).Path
        $env:SPUD_PPL_DIR = $data
        $test = Join-Path $dir $cfg.verification_test
        foreach ($arm in $Numeric) {
            Write-Output "$(Get-Date -Format o) $group $arm"
            if (Test-Path "$logs/$arm.log") {throw "Keep $arm logs"}
            $env:SPUD_TRIAL_SERIAL = if ($arm -eq 'serial') {'1'} else {'0'}
            $env:SPUD_BENCH_FP8_WINDOW = if ($arm -eq 'trial') {'verify'} else {'off'}
            $env:SPUD_PPL_LOGITS = "$data/$arm.bin"
            & $test trial_teacher_forced_windows --ignored --test-threads=1 --nocapture *> "$logs/$arm.log"
            if ($LASTEXITCODE -ne 0 -or !(Select-String -Path "$logs/$arm.log" -Pattern '1 passed')) {
                throw "Review $arm window"
            }
            $seen = [bool](Select-String -Path "$logs/$arm.log" -Pattern 'WMMA trial dispatch verify "window_e4_')
            if ($seen -ne ($arm -eq 'trial')) {throw "Review $arm dispatch"}
        }
    } elseif ($group -eq 'score') {
        foreach ($arm in $Numeric) {
            if ($arm -eq 'base') {continue}
            [array]$options = @()
            if ($arm -ne 'serial') { $options = @('--routing') }
            Write-Output "$(Get-Date -Format o) $group $arm"
            if (Test-Path "$data/scores-$arm.json") {throw "Keep $arm results"}
            python -u tests/wmma/quality.py "$data" --vocab 248320 --trial "$arm.bin" --out "scores-$arm.json" @options *> "$logs/compare-$arm.log"
            if ($LASTEXITCODE) {throw "Check numeric analysis $arm"}
        }
    } else {
        if (Test-Path "$dir/$group.log") {throw "Keep $group results"}
        python -u tests/wmma/acceptance.py $dir $group *> "$dir/$group.log"
        if ($LASTEXITCODE) {
            Write-Output "Review incomplete $group records"
            continue
        }
    }
    Get-Date -Format o | Set-Content "$dir/$group-done.txt"
}
