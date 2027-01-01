# Development data only. Use the copied engine, private profile tree and private gate copies.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string] $Root,
    [ValidateSet("numeric","short","gate","long","quality")][string] $Phase = "numeric",
    [string] $Label = "code",
    [string[]] $Probes = @("i8","ds","e4"),
    [string[]] $Arms = @("base","i8","ds","e4","forced-base","forced-i8","forced-ds","forced-e4",
                         "w","x","both","legacy","forced-w","forced-x","forced-both","forced-legacy")
)
$ErrorActionPreference = 'Stop'
if ($Label -notmatch '^[a-z0-9-]+$' -or ($Probes | Where-Object { $_ -notin 'i8','ds','e4' })) {
    throw 'Unexpected label or probe'
}
$run = (Resolve-Path -LiteralPath $Root).Path
$env:LOCALAPPDATA = Join-Path $run 'private'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
$env:SPUD_REPLAY_ROUTES = $null
$env:SPUD_CODE_PROBE = $null
$env:SPUD_BENCH_FP8_WINDOW = $null
$engine = Join-Path $run 'spud-codes.exe'
foreach ($entry in (Import-Csv "$run/code-sha.csv")) {
    if ((Get-FileHash -LiteralPath $entry.Path).Hash -ne $entry.Hash) {throw 'Modified code probe'}
}
if ($Phase -eq 'numeric') {
    $out = "$run/$Label-dev"
    if (!(Test-Path $out)) {
        New-Item -ItemType Directory -Path $out | Out-Null
        Copy-Item -LiteralPath "$run/dev-qwen/sample.tokens","$run/dev-qwen/definition.json" -Destination $out
    }
    if ((Get-FileHash "$out/sample.tokens").Hash -ne (Get-FileHash "$run/dev-qwen/sample.tokens").Hash) {
        throw 'Different development set'
    }
    $test = Get-Content "$run/code-test-exe.txt" -First 1
    $q = Get-Content "$run/original-gs/command.json" -Raw | ConvertFrom-Json
    $env:SPUD_TEST_MODEL = (Resolve-Path -LiteralPath $q[5]).Path
    $env:SPUD_PPL_DIR = $out
    $env:SPUD_TRIAL_SERIAL = '0'
    foreach ($arm in $Arms) {
        if ($arm -notmatch '^(forced-)?(base|i8|ds|e4|w|x|both|legacy)$') {throw 'Bad probe'}
        if (Test-Path "$out/$arm.log") {throw "Keep existing run $arm"}
        $env:SPUD_REPLAY_ROUTES = if ($arm.StartsWith('forced-')) {"$out/base.routes"} else {$null}
        $probe = $arm.Replace('forced-','')
        $env:SPUD_BENCH_FP8_WINDOW = if ($probe -eq 'base') {'off'} else {'verify'}
        $env:SPUD_CODE_PROBE = $probe
        $env:SPUD_PPL_LOGITS = "$out/$arm.bin"
        Write-Output "$(Get-Date -Format o) $arm"
        & $test trial_teacher_forced_windows --ignored --test-threads=1 --nocapture *> "$out/$arm.log"
        if ($LASTEXITCODE -ne 0 -or !(Select-String -Path "$out/$arm.log" -Pattern '1 passed')) {
            throw "Teacher-forced window failed $arm"
        }
        if ($arm -ne 'base') {
            python -u tests/wmma/quality.py "$out" --vocab 248320 --trial "$arm.bin" --routing --out "scores-$arm.json" *> "$out/compare-$arm.log"
            if ($LASTEXITCODE) {throw "Incomplete scores for $arm"}
        }
    }
    python -u tests/wmma/code_summary.py "$out" --diagnostic
    if ($LASTEXITCODE) {throw 'Check diagnostic results'}
} elseif ($Phase -eq 'quality') {
    $plan = Get-Content "$run/qa-development.json" -Raw | ConvertFrom-Json
    $cases = [ordered]@{}
    foreach ($arm in 'plain','base') {
        $cases[$arm] = $plan.cases.$arm
        $cases[$arm].cmd[0] = $engine
    }
    foreach ($probe in $Probes) {
        foreach ($role in 'verify','draft','both') {
            if ($probe -eq 'ds' -and $role -ne 'verify') {continue}
            $v = $plan.cases.$role | ConvertTo-Json -Depth 18 | ConvertFrom-Json
            $v.cmd[0] = $engine
            $v | Add-Member -NotePropertyName code_probe -NotePropertyValue $probe
            $cases["$probe-$role"] = $v
        }
    }
    $plan.cases = $cases
    $file = "$run/$Label-quality.json"
    if (Test-Path $file) {throw 'Keep existing plan'}
    $plan | ConvertTo-Json -Depth 24 | Set-Content $file -Encoding utf8
    python -u tests/wmma/development.py $file --label "tasks-$Label"
    if ($LASTEXITCODE) {throw 'Review generation logs'}
    python -u tests/wmma/devreport.py $run --label "tasks-$Label"
    if ($LASTEXITCODE) {throw 'Review generation report'}
} elseif ($Phase -eq 'gate') {
    foreach ($mode in $Probes) {
        $gate = "$run/$Label-gate-$mode"
        if (Test-Path $gate) {throw 'Keep existing gate'}
        Copy-Item -LiteralPath "$run/initial/speed-gate" -Destination $gate -Recurse
        $env:SPUD_BENCH_FP8_WINDOW = 'verify'
        $env:SPUD_CODE_PROBE = $mode
        foreach ($key in 'gs','iq4','q4') {
            Write-Output "$(Get-Date -Format o) gate $mode $key"
            $q = Get-Content "$run/original-$key/command.json" -Raw | ConvertFrom-Json
            python -u tests/bench_long_tasks.py --engine spud --family Qwen4 --cli $engine --model $q[5] --gate "$gate/$key.json" --out "$gate/check-$key" -- --environment $q[7] --trust-verified *> "$gate/$key.log"
            $rc = $LASTEXITCODE
            Get-Content "$gate/$key.log" -Tail 2
            if ($rc) { Write-Output "Review $mode $key gate exit $rc" }
        }
    }
} else {
    $dev = Get-Content "$run/qa-e4-dev.json" -Raw | ConvertFrom-Json
    $plan = Get-Content "$run/longrun.json" -Raw | ConvertFrom-Json
    $cases = [ordered]@{}
    $models = if ($Phase -eq "long") { @('gs','iq4','q4','dflash') } else { @('dflash') }
    foreach ($model in $models) {
        foreach ($mode in @('base') + $Probes) {
            $roles = if ($mode -eq 'base') { @('base') } elseif ($model -eq 'dflash') {
                if ($mode -eq 'ds') { @('verify') } else { @('draft','verify','both') }
            } else { @('verify') }
            foreach ($role in $roles) {
                $v = if ($model -eq 'dflash') { $dev.cases."dev-e4-$role" } else { $plan.cases."p1-b-$model" }
                $v = $v | ConvertTo-Json -Depth 18 | ConvertFrom-Json
                $v.cmd[0] = $engine
                foreach ($k in 'pair','side','variant') { $v.PSObject.Properties.Remove($k) }
                if ($Phase -eq "long") { $v.tasks = @("holdout") }
                if ($role -ne 'base') {
                    $v | Add-Member -NotePropertyName window_fp8 -NotePropertyValue $role -Force
                    $v | Add-Member -NotePropertyName code_probe -NotePropertyValue $mode
                }
                $cases["$Label-$Phase-$model-$mode-$role"] = $v
            }
        }
    }
    $plan.cases = $cases
    $file = "$run/$Label-$Phase.json"
    if (Test-Path $file) {throw 'Keep existing plan'}
    $plan | ConvertTo-Json -Depth 24 | Set-Content $file -Encoding utf8
    $items = @($cases.Keys)
    python -u tests/wmma/replay.py $file @items --round 9
    if ($LASTEXITCODE) {throw "Check $Phase runs"}
    foreach ($item in $items) {
        if (Test-Path "$run/$item/error.txt") { Write-Output "Check $item" }
    }
}
Get-Date -Format o | Set-Content "$run/$Label-$Phase-done.txt"
