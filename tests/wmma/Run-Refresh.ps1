# Run in an isolated workspace. Never update saved user profiles or the original speed gate.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string] $Root,
    [ValidateSet('v35-q4','v35-iq3s')][string[]] $Models = @('v35-q4','v35-iq3s'),
    [ValidateSet('gate','short','long')][string[]] $Stages = @('gate','long'),
    [switch] $Panels,
    [ValidatePattern('^[a-z0-9-]+$')][string] $Label = 'v35-extended',
    [ValidatePattern('^[a-z0-9-]+$')][string] $ProfileSet = 'v35',
    [ValidateSet('auto','q8','q4draft')][string[]] $Arms = @('auto','q8','q4draft'),
    [ValidateRange(1,1000)][int] $Round = 10
)
$ErrorActionPreference='Stop'
$run=(Resolve-Path -LiteralPath $Root).Path
$env:LOCALAPPDATA=(Resolve-Path -LiteralPath "$run/private").Path
$env:PYTHONUTF8='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:SPUD_REPLAY_ROUTES=$null
$env:SPUD_BENCH_TOKEN_EVENTS=$null
$env:SPUD_BENCH_IQ3_TILE=$null
$engine=(Resolve-Path "$run/spud-codes.exe").Path
$probe='i8'
if ((Get-FileHash -LiteralPath $engine).Hash -ne 'A0823760FC490EE093A103046B34AA3944A0F0A800A83BB5170C729FE4923FD6') {
    throw 'Review isolated binary'
}
if ($Panels) {
    $engine=(Resolve-Path "$run/spud-panels.exe").Path
    $probe='i8p'
    $entries=@(Import-Csv "$run/selected/binary.csv")
    if ($entries.Count -ne 3 -or $entries[0].Path -ne $engine) {throw 'Review selected binary'}
    foreach ($row in $entries) {
        if ((Get-FileHash -LiteralPath $row.Path).Hash -ne $row.Hash) {throw 'Recheck isolated files'}
    }
}
$plan=Get-Content "$run/$ProfileSet.json" -Raw|ConvertFrom-Json
if ('gate' -in $Stages) {
    $gate="$run/$Label-gate"
    if (Test-Path $gate) {throw 'Use a new label'}
    New-Item -ItemType Directory -Path $gate | Out-Null
    foreach ($key in $Models) {
        $c=$plan.cases."$key-spud-auto"
        if (!(Test-Path "$run/$key-spud-auto/8k.json")) {
            Write-Output "$key missing stock Auto"
            continue
        }
        foreach ($role in 'seed','check') {
            $env:SPUD_CODE_PROBE=if ($role -eq 'check') {$probe} else {$null}
            $env:SPUD_BENCH_FP8_WINDOW=if ($role -eq 'check') {'verify'} else {$null}
            $state="$gate/$key.json"
            if ($role -eq 'check' -and !(Test-Path $state)) {
                Write-Output "$key no validated seed"
                continue
            }
            Write-Output "$(Get-Date -Format o) $role $key"
            $out="$gate/$role-$key"
            python -u tests/bench_long_tasks.py --engine spud --family Qwen4 --cli $engine --model $c.model --gate $state --out $out -- --environment $c.cmd[7] --trust-verified *> "$out.log"
            $rc=$LASTEXITCODE
            Get-Content "$out.log" -Tail 2
            if ($rc) {Write-Output "Review $key $role exit $rc"}
            if (Test-Path $state) {
                Copy-Item -LiteralPath $state -Destination "$gate/$role-$key-state.json"
            }
        }
    }
}
foreach ($stage in @('short','long')) {
    if ($stage -notin $Stages) {continue}
    $env:SPUD_CODE_PROBE=$null
    $env:SPUD_BENCH_FP8_WINDOW=$null
    $pending=[ordered]@{}
    foreach ($key in $Models) {
        foreach ($arm in $Arms) {
            if (!$Panels -and $arm -eq 'q4draft') {continue}
            if ($Panels -and $arm -eq 'auto' -and $key -eq 'v35-q4') {
                # This target has no Q5_K attention, and MTP-2 does not call an eight-row verification.
                continue
            }
            $source=if ($arm -eq 'q4draft') {'q8'} else {$arm}
            if (!(Test-Path "$run/$key-spud-$source/8k.json")) {
                Write-Output "$key missing $arm"
                continue
            }
            $original=$plan.cases."$key-spud-$source"
            $roles=if ($arm -eq 'auto' -or ($Panels -and $arm -eq 'q8')) {
                @('base','verify')
            } else {@('base','draft','verify','both')}
            foreach ($role in $roles) {
                $c=$original|ConvertTo-Json -Depth 15|ConvertFrom-Json
                $c.cmd[0]=$engine
                $c.tune=($arm -eq 'q4draft' -and $role -eq 'base' -and $stage -eq 'short')
                if ($arm -eq 'q4draft') {
                    $draft=([array]::IndexOf($c.cmd,'--dflash2'))+1
                    if ($draft -lt 1 -or !$c.cmd[$draft].EndsWith('Q8_0.gguf')) {throw 'Check draft path'}
                    $c.cmd[$draft]=$c.cmd[$draft].Replace('Q8_0.gguf','Q4_K_M.gguf')
                    if (!(Test-Path -LiteralPath $c.cmd[$draft])) {throw 'Missing separate draft file'}
                    $c.cmd[7]="$key-q4draft"
                }
                if ($stage -eq 'long') {$c.tasks=@('holdout')}
                if ($role -ne 'base') {
                    $c|Add-Member -NotePropertyName code_probe -NotePropertyValue $probe
                    $c|Add-Member -NotePropertyName window_fp8 -NotePropertyValue $role
                }
                $pending["$Label-$stage-$key-$arm-$role"]=$c
            }
        }
    }
    if (!$pending.Count) {throw 'No compatible profiles'}
    $manifest=$plan|ConvertTo-Json -Depth 20|ConvertFrom-Json
    $manifest.cases=$pending
    $file="$run/$Label-$stage.json"
    if (Test-Path $file) {throw 'Keep existing runs'}
    $manifest|ConvertTo-Json -Depth 20|Set-Content $file -Encoding utf8
    $items=@($pending.Keys)
    python -u tests/wmma/replay.py $file @items --round $Round
    if ($LASTEXITCODE) {throw "Review $stage probes"}
    $last=if ($stage -eq 'long') {'holdout'} else {'8k'}
    foreach ($item in $items) {
        if (!(Test-Path "$run/$item/$last.json")) {Write-Output "Review missing $item"}
    }
}
