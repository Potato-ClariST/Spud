# Compare each opt-in arm with a private copy of the last successful reference.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Root,
    [ValidateSet('pin','auto','gs')][string[]]$Groups = @('pin','auto','gs')
)
$ErrorActionPreference = 'Stop'
$env:LOCALAPPDATA = (Resolve-Path "$Root/private").Path
$d = "$Root/iqfix"
$engine = "$d/spud-prefill.exe"
$choice = Get-Content "$d/choice.json" -Raw | ConvertFrom-Json
$v35 = (Get-Content "$Root/v35.json" -Raw | ConvertFrom-Json).cases.'v35-iq3s-spud-auto'
$gs = (Get-Content "$Root/original.json" -Raw | ConvertFrom-Json).cases.'original-gs'
foreach ($group in $Groups) {
    $reference,$model,$profile = switch ($group) {
        'pin'  { "$Root/overlap/gate-pin-base-reference.json",$v35.model,'v35-iq3s-intpref-pin' }
        'auto' { "$Root/v35-original-gate/v35-iq3s.json",$v35.model,$v35.cmd[7] }
        'gs'   { "$Root/short-gate/gs.json",$gs.model,$gs.cmd[7] }
    }
    Get-FileHash -LiteralPath $engine,$reference,"$d/choice.json",$PSCommandPath,'tests/bench_long_tasks.py',
        'tests/speed_gate.py','tests/bench_long_holdout.py' | Export-Csv "$d/$group-gate-sha.csv"
    foreach ($arm in 'A','B','C') {
        Get-ChildItem Env:SPUD_* | ForEach-Object { Remove-Item -LiteralPath "Env:$($_.Name)" }
        $out = "$d/gate-$group-$arm"
        $state = "$out-reference.json"
        if ((Test-Path $state) -or (Test-Path $out) -or (Test-Path "$out.log")) { throw "Retain $out" }
        if ((Get-FileHash $engine).Hash -ne $choice.exe_sha256) { throw 'Check the executable' }
        Copy-Item -LiteralPath $reference -Destination $state
        Copy-Item -LiteralPath $reference -Destination "$out-before.json"
        $env:SPUD_I8_PREFILL = 'off'
        if ($arm -eq 'B') {
            $env:SPUD_FP16_IQ3_XXS = $choice.xxs
            $env:SPUD_FP16_IQ3_S = $choice.s
        }
        if ($arm -eq 'C') {
            $env:SPUD_I8_PREFILL = 'iq3'
            $env:SPUD_I8_HEADER = '1'
            $env:SPUD_I8_REUSE = '1'
            $env:SPUD_I8_MIN_PAIRS = '1'
            $env:SPUD_I8_SCHEDULE = '2'
            $env:SPUD_I8_EARLY = '1'
            $env:SPUD_I8_DEFER = '1'
            $env:SPUD_I8_LAYOUT = [string]$choice.layout
        }
        Get-Date -Format o | Set-Content "$out-start.txt"
        Get-ChildItem Env:SPUD_* | Select-Object Name,Value | Export-Csv "$out-env.csv"
        python -u tests/bench_long_tasks.py --engine spud --family Qwen4 --cli $engine --model $model --gate $state --out $out -- --environment $profile --trust-verified *> "$out.log"
        $rc = $LASTEXITCODE
        Get-Date -Format o | Set-Content "$out-done.txt"
        Write-Output "$group $arm $rc"
        Get-Content "$out.log" -Tail 2 | ForEach-Object { $_.Substring(0,[Math]::Min(260,$_.Length)) }
        if ($rc) { Write-Warning "Review $out.log" }
    }
}
