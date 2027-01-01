# Run in the native developer shell with a previously verified unchanged pair.
param(
    [Parameter(Mandatory)][string]$Pack,
    [Parameter(Mandatory)][string]$Baseline,
    [string]$Candidate = 'target/release/spud.exe',
    [string]$OutputDirectory = 'benchmark-results/combined/paired'
)
$ErrorActionPreference = 'Stop'
$folder = (New-Item -ItemType Directory -Path $OutputDirectory -Force).FullName
$promptText = (Get-Content -Raw -Encoding utf8 "$PSScriptRoot/../fixtures/optimizer-5ada87c.txt").Replace("`r`n","`n").Substring(0,1480)
$common = @('resident','--model',$Pack,'--trust-verified','--gpu-mib','12288',
            '--ctx','4096','--threads','8','--gpu-experts','5800','--prefill-chunk','512',
            '--cpu-activations','q8-k','--generate','32','--prompt',$promptText)
Get-FileHash -LiteralPath $Baseline,$Candidate | Format-Table -AutoSize
# Rotate the order to cover each position once.
$orders = @('s8,stream,serial','serial,s8,stream','stream,serial,s8')
foreach ($i in 0..2) {
    foreach ($mode in $orders[$i].Split(',')) {
        $file = Join-Path $folder "$mode-$i.json"
        $cli = $Candidate
        $extra = @('--stream-experts')
        if ($mode -eq 's8') {
            $cli = $Baseline
            $extra = @()
        } elseif ($mode -eq 'serial') {
            $extra += '--fp32-scan'
        }
        & $cli @common @extra > $file
        if ($LASTEXITCODE) { throw "Resident run $mode $i failed" }
        $r = Get-Content -Raw $file | ConvertFrom-Json
        if ($r.prompt_tokens -ne 502 -or $r.timing.diagnostic -or $r.placement.cpu_activations -ne 'q8-k') {
            throw 'Unexpected configuration'
        }
        [pscustomobject]@{
            Mode=$mode; Trial=$i; TTFT=$r.timing.loaded_ttft_s; Prefill=$r.timing.prefill_tps
            Decode=$r.timing.decode_tps; P95=$r.timing.p95_ms; DXGI=$r.memory.peak_dxgi_sampled
            Delivered=$r.generated.Count/($r.timing.loaded_ttft_s+($r.generated.Count-1)/$r.timing.decode_tps)
        } | ConvertTo-Json -Compress
    }
}
