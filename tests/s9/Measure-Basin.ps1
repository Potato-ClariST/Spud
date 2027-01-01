# Run in the native ROCm developer shell after building the isolated probe.
param(
    [Parameter(Mandatory)][string]$Pack,
    [Parameter(Mandatory)][string]$Candidate,
    [ValidateSet(32768,261632)][int]$InputTokens = 32768,
    [ValidateSet('resident','storage','experts','demand','refill','short')][string[]]$Modes = @('resident','storage','experts'),
    [ValidateRange(1,9)][int]$Rounds = 1,
    [string]$OutputDirectory = 'benchmark-results/basinkv'
)
$ErrorActionPreference = 'Stop'
$root = (New-Item -ItemType Directory -Force -Path $OutputDirectory).FullName
$folder = if ($InputTokens -eq 261632) { '256k' } else { '32768' }
$previous = @{}
foreach ($key in 'SPUD_BASIN','SPUD_NO_PREFETCH','SPUD_NO_REUSE') {
    $previous[$key] = [Environment]::GetEnvironmentVariable($key, 'Process')
}
$sha = (Get-FileHash -LiteralPath $Candidate).Hash
try {
    for ($round=1; $round -le $Rounds; $round++) {
        $order = $Modes.Clone()
        if ($round % 2 -eq 0) { [array]::Reverse($order) }
        foreach ($mode in $order) {
            if ($mode -eq 'short' -and $InputTokens -ne 32768) { throw 'Short control requires 32K input' }
            $experts = if ($mode -in 'resident','storage') { 3270 } else { 4470 }
            $tiered = $mode -notin 'resident','short'
            $env:SPUD_BASIN = $null
            $env:SPUD_NO_PREFETCH = $null
            $env:SPUD_NO_REUSE = $null
            if ($tiered) { $env:SPUD_BASIN = '1' }
            if ($mode -eq 'demand') { $env:SPUD_NO_PREFETCH = '1' }
            if ($mode -eq 'refill') { $env:SPUD_NO_REUSE = '1' }
            $out = "$root/$round-$mode"
            Write-Host "$mode round $round with $InputTokens prompt tokens"
            $options = @{Pack=$Pack; Candidate=$Candidate; InputTokens=$InputTokens; GpuExperts=$experts
                PrefillChunk=4096; PromoteExperts=$true; OutputDirectory=$out}
            if ($mode -eq 'short') { $options.FitPrompt = $true }
            & "$PSScriptRoot/../s8/Measure-Long.ps1" @options | Out-Null
            $r = Get-Content -Raw "$out/$folder/resident.json" | ConvertFrom-Json
            if (($null -ne $r.basin) -ne $tiered -or !$r.mapped_decode -or
                ($mode -ne 'short' -and $r.ctx -ne 262144) -or $r.kv_k -ne 'q8' -or $r.kv_v -ne 'q8' -or
                $r.threads -ne 8 -or $r.speculation -ne 'off' -or $r.placement.cpu_activations -ne 'q8-k' -or
                $r.timing.decode_tps -le 0 -or $r.timing.prefill_tps -le 0) { throw 'Invalid trial' }
            if ($tiered) {
                $b = $r.basin
                if ($b.prefetch -ne ($mode -ne 'demand') -or $b.reuse -ne ($mode -ne 'refill')) { throw 'Wrong controls' }
                if ($InputTokens -eq 261632) {
                    if ($b.hits + $b.misses + $b.prefix -ne 511*10*512 -or
                        $b.decode_read -ne ($b.misses*4 + $b.tail)*1088 -or
                        $b.write -ne ($InputTokens+511-36864)*10*1088 -or !$b.joins) { throw 'Missing KV traffic' }
                } elseif ($b.decode_read -or $b.write -or $b.prefill_read) { throw 'Unexpected cold traffic' }
            }
            if ((Get-FileHash -LiteralPath $Candidate).Hash -ne $sha) { throw 'Binary changed' }
            $peer = if ($experts -eq 3270) { 'resident' } else { 'experts' }
            $ref = "$root/1-$peer/$folder/resident.json"
            if (Test-Path -LiteralPath $ref) {
                $check = Get-Content -Raw $ref | ConvertFrom-Json
                if (($r.generated -join ',') -cne ($check.generated -join ',') -or $r.calls.cpu -ne $check.calls.cpu) {
                    throw "Matched placement diverged for $mode"
                }
            }
            $t = $r.timing
            [pscustomobject]@{mode=$mode; round=$round; input=$InputTokens; gpu_experts=$experts
                prefill=$t.prefill_tps; decode=$t.decode_tps; p95=$t.p95_ms
                delivered=512/($t.loaded_ttft_s+511/$t.decode_tps); cpu_calls=$r.calls.cpu
                expert_bytes=$r.stream.weight_bytes; basin=$r.basin; binary=$sha
                prompt=(Get-FileHash "$out/$folder/prompt.txt").Hash
            } | ConvertTo-Json -Compress | Tee-Object -FilePath "$root/$folder.jsonl" -Append
        }
    }
} finally {
    foreach ($key in $previous.Keys) {
        if ($null -eq $previous[$key]) {
            Remove-Item -LiteralPath "Env:$key" -ErrorAction SilentlyContinue
        } else {
            [Environment]::SetEnvironmentVariable($key, $previous[$key], 'Process')
        }
    }
}
