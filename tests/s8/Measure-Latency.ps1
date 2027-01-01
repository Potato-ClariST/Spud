# Same-prompt development pairs. Both executables must support RDNA 4 kernels.
# Keep each resident report and exclude run zero from the median.
param(
    [Parameter(Mandatory)][string]$Pack,
    [Parameter(Mandatory)][string]$Baseline,
    [string]$Candidate = 'target/release/spud.exe',
    [ValidateSet(8192,32768,131072,261632)][int]$InputTokens = 32768,
    [ValidateRange(0,10240)][int]$GpuExperts = 3270,
    [ValidateRange(1,8192)][int]$Tile = 2048,
    [ValidateRange(1,8192)][int]$BaselineTile = 512,
    [switch]$PromoteBoth,
    [switch]$ComparePromotion,
    [ValidateRange(1,1048576)][int]$Capacity = 262144,
    [switch]$PackedKv,
    [switch]$WideExperts,
    [switch]$CompactRouting,
    # Compare GPU groups against the compact top-eight router on the same inputs.
    [switch]$GpuPromptGroups,
    [switch]$GpuPromptSoftmax,
    [switch]$EarlyStage,
    # Hold the selected routing and upload policy fixed and vary only transfer capacity.
    [switch]$Stage16,
    [string]$OutputDirectory = 'benchmark-results/latency/paired'
)
$ErrorActionPreference = 'Stop'
if ($GpuPromptSoftmax -and !$GpuPromptGroups) { throw 'GPU softmax needs GPU prompt groups' }
if ($ComparePromotion -and $PromoteBoth) { throw 'Choose either ComparePromotion or PromoteBoth' }
$root = (New-Item -ItemType Directory -Force -Path $OutputDirectory).FullName
$folder = if ($InputTokens -eq 261632) { '256k' } else { "$InputTokens" }
$reference = @{}
$samples = foreach ($round in 0..5) {
    $order = if ($round % 2) { 'base','candidate' } else { 'candidate','base' }
    foreach ($mode in $order) {
        $cli, $chunk = $Baseline, $BaselineTile
        if ($ComparePromotion) { $chunk = $Tile }
        $promote = $PromoteBoth -or ($ComparePromotion -and $mode -eq 'candidate')
        if ($mode -eq 'candidate') { $cli, $chunk = $Candidate, $Tile }
        $out = Join-Path $root "$round-$mode"
        $candidateMode = $mode -eq 'candidate'
        $groups = $GpuPromptGroups -and ($Stage16 -or $candidateMode)
        $compact = if ($GpuPromptGroups) { !$groups } else { $CompactRouting -and ($EarlyStage -or $Stage16 -or $candidateMode) }
        & "$PSScriptRoot/Measure-Long.ps1" -Pack $Pack -Candidate $cli -InputTokens $InputTokens `
            -PrefillChunk $chunk -GpuExperts $GpuExperts -PromoteExperts:$promote -OutputDirectory $out `
            -Capacity $Capacity -PackedKv:($PackedKv -and $mode -eq 'candidate') `
            -GpuPromptSoftmax:($GpuPromptSoftmax -and $groups) `
            -WideExperts:($WideExperts -and $mode -eq 'candidate') `
            -CompactRouting:$compact -GpuPromptGroups:$groups -Stage16:($Stage16 -and $candidateMode) `
            -EarlyStage:($EarlyStage -and ($GpuPromptGroups -or $Stage16 -or $candidateMode)) | Out-Null
        $r = Get-Content -Raw "$out/$folder/resident.json" | ConvertFrom-Json
        if ($r.ctx -ne $Capacity -or $r.speculation -ne 'off' -or $r.threads -ne 8 -or
            $r.kv_k -ne 'q8' -or $r.kv_v -ne 'q8' -or $r.placement.cpu_activations -ne 'q8-k' -or
            !$r.placement.kernels.rdna4 -or !$r.placement.kernels.stream_experts -or
            $r.timing.decode_tps -le 0 -or $r.timing.prefill_tps -le 0) { throw 'Invalid settings or rates' }
        if (($mode -eq 'candidate' -or $PromoteBoth) -and !$r.mapped_decode) { throw 'Mapped exchange unavailable' }
        $ids = $r.generated -join ','
        if (!$reference.ContainsKey($mode)) { $reference[$mode] = $ids }
        if ($ids -cne $reference[$mode]) { throw "Prediction mismatch in $mode round $round" }
        # Changing placement switches some dots between Q8_K and Q8_1.
        # Require replay within each mode and record cross-mode differences.
        if (!$ComparePromotion -and $reference.Count -eq 2 -and $reference.base -cne $reference.candidate) {
            throw "Prediction mismatch between builds in round $round"
        }
        $t = $r.timing
        Write-Host "$mode round $round, prefill $($t.prefill_tps), decode $($t.decode_tps)"
        if (!$round) { continue }
        [pscustomobject]@{
            mode=$mode; round=$round; tile=$chunk; binary=(Get-FileHash $cli).Hash
            capacity=$r.ctx; packed_kv=[bool]$r.placement.kernels.packed_kv
            wide_experts=[bool]$r.placement.kernels.wide_experts
            compact_routing=[bool]$r.placement.kernels.compact_routing
            gpu_prompt_groups=[bool]$r.placement.kernels.gpu_prompt_groups
            gpu_prompt_softmax=[bool]$r.placement.kernels.gpu_prompt_softmax
            early_stage=[bool]$r.placement.kernels.early_stage
            stage_16=[bool]$r.placement.kernels.stage_16
            stage_bytes=$r.placement.reserve.expert_staging
            gpu_bytes=$r.memory.gpu_allocated
            transfers=$r.stream.transfers
            input=$InputTokens; output=$r.generated.Count; gpu_experts=$GpuExperts
            cpu_calls=$r.calls.cpu; promotion_s=$r.promotion.seconds; promoted=$r.promotion.triples
            predictions_match=($reference.base -ceq $reference.candidate)
            prompt=(Get-FileHash "$out/$folder/prompt.txt").Hash
            load_s=$t.load_s; ttft_s=$t.loaded_ttft_s; prefill=$t.prefill_tps; decode=$t.decode_tps
            p50=$t.p50_ms; p95=$t.p95_ms; p99=$t.p99_ms
            max_ms=($t.inter_token_ms | Measure-Object -Maximum).Maximum
            delivered=$r.generated.Count/($t.loaded_ttft_s+($r.generated.Count-1)/$t.decode_tps)
            streamed_bytes=$r.stream.weight_bytes; dxgi=$r.memory.peak_dxgi_sampled
            ple_reads=$r.ple.pages_read; ple_wait_ns=$r.ple.wait_ns
            min_host_free=$r.memory.min_host_free_sampled; working_set=$r.memory.after.peak_working_set
        }
    }
}
if (($samples.prompt | Sort-Object -Unique | Measure-Object).Count -ne 1) { throw 'Prompt changed' }
$samples | ConvertTo-Json | Set-Content -Encoding utf8 "$root/$folder-pairs.json"
foreach ($mode in 'base','candidate') {
    $group = $samples | Where-Object mode -eq $mode
    if (($group.binary | Sort-Object -Unique | Measure-Object).Count -ne 1) { throw "Binary changed in $mode" }
    $medians = [ordered]@{ mode=$mode }
    foreach ($metric in 'ttft_s','prefill','decode','p50','p95','p99','delivered') {
        $medians[$metric] = ($group.$metric | Sort-Object)[2]
    }
    [pscustomobject]$medians
}
