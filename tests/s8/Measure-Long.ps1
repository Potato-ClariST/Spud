# A longer retrieval and capacity smoke test in the native developer shell.
param(
    [Parameter(Mandatory)][string]$Pack,
    [string]$Candidate = 'target/release/spud.exe',
    [switch]$Full,
    [ValidateSet(8192,31797,32768,131072,261632)][int]$InputTokens = 31797,
    [ValidateRange(1,8192)][int]$PrefillChunk = 512,
    [ValidateRange(-1,10240)][int]$GpuExperts = -1,
    [switch]$MaxContext,
    [switch]$FitPrompt,
    [ValidateRange(0,1048576)][int]$Capacity = 0,
    [switch]$PackedKv,
    [ValidateSet('q8','q4','nvfp4')][string]$KvV = 'q8',
    [switch]$WideExperts,
    [switch]$WmmaScores,
    [switch]$ExactScores,
    [switch]$CompactRouting,
    [switch]$GpuPromptGroups,
    [switch]$GpuPromptSoftmax,
    [switch]$EarlyStage,
    [switch]$Stage16,
    [switch]$FusedDecode,
    [switch]$DeviceRouting,
    [switch]$Mtp2,
    [switch]$MtpShortlist,
    [switch]$ElasticExperts,
    [switch]$PromoteExperts,
    [switch]$PrepareOnly,
    [string]$OutputDirectory = 'benchmark-results/combined/long'
)
$ErrorActionPreference = 'Stop'
if ($Full) { $InputTokens = 261632 }
if ($InputTokens -eq 261632) { $OutputDirectory = Join-Path $OutputDirectory '256k' }
elseif ($InputTokens -ne 31797) { $OutputDirectory = Join-Path $OutputDirectory "$InputTokens" }
$folder = (New-Item -ItemType Directory -Path $OutputDirectory -Force).FullName
# Preserve the historical 2,270-token unit even when the tuning CLI changes.
$scriptText = (Get-Content -Raw -Encoding utf8 "$PSScriptRoot/../fixtures/optimizer-5ada87c.txt").Replace("`r`n","`n")
$before, $after, $ctx, $outputTokens, $expected = 4, 10, 32768, 16, 31797
$prefix = ''
if ($InputTokens -eq 261632) {
    # 115 copies at 2,270 tokens, 565 prefix tokens and 17 retrieval tokens.
    $before, $after, $ctx, $outputTokens, $expected = 33, 82, 262144, 512, 261632
    $prefix = $scriptText.Substring(0,1480) + "`n" + ("# TODO`n" * 20) + "#`n"
} elseif ($InputTokens -ne 31797) {
    # Same script and retrieval question. Vary answer depth and use
    # three-token and two-token comment lines to fill the exact budget.
    $ctx, $outputTokens, $expected = 262144, 512, $InputTokens
    $copies = [int][Math]::Floor(($expected - 17) / 2270)
    $before = switch ($expected) { 8192 { 0 } 32768 { 7 } 131072 { 43 } }
    $after = $copies - $before
    $pad = $expected - 17 - 2270 * $copies
    while ($pad % 3) {
        $prefix += "#`n"
        $pad -= 2
    }
    $prefix += "# TODO`n" * [int]($pad / 3)
}
if ($MaxContext) { $ctx = 262144 }
if ($FitPrompt) {
    if ($MaxContext) { throw 'Choose one context size' }
    $ctx = $expected + $outputTokens
}
$KvK = if ($KvV -eq 'nvfp4') { 'nvfp4' } else { 'q8' }
$extra = @('--prefill-chunk', $PrefillChunk, '--kv-k', $KvK, '--kv-v', $KvV)
if ($Capacity) {
    if ($MaxContext -or $FitPrompt -or $Capacity -lt ($expected + $outputTokens)) {
        throw 'Choose one capacity that fits both input and output'
    }
    $ctx = $Capacity
}
if ($PackedKv) { $extra += '--packed-kv' }
if ($WideExperts) { $extra += '--wide-experts' }
if ($WmmaScores) { $extra += '--wmma-scores' }
if ($ExactScores) { $extra += '--exact-scores' }
if ($CompactRouting) { $extra += '--compact-routing' }
if ($GpuPromptGroups) { $extra += '--gpu-prompt-groups' }
if ($GpuPromptSoftmax) { $extra += '--gpu-prompt-softmax' }
if ($EarlyStage) { $extra += '--early-stage' }
if ($Stage16) { $extra += '--stage-16' }
if ($FusedDecode) { $extra += '--fused-decode' }
if ($DeviceRouting) { $extra += '--device-routing' }
if ($Mtp2) { $extra += '--mtp-2' }
if ($MtpShortlist) { $extra += '--mtp-shortlist' }
if ($ElasticExperts) { $extra += '--elastic-experts' }
if ($PromoteExperts) { $extra += '--promote-experts' }
if ($GpuExperts -ge 0) { $extra += @('--gpu-experts', $GpuExperts) }
$promptText = $prefix + ($scriptText + "`n") * $before + "# The project codename is Marigold.`n" + ($scriptText + "`n") * $after + "# The project codename is"
$source = Join-Path $folder 'prompt.txt'
[System.IO.File]::WriteAllText($source,$promptText,[System.Text.UTF8Encoding]::new($false))
$digest = (Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash
$expectedHash = switch ($expected) {
    8192   { '92c38ab64075c2af5270e2fbd33d608de2c15ee7dda808a549559e0afca815dc' }
    31797  { '51ae6cb17486001cef9c109f1859ae52ba9ecc406c625d9f36152f5ead089b08' }
    32768  { 'e159ce7ec5a8c2ec1129157648091541422c1411b7beee67f4c8a7144e0a1ee3' }
    131072 { '5d43b4c1c164d8aaa3952dc5ec128353468c49bd34c5c555f7a76b1fb0bd71e3' }
    261632 { '0cf8173ed8245b1879eb9355b52b66435759f9f16c6712cfcba908e276ecd8d4' }
}
if ($expectedHash -and $digest -ne $expectedHash) { throw "Prompt changed at $expected inputs ($digest)" }
if ($PrepareOnly) { return }
# Earlier comparison builds require an explicit architecture switch.
$options = & $Candidate resident --help
if ($options -match '--rdna4') { $extra += '--rdna4' }
# These comparisons were made on the Q8 prompt kernels. The FP16 ones have a
# single way to group and normalize routes.
if ($options -match '--q8-prompt') { $extra += '--q8-prompt' }
$file = Join-Path $folder 'resident.json'
& $Candidate resident --model $Pack --trust-verified --ctx $ctx --gpu-mib 12288 --threads 8 `
    --stream-experts --cpu-activations q8-k --prompt-file $source --generate $outputTokens @extra > $file
if ($LASTEXITCODE) { throw "Long prompt failed" }
$r = Get-Content -Raw $file | ConvertFrom-Json
$r | Select-Object prompt_tokens,text,timing,stream | ConvertTo-Json -Depth 3
if ($r.prompt_tokens -ne $expected) { throw 'Prompt token count changed' }
if ($r.kv_k -ne $KvK -or $r.kv_v -ne $KvV) { throw 'Unexpected KV precision' }
if ($r.generated.Count -ne $outputTokens -or $r.timing.diagnostic) { throw 'Incomplete throughput run' }
if ($r.placement.reserve.prefill_tile -ne $PrefillChunk) { throw 'Unexpected effective prefill tile' }
if ($r.ctx -ne $ctx -or [bool]$r.placement.kernels.packed_kv -ne [bool]$PackedKv) { throw 'Unexpected capacity or KV load mode' }
if ([bool]$r.placement.kernels.wide_experts -ne [bool]$WideExperts) { throw 'Unexpected expert width' }
if (($WmmaScores -or $ExactScores -or $null -ne $r.placement.kernels.wmma_scores) -and
    [bool]$r.placement.kernels.wmma_scores -ne (!$ExactScores)) { throw 'Unexpected index score precision' }
if ([bool]$r.placement.kernels.compact_routing -ne [bool]$CompactRouting) { throw 'Unexpected prompt router' }
if ([bool]$r.placement.kernels.gpu_prompt_groups -ne [bool]$GpuPromptGroups) { throw 'Unexpected group scheduler' }
if ([bool]$r.placement.kernels.gpu_prompt_softmax -ne [bool]$GpuPromptSoftmax) { throw 'Unexpected prompt softmax' }
if ([bool]$r.placement.kernels.early_stage -ne [bool]$EarlyStage) { throw 'Unexpected upload order' }
if ([bool]$r.placement.kernels.stage_16 -ne [bool]$Stage16) { throw 'Unexpected transfer capacity' }
if ([bool]$r.placement.kernels.fused_decode -ne [bool]$FusedDecode) { throw 'Unexpected decode mode' }
if ([bool]$r.placement.kernels.device_routing -ne [bool]$DeviceRouting) { throw 'Unexpected routing mode' }
if ($Mtp2) {
    if ($r.speculation -ne 'mtp-2' -or $r.mtp.shortlist -isnot [bool] -or $r.mtp.shortlist -ne [bool]$MtpShortlist) { throw 'Unexpected draft settings' }
    $targetRows = $r.mtp.verified_rows
    if ($targetRows -lt ($outputTokens - 1) -or $targetRows -gt 3 * ($outputTokens - 1)) { throw 'Invalid target row count' }
} else {
    if ($r.speculation -ne 'off') { throw 'Unexpected speculation' }
    $targetRows = $outputTokens - 1
}
if ($DeviceRouting -and (($r.calls.device_routing_by_misses | Measure-Object -Sum).Sum -ne 40 * $targetRows)) { throw 'Incomplete device routing' }
if ($GpuExperts -ge 0 -and $r.placement.gpu_experts -ne $GpuExperts) { throw 'Unexpected placement' }
if ($PromoteExperts -and (!$r.promotion.requested -or $r.promotion.triples -le 0)) { throw 'No experts promoted' }
if ([bool]$r.promotion.elastic -ne [bool]$ElasticExperts) { throw 'Unexpected expert residency mode' }
if ($r.text -notmatch '^\s*Marigold\b') { throw 'Retrieval miss' }
