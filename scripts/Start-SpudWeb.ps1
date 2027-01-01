# Foreground web server. Run from the native ROCm developer shell.
# With no placement flags, serve loads a matching profile or tunes on first use.
[CmdletBinding(SupportsShouldProcess)]
param(
    [Parameter(Mandatory)][string]$Model,
    [string]$Executable = (Join-Path $PSScriptRoot '../target/release/spud.exe'),
    [ValidateRange(1,65535)][int]$Port = 14938,
    [ValidateSet('64K','65536','256K','512K','1M','262144','524288','1048576')][string]$Context,
    [ipaddress]$BindAddress = '127.0.0.1',
    [switch]$TrustLoopback,
    [string]$TrustLan,
    [ipaddress]$TrustTailscale,
    # Only for a previously verified and unchanged local pack and sidecar.
    [switch]$TrustVerified,
    [switch]$CheckBandwidth,
    # FP16 WMMA is the default. Use -ExactScores for FP32 page scores.
    [switch]$WmmaScores,
    [Alias('exact-scores')][switch]$ExactScores,
    # The earlier Q8 kernels for long prompts. FP16 is the default.
    [Alias('q8-prompt')][switch]$Q8Prompt,
    [ValidateRange(0,10240)][int]$GpuExperts,
    [ValidateRange(0,10240)][int]$AutoGpuExperts
)

$ErrorActionPreference = 'Stop'
$fixed = $PSBoundParameters.ContainsKey('GpuExperts')
$ceiling = $PSBoundParameters.ContainsKey('AutoGpuExperts')
if (($fixed -or $CheckBandwidth) -and $ceiling) {
    throw 'Choose -AutoGpuExperts or a fixed count with optional -CheckBandwidth.'
}
$launch = @('serve', '--host', $BindAddress.ToString(), '--port', $Port, '--model', $Model)
# Even an explicit default context suppresses first-start tuning.
if ($PSBoundParameters.ContainsKey('Context')) {
    $tokens = switch ($Context) {
        '64K' { 65536 }
        '256K' { 262144 }
        '512K' { 524288 }
        '1M' { 1048576 }
        default { [int]$Context }
    }
    $launch += @('--ctx', $tokens)
}
if ($fixed -or $ceiling) {
    # Preserve the original streamed placement controls for manual counts.
    $launch += @(
        '--no-profile', '--stream-experts', '--wide-experts', '--stage-16', '--packed-kv', '--fused-decode',
        '--device-routing', '--kv-k', 'q8', '--kv-v', 'q8', '--mtp-2', '--gpu-prompt-groups',
        '--elastic-experts', '--mtp-adaptive-vocab', '--auto-prefill'
    )
    if ($fixed) { $launch += @('--gpu-experts', $GpuExperts) }
    else { $launch += @('--auto-gpu-experts', $AutoGpuExperts) }
}
if ($ExactScores -and $WmmaScores) { throw 'Choose either -ExactScores or -WmmaScores.' }
if ($ExactScores) { $launch += '--exact-scores' }
elseif ($WmmaScores) { $launch += '--wmma-scores' }
if ($Q8Prompt) { $launch += '--q8-prompt' }
if ($TrustLoopback) { $launch += '--trust-loopback' }
if ($TrustLan) { $launch += @('--trust-lan', $TrustLan) }
if ($TrustTailscale) { $launch += @('--trust-tailscale', $TrustTailscale.ToString()) }
if ($TrustVerified) { $launch += '--trust-verified' }
if ($CheckBandwidth) { $launch += '--check-bandwidth' }

if (!$PSCmdlet.ShouldProcess("$Executable $($launch -join ' ')", 'Plan and serve')) { return }
# The native foreground server owns model verification, access checks and placement.
& $Executable @launch
if ($LASTEXITCODE -ne 0) { throw "Spud exited with code $LASTEXITCODE" }
