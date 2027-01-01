#Requires -Version 5.1

<#
.SYNOPSIS
    Measure GPU expert placement and save a local Spud serving profile.
.DESCRIPTION
    Run with your usual applications open and other inference jobs stopped.
    Requires a HIP build of Spud. One worker finds the largest GPU expert
    count that stays in VRAM, then scores prefill and decode together at
    256K context and Q8/Q8 KV.
    Use -Ple with a direct Qwen4 GGUF, -NoMtp to tune without a draft or
    -DFlash2 in a dflash-eval build. Pass the same option with -Serve.
    DFlash2 needs a 2K to 256K context and Q8/Q8 KV.
    -ExactScores uses FP32 page scores for this run.
    -Q8Prompt uses the earlier Q8 kernels for long prompts in this run.
    Use -Preview to skip saving.
    Use -Show to inspect a profile or -Serve to start a foreground server
    with saved defaults. Normal spud serve --model tunes on a profile miss.
    -Serve -GpuExperts pins the count explicitly. Specify -KvV with -KvK.
    -Suite remains for older scripts and permits a pinned -GpuExperts.
.EXAMPLE
    .\scripts\Optimize-Spud.ps1 -Model .\model.spud
.EXAMPLE
    .\scripts\Optimize-Spud.ps1 -Model .\model.spud -Environment work -Threads 6 -Preview
.EXAMPLE
    .\scripts\Optimize-Spud.ps1 -Model .\model.spud -Serve
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Model,
    [string]$SpudPath = 'spud.exe',
    [string]$Ple,
    [string]$DFlash2,
    [switch]$NoMtp,
    [ValidatePattern('^[a-zA-Z0-9_-]{1,48}$')][string]$Environment = 'default',
    [ValidateSet(3, 5, 7)][int]$Runs = 3,
    [ValidateRange(1, 2147483647)][int]$Context,
    [ValidateSet('q8', 'q4', 'nvfp4')][string]$KvK,
    [ValidateSet('q8', 'q4', 'nvfp4')][string]$KvV,
    [ValidateRange(1, 2147483647)][int]$Threads,
    [ValidateRange(1, 2147483647)][int]$PrefillChunk,
    [ValidateRange(0, 10240)][int]$GpuExperts,
    [ValidateRange(1, 64)][int]$PleQueueDepth,
    [ValidateRange(1, 2147483647)][int]$GpuMiB,
    [ValidateRange(0, 2147483647)][int]$HostHeadroomMiB,
    [ValidateRange(0, 2147483647)][int]$MinGpuMarginMiB,
    [ValidateRange(0, 65535)][int]$Port = 14938,
    [switch]$ExactScores,
    [switch]$Q8Prompt,
    [switch]$TrustVerified,
    [switch]$Serve,
    [switch]$Show,
    [switch]$Suite,
    [switch]$Preview
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$modelFile = Get-Item -LiteralPath $Model
if ($modelFile -isnot [System.IO.FileInfo]) { throw 'Expected a converted Spud model file.' }
if (-not $PSBoundParameters.ContainsKey('SpudPath')) {
    $release = Join-Path $PSScriptRoot '..\target\release\spud.exe'
    if (Test-Path -LiteralPath $release -PathType Leaf) { $SpudPath = $release }
}
$command = Get-Command -Name $SpudPath -CommandType Application,ExternalScript -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $command) { throw "Cannot find $SpudPath. Supply -SpudPath or build Spud with HIP." }
$spud = $command.Source

if ($Suite) {
    foreach ($name in 'Serve', 'Show', 'MinGpuMarginMiB', 'Port') {
        if ($PSBoundParameters.ContainsKey($name)) { throw "-$name cannot be combined with -Suite." }
    }
}
if (($Serve -and ($Show -or $Preview)) -or ($Show -and $Preview)) {
    throw 'Choose only one of -Serve, -Show and -Preview.'
}
if ($PSBoundParameters.ContainsKey('GpuExperts') -and -not $Serve -and -not $Suite) {
    throw 'Use -Serve -GpuExperts to pin a count or omit -GpuExperts to tune it.'
}
if ($NoMtp -and $DFlash2) { throw 'Choose -NoMtp or -DFlash2.' }
if ($KvK -and -not $KvV) { throw 'Specify -KvV when setting -KvK.' }
$keyFormat = if ($KvV -eq 'nvfp4') { 'nvfp4' } else { 'q8' }
if ($KvK -and $KvK -ne $keyFormat) { throw "Use -KvK $keyFormat with -KvV $KvV." }
$options = @('optimize', '--model', $modelFile.FullName, '--environment', $Environment, '--port', $Port)
if ($Suite) { $options += '--suite' }
if ($Ple) { $options += '--ple', (Get-Item -LiteralPath $Ple).FullName }
if ($DFlash2) { $options += '--dflash2', (Get-Item -LiteralPath $DFlash2).FullName }
if ($NoMtp) { $options += '--no-mtp' }
if ($ExactScores) { $options += '--exact-scores' }
if ($Q8Prompt) { $options += '--q8-prompt' }
# Omitted settings stay unset so serving can use the stored profile.
$overrides = @{
    Runs = 'runs'; Context = 'ctx'; Threads = 'threads'; PrefillChunk = 'prefill-chunk'
    GpuMiB = 'gpu-mib'; GpuExperts = 'gpu-experts'; HostHeadroomMiB = 'host-headroom-mib'
    MinGpuMarginMiB = 'min-gpu-margin-mib'; PleQueueDepth = 'ple-queue-depth'
}
foreach ($name in $overrides.Keys) {
    if ($PSBoundParameters.ContainsKey($name)) {
        $options += @("--$($overrides[$name])", [string]$PSBoundParameters[$name])
    }
}
if ($KvV) { $options += @('--kv-v', $KvV.ToLowerInvariant()) }
if ($TrustVerified) { $options += '--trust-verified' }
if ($Serve) {
    & $spud @options --serve
    if ($LASTEXITCODE) { throw "Spud server exited with code $LASTEXITCODE." }
    return
}
if ($Preview) { $options += '--preview' }
if ($Show) { $options += '--show' }
$lines = & $spud @options
if ($LASTEXITCODE) { throw "Spud placement command failed with exit code $LASTEXITCODE." }
$profile = ($lines -join "`n") | ConvertFrom-Json
if ($profile.PSObject.Properties['unchanged']) { Write-Host 'No unlocked alternatives.'; return }
Write-Host "Selected $($profile.settings.gpu_experts) GPU experts at $($profile.median_decode_tps) tokens/s."
if ($Preview) {
    Write-Host 'Run the same command without -Preview to measure and save a profile.'
    return $profile
}

# Display a copyable command, keeping paths with spaces and quotes intact.
function Format-SpudLiteral([string]$Value) { "'" + $Value.Replace("'", "''") + "'" }
$launch = @('&', (Format-SpudLiteral $PSCommandPath), '-Model', (Format-SpudLiteral $modelFile.FullName))
if ($PSBoundParameters.ContainsKey('SpudPath')) { $launch += @('-SpudPath', (Format-SpudLiteral $spud)) }
if ($PSBoundParameters.ContainsKey('Environment')) { $launch += @('-Environment', (Format-SpudLiteral $Environment)) }
if ($PSBoundParameters.ContainsKey('Port')) { $launch += @('-Port', $Port) }
foreach ($name in 'Ple', 'DFlash2') {
    if ($PSBoundParameters.ContainsKey($name)) { $launch += @("-$name", (Format-SpudLiteral $PSBoundParameters[$name])) }
}
if ($NoMtp) { $launch += '-NoMtp' }
if ($ExactScores) { $launch += '-ExactScores' }
if ($Q8Prompt) { $launch += '-Q8Prompt' }
if ($TrustVerified) { $launch += '-TrustVerified' }
Write-Host "To start Spud, run $($launch -join ' ') -Serve"
return $profile
