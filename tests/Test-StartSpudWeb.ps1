#Requires -Version 5.1
# Exercise only argument forwarding. The test never opens a model or starts a worker.
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$wrapper = Join-Path $PSScriptRoot '..\scripts\Start-SpudWeb.ps1'
$parameters = @{ Model = 'sample model.spud'; Executable = 'Invoke-SpudWebFixture' }
$calls = @{ Count = 0 }
function Invoke-SpudWebFixture {
    $calls.Count++
    $args
}
# A PowerShell function leaves the native exit code unchanged.
$LASTEXITCODE = 0
$defaults = & $wrapper @parameters
$expected = @('serve', '--host', '127.0.0.1', '--port', '14938', '--model', $parameters.Model)
if (($defaults -join '|') -cne ($expected -join '|')) { throw 'Implicit options masked native tuning.' }

$diagnostic = & $wrapper @parameters -CheckBandwidth -TrustVerified -ExactScores -Q8Prompt
if (($diagnostic -join '|') -cne (($expected + @('--exact-scores','--q8-prompt','--trust-verified','--check-bandwidth')) -join '|')) {
    throw 'A diagnostic changed the placement or verification policy.'
}
$network = & $wrapper @parameters -Port 8081 -BindAddress '0.0.0.0' -TrustLoopback -TrustLan '192.168.1.0/24' `
    -TrustTailscale '100.64.0.1' -Context 64K
$expected = @('serve','--host','0.0.0.0','--port','8081','--model',$parameters.Model,'--ctx','65536',
              '--trust-loopback','--trust-lan','192.168.1.0/24','--trust-tailscale','100.64.0.1')
if (($network -join '|') -cne ($expected -join '|')) { throw 'Access or context overrides changed.' }

$fixed = & $wrapper @parameters -GpuExperts 0 -CheckBandwidth -Context 1M
$limited = & $wrapper @parameters -AutoGpuExperts 2400 -WmmaScores
foreach ($flag in '--no-profile','--auto-prefill','--gpu-prompt-groups','--mtp-2','--elastic-experts') {
    if ($fixed -notcontains $flag -or $limited -notcontains $flag) { throw "Missing manual option $flag." }
}
if ($fixed -contains '--auto-gpu-experts' -or $fixed -notcontains '--check-bandwidth' -or
    ($fixed -join ' ') -notmatch '--gpu-experts 0 ' -or $fixed -notcontains '1048576' -or
    $limited -contains '--gpu-experts' -or ($limited -join ' ') -notmatch '--auto-gpu-experts 2400 ' -or
    $limited -notcontains '--wmma-scores') { throw 'Manual placement changed.' }

$before = $calls.Count
& $wrapper @parameters -WhatIf
foreach ($bad in @(@{ GpuExperts = 0; AutoGpuExperts = 1 }, @{ AutoGpuExperts = 0; CheckBandwidth = $true },
                   @{ WmmaScores = $true; ExactScores = $true })) {
    $failed = $false
    try { $null = & $wrapper @parameters @bad } catch { $failed = $true }
    if (!$failed) { throw 'Conflicting options accepted.' }
}
if ($calls.Count -ne $before) { throw 'A dry run or invalid option reached the executable.' }
Write-Host 'Spud web wrapper tests passed.'
