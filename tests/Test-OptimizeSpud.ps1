#Requires -Version 5.1
# Run directly with Windows PowerShell or pwsh. No Pester or GPU required.
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$scriptPath = Join-Path $PSScriptRoot '..\scripts\Optimize-Spud.ps1'
$original = $env:LOCALAPPDATA
$temporaryRoot = [System.IO.Path]::GetTempPath()
$name = 'Spud test ' + [guid]::NewGuid().ToString('N')
$sandbox = Join-Path $temporaryRoot $name
$parameters = @{
    Model = Join-Path $sandbox 'sample model.spud'
    SpudPath = Join-Path $PSScriptRoot 'fixtures\SpudCli.ps1'
    WarningAction = 'SilentlyContinue'
}
try {
    $env:LOCALAPPDATA = $sandbox
    [void][System.IO.Directory]::CreateDirectory($sandbox)
    [System.IO.File]::WriteAllText($parameters.Model, 'fixture')

    # Record arguments with a mock native CLI. No GPU or model required.
    $wrapper = $scriptPath
    $defaults = & $wrapper @parameters -Preview
    $expected = @('optimize', '--model', $parameters.Model,
                  '--environment', 'default', '--port', '14938')
    if (($defaults.args -join '|') -cne (($expected + '--preview') -join '|')) { throw 'Unexpected placement defaults.' }
    $shown = & $wrapper @parameters -Show -Environment work -KvK q8 -KvV q4 -GpuMiB 12288 -TrustVerified
    if ($shown.args -notcontains '--show' -or $shown.args -notcontains '--trust-verified' -or
        $shown.args -notcontains '12288' -or $shown.args -notcontains 'q4' -or $shown.args -notcontains 'work') {
        throw 'Missing placement override.'
    }
    $served = & $wrapper @parameters -Serve | ConvertFrom-Json
    if (($served -join '|') -cne (($expected + '--serve') -join '|')) { throw 'Implicit flags masked a profile.' }
    $pinned = & $wrapper @parameters -Serve -GpuExperts 0 | ConvertFrom-Json
    if (($pinned -join '|') -cne (($expected + @('--gpu-experts', '0', '--serve')) -join '|')) {
        throw 'Pinned count changed.'
    }
    $ple = & $wrapper @parameters -Serve -PleQueueDepth 2 | ConvertFrom-Json
    if ($ple -notcontains '--ple-queue-depth' -or $ple -notcontains '2') { throw 'Missing PLE override.' }
    $wide = & $wrapper @parameters -Serve -PleQueueDepth 64 | ConvertFrom-Json
    if ($wide -notcontains '64') { throw 'Missing maximum PLE queue depth.' }
    foreach ($bad in @(@{Environment='fail'}, @{Serve=$true; Show=$true}, @{GpuExperts=0}, @{KvK='q8'},
                     @{KvK='nvfp4'; KvV='q8'}, @{NoMtp=$true; DFlash2=$parameters.Model},
                     @{PleQueueDepth=65}, @{Show=$true; Preview=$true}, @{Serve=$true; Environment='fail'})) {
        $failed = $false
        try { $null = & $wrapper @parameters @bad } catch { $failed = $true }
        if (-not $failed) { throw 'Invalid placement invocation accepted.' }
    }

    # Precision switches reach the CLI and the printed start command.
    $precise = & $wrapper @parameters -ExactScores -Q8Prompt 6>&1
    $printed = $precise | Where-Object { "$_" -like 'To start Spud*' }
    $options = ($precise | Where-Object { $_.PSObject.Properties['args'] }).args
    foreach ($flag in 'exact-scores','q8-prompt') {
        if ($options -notcontains "--$flag") { throw "Missing --$flag." }
    }
    if ("$printed" -notlike '*-ExactScores -Q8Prompt*-Serve') { throw 'The start command lost a precision switch.' }

    $plain = & $wrapper @parameters -Preview -NoMtp -Ple $parameters.Model
    $at = [array]::IndexOf([object[]]$plain.args, '--ple')
    if ($plain.args -notcontains '--no-mtp' -or $at -lt 0 -or $plain.args[$at + 1] -cne $parameters.Model) {
        throw 'Missing companion or draft option.'
    }
    $flash = & $wrapper @parameters -Preview -DFlash2 $parameters.Model
    if ($flash.args -notcontains '--dflash2' -or $flash.args -contains '--no-mtp') { throw 'Missing DFlash2 draft.' }

    $suite = & $wrapper @parameters -Suite -Preview -GpuExperts 0 -Threads 6 -Runs 5
    foreach ($flag in '--suite','--preview','--gpu-experts','0','--threads','6','--runs','5') {
        if ($suite.args -notcontains $flag) { throw "Missing suite option $flag." }
    }
    Write-Host 'Spud optimizer wrapper tests passed.'
} finally {
    $env:LOCALAPPDATA = $original
    if (Test-Path -LiteralPath $sandbox) {
        $resolved = (Resolve-Path -LiteralPath $sandbox).ProviderPath
        if ($resolved -ne [System.IO.Path]::GetFullPath((Join-Path $temporaryRoot $name))) { throw 'Unexpected test path.' }
        Remove-Item -LiteralPath $resolved -Recurse -Force
    }
}
