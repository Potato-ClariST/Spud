#Requires -Version 5.1
<#
.SYNOPSIS
    Measure one coding input length using only RustingStrata's public bench CLI.
    Returns a path-free object. Each invocation has one repetition so that the
    median can be reconstructed from individual rates, even on bench.v1.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Model,
    [Parameter(Mandatory)][string]$Ple,
    [ValidateSet(8192, 32768, 131072, 261632)][int]$InputTokens = 8192,
    [string]$PromptFile = (Join-Path $PSScriptRoot '../tests/fixtures/optimizer-5ada87c.txt'),
    [string]$Engine = 'rustingstrata.exe'
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Get-SpudInputFile([string]$Path) {
    $file = Get-Item -LiteralPath $Path
    if ($file -isnot [System.IO.FileInfo] -or $file.Length -eq 0) {
        throw 'Expected a nonempty input file.'
    }
    return $file.FullName
}

function Read-SpudBaselineSample($Report, [int]$Depth) {
    if ($Report.schema -cne 'strata.bench.v1' -or $Report.backend -cne 'vulkan' -or
        $Report.device -isnot [array] -or $Report.device.Count -ne 1 -or $Report.device[0] -ne 0 -or
        $Report.kv -cne 'q8' -or $Report.ctx -ne 262144 -or $Report.chunk -ne 4096 -or
        $Report.tg -ne 512 -or $Report.reps -ne 1 -or $Report.mtp -ne $Depth -or
        $Report.results -isnot [array] -or $Report.results.Count -ne 1 -or $Report.results[0].pp -ne $InputTokens) {
        throw 'Unexpected baseline format or effective settings.'
    }
    $made = $Report.drafts.made
    $accepted = $Report.drafts.accepted
    # Windows PowerShell parses small counts as Int32, PowerShell 7 as Int64.
    if (($made -isnot [long] -and $made -isnot [int]) -or
        ($accepted -isnot [long] -and $accepted -isnot [int]) -or $made -lt 0 -or
        $accepted -lt 0 -or $accepted -gt $made -or (($Depth -eq 0) -ne ($made -eq 0))) {
        throw 'Draft activity does not match the requested speculation mode.'
    }
    $sample = $Report.results[0]
    foreach ($rate in $sample.prefill_tok_s.mean, $sample.decode_tok_s.mean) {
        if (($rate -isnot [double] -and $rate -isnot [long] -and $rate -isnot [decimal] -and $rate -isnot [int]) -or
            [double]::IsInfinity($rate) -or [double]::IsNaN($rate) -or $rate -le 0) {
            throw 'Invalid benchmark throughput.'
        }
    }
    [pscustomobject]@{
        prefill_tps = $sample.prefill_tok_s.mean
        decode_tps = $sample.decode_tok_s.mean
        drafts_made = $made
        drafts_accepted = $accepted
    }
}

$executable = (Get-Command -Name $Engine -CommandType Application,ExternalScript | Select-Object -First 1).Source
$version = & $executable --version
if ($LASTEXITCODE -ne 0 -or $version -isnot [string] -or $version -cnotmatch '^rustingstrata \d+\.\d+\.\d+$') {
    throw 'Unexpected engine version.'
}
$Model = Get-SpudInputFile $Model
$Ple = Get-SpudInputFile $Ple
$PromptFile = Get-SpudInputFile $PromptFile
function Get-SpudSha256([string]$Path) {
    (Get-FileHash -Algorithm SHA256 -LiteralPath $Path).Hash.ToLowerInvariant()
}
$hashes = [ordered]@{
    executable = Get-SpudSha256 $executable
    Model = Get-SpudSha256 $Model
    Ple = Get-SpudSha256 $Ple
    PromptFile = Get-SpudSha256 $PromptFile
}

$cases = foreach ($depth in 0, 2) {
    $samples = foreach ($run in 0..5) {
        Write-Host "MTP $depth, $InputTokens input tokens, run $run/5 (0 is warm-up)"
        # The engine's raw report may contain paths. Keep it outside the checkout.
        $raw = Join-Path ([IO.Path]::GetTempPath()) ('spud-' + [guid]::NewGuid() + '.json')
        try {
            $options = @(
                'bench', '--model', $Model, '--ple', $Ple, '--mmproj', 'none',
                '--gpu', '--backend', 'vulkan', '--device', '0', '--kv', 'q8',
                '--ctx', '262144', '--chunk', '4096', '--threads', '8', '--short', '32',
                '--vram-margin', '2048', '--ram-margin', '4096',
                '--pp', $InputTokens, '--tg', '512', '--prompt-file', $PromptFile,
                '--temp', '0', '--seed', '1', '--mtp', $depth, '--spec-type', 'none',
                '--reps', '1', '--json-out', $raw
            )
            & $executable @options | Out-Host
            if ($LASTEXITCODE -ne 0) { throw "Benchmark failed with exit code $LASTEXITCODE." }
            $report = Get-Content -LiteralPath $raw -Raw -Encoding UTF8 | ConvertFrom-Json
            $sample = Read-SpudBaselineSample $report $depth
            if ($run -gt 0) { $sample }
        } finally {
            if (Test-Path -LiteralPath $raw) { Remove-Item -LiteralPath $raw -Force }
        }
    }
    [pscustomobject]@{
        mtp = $depth
        median_prefill_tps = ($samples.prefill_tps | Sort-Object)[2]
        median_decode_tps = ($samples.decode_tps | Sort-Object)[2]
        samples = $samples
    }
}
[pscustomobject]@{
    schema = 1
    engine = $version
    sha256 = $hashes
    backend = 'vulkan'
    ctx = 262144
    input_tokens = $InputTokens
    output_tokens = 512
    kv = 'q8'
    cases = $cases
}
