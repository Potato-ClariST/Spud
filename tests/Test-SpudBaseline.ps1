#Requires -Version 5.1
# Synthetic public CLI only. No engine, weights, GPU or network needed.
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$runner = Join-Path $PSScriptRoot '..\scripts\Measure-SpudBaseline.ps1'
$fixture = Join-Path $PSScriptRoot 'fixtures\BaselineCli.ps1'
$SpudFixture = @{
    model = $PSCommandPath
    ple = (Get-Item -LiteralPath $fixture).FullName
    prompt = (Get-Item -LiteralPath $runner).FullName
    scenario = 'valid'
    calls = 0
}
$params = @{
    Engine = $fixture
    Model = $SpudFixture.model
    Ple = $SpudFixture.ple
    PromptFile = $SpudFixture.prompt
    InputTokens = 32768
}
$report = & $runner @params
if ($SpudFixture.calls -ne 12 -or $report.input_tokens -ne 32768 -or
    $report.cases.Count -ne 2 -or $report.cases[0].median_decode_tps -ne 22 -or
    $report.cases[1].median_decode_tps -ne 24 -or $report.cases[1].median_prefill_tps -ne 150.5) {
    throw 'Unexpected trial count or medians.'
}
foreach ($case in $report.cases) {
    if ($case.samples.Count -ne 5 -or ($case.samples.decode_tps | Measure-Object -Maximum).Maximum -gt 32) {
        throw 'Warm-up was included in measurements.'
    }
}
if (($report | ConvertTo-Json -Depth 6) -match 'ps1|[A-Z]:\\' -or (Test-Path -LiteralPath $SpudFixture.raw)) {
    throw 'A local file name or raw report was retained.'
}
foreach ($scenario in 'precision', 'wrong-mode', 'silent-mtp', 'unexpected-drafts', 'invalid-count',
                      'short', 'bad-rate', 'partial', 'exit') {
    $SpudFixture.scenario = $scenario
    $failed = $false
    try { $null = & $runner @params }
    catch { $failed = $true }
    if (-not $failed -or (Test-Path -LiteralPath $SpudFixture.raw)) {
        throw "Incorrect handling of $scenario."
    }
}
Write-Host 'Spud baseline tests passed.'
