# Run in the ROCm developer shell from the repository root. Use a fresh folder.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Llama,
    [Parameter(Mandatory)][string]$Decoder,
    [Parameter(Mandatory)][string]$Table,
    [Parameter(Mandatory)][string]$Pack,
    [Parameter(Mandatory)][string]$OutputDirectory,
    [switch]$PromptGroups
)
$ErrorActionPreference = 'Stop'
$prior = @{}
foreach ($name in 'SPUD_TEST_MODEL','SPUD_QUALITY_MODE','SPUD_QUALITY_GPU','SPUD_QUALITY_KV_V','SPUD_QUALITY_DIR') {
    $prior[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
}
try {
    $env:SPUD_TEST_MODEL = (Resolve-Path -LiteralPath $Pack).Path
    $env:SPUD_QUALITY_MODE = 'q8-k'
    $env:SPUD_QUALITY_GPU = 'wide'
    ./tests/s2/Build-Oracle.ps1 -Llama $Llama
    $b = 'target/s2-cpu'
    $runner = "$b/bin/stock-rust.exe"
    clang++ -std=c++17 -O3 -I "$Llama/include" -I "$Llama/ggml/include" tests/s8/stock_quality.cpp `
        "$b/src/llama.lib" "$b/ggml/src/ggml-base.lib" -o $runner
    if ($LASTEXITCODE) { throw 'Stock evaluator build failed' }
    cargo build --release --offline --locked -p spud --features hip
    if ($LASTEXITCODE) { throw 'Spud build failed' }
    $extra = @()
    $values = @('q8','q4','nvfp4','q8-serial')
    if ($PromptGroups) {
        $extra += '--prompt-groups'
        $values += 'q8-groups','q8-groups-serial','q8-softmax','q8-softmax-serial'
    }
    python -B tests/s8/kv_rust.py --pack $Pack --decoder $Decoder --table $Table --out $OutputDirectory @extra
    if ($LASTEXITCODE) { throw 'Wrong model or corpus' }
    & $runner $Decoder $Table "$OutputDirectory/stock/cases.txt" "$OutputDirectory/stock/stock.jsonl" `
        2> "$OutputDirectory/stock/run.log"
    if ($LASTEXITCODE) { throw 'Stock evaluation failed' }
    foreach ($value in $values) {
        $env:SPUD_QUALITY_GPU = if ($value.StartsWith('q8')) { $value.Replace('q8','wide') } else { 'wide' }
        $env:SPUD_QUALITY_KV_V = $value.Split('-')[0]
        $env:SPUD_QUALITY_DIR = (Resolve-Path -LiteralPath "$OutputDirectory/$value").Path
        cargo test --release --locked --offline -p spud --features hip s8_quality -- --ignored --nocapture `
            > "$OutputDirectory/$value/run.log" 2>&1
        if ($LASTEXITCODE) { throw "Spud quality evaluation failed for $value" }
    }
    python -B tests/s8/kv_rust.py --report --out $OutputDirectory @extra > "$OutputDirectory/report.json"
    if ($LASTEXITCODE) { throw 'Quality report failed' }
    Get-Content -LiteralPath "$OutputDirectory/report.json"
} finally {
    foreach ($name in $prior.Keys) {
        [Environment]::SetEnvironmentVariable($name, $prior[$name], 'Process')
    }
}
