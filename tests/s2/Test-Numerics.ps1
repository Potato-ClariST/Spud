# Run from the Spud root in the native ROCm developer shell.
param(
    [Parameter(Mandatory)][string]$Llama,
    [Parameter(Mandatory)][string]$Decoder,
    [Parameter(Mandatory)][string]$Table,
    [Parameter(Mandatory)][string]$Pack,
    [switch]$TrustVerified
)
$ErrorActionPreference = 'Stop'
$base = (New-Item -ItemType Directory -Force benchmark-results/s2).FullName
$cli = '.\target\release\spud.exe'
$oracle = '.\target\s2-cpu\bin\s2-llama.exe'
$previous = @{}
foreach ($key in 'SPUD_TRACE_CASE','SPUD_TRACE_MODE','SPUD_TRACE_DIR','SPUD_TEST_MODEL','OPENBLAS_NUM_THREADS') {
    $previous[$key] = [Environment]::GetEnvironmentVariable($key, 'Process')
}
try {
    & "$PSScriptRoot\Build-Oracle.ps1" -Llama $Llama
    cargo build --offline --locked --release -p spud --features hip
    if ($LASTEXITCODE) { throw 'Spud build failed' }
    if (-not $TrustVerified) {
        cargo run --offline --locked --release -p spud-pack -- verify --model $Pack
        if ($LASTEXITCODE) { throw 'Pack verification failed' }
    }
    python tests/s2/fixtures.py --cli $cli --pack $Pack --decoder $Decoder --table $Table --out $base
    if ($LASTEXITCODE) { throw 'Fixture preparation failed' }
    foreach ($case in 'short-stock','short-aligned','short-float','long-stock','code-stock') {
        $name,$mode = $case.Split('-')
        if ($name -eq 'code') { $mode = 'score' }
        & $oracle $Decoder $Table "$base/$name.txt" "$base/$case.bin" $mode 8 2> "$base/$case.log"
        if ($LASTEXITCODE) { throw "Reference failed. See $base/$case.log" }
    }
    $env:SPUD_TEST_MODEL = (Resolve-Path -LiteralPath $Pack).Path
    $env:SPUD_TRACE_DIR = $base
    foreach ($case in 'short-scalar','short-scalar8','short-hip','short-hip8','long-hip','long-hip8','code-hip','code-hip8') {
        $env:SPUD_TRACE_CASE,$env:SPUD_TRACE_MODE = $case.Split('-')
        cargo test --offline --locked --release -p spud --features hip s2_trace -- --ignored --nocapture
        if ($LASTEXITCODE) { throw "Spud capture failed for $case" }
    }
    $env:OPENBLAS_NUM_THREADS = '1'
    python tests/s2/compare.py $base
    if ($LASTEXITCODE) { throw "Numerical regression. See $base/comparison.json" }
    cargo test --offline --locked --release -p spud --features hip s2_index -- --ignored --nocapture
    if ($LASTEXITCODE) { throw 'Index replay failed' }
} finally {
    foreach ($key in $previous.Keys) {
        [Environment]::SetEnvironmentVariable($key, $previous[$key], 'Process')
    }
}
