# Run from the repository root in the native ROCm developer shell.
param(
    [Parameter(Mandatory)][string]$Llama,
    [Parameter(Mandatory)][string]$Decoder,
    [Parameter(Mandatory)][string]$Table,
    [Parameter(Mandatory)][string]$Pack,
    [ValidateSet("s8","rdna4","stream","serial","long","promote","wide","device")][string]$Gpu = 's8'
)
$ErrorActionPreference = 'Stop'
$directory = if ($Gpu -eq 's8') { 'benchmark-results/quality' } else { "benchmark-results/quality-$Gpu" }
$base = (New-Item -ItemType Directory -Force $directory).FullName
$b = 'target/s2-cpu'
$previous = @{}
foreach ($key in 'SPUD_TEST_MODEL','SPUD_QUALITY_DIR','SPUD_QUALITY_MODE','SPUD_QUALITY_GPU') {
    $previous[$key] = [Environment]::GetEnvironmentVariable($key, 'Process')
}
try {
    $env:SPUD_TEST_MODEL = (Resolve-Path -LiteralPath $Pack).Path
    $env:SPUD_QUALITY_DIR = $base
    ./tests/s2/Build-Oracle.ps1 -Llama $Llama
    clang++ -std=c++17 -O3 -I "$Llama/include" -I "$Llama/ggml/include" tests/s8/stock_quality.cpp `
        "$b/src/llama.lib" "$b/ggml/src/ggml-base.lib" -o "$b/bin/stock-quality.exe"
    if ($LASTEXITCODE) { throw 'Stock inference build failed' }
    clang++ -std=c++17 -O3 -I "$Llama/ggml/include" tests/s2/ggml_dots.cpp `
        "$b/ggml/src/ggml-base.lib" "$b/ggml/src/ggml-cpu.lib" -o "$b/bin/ggml-dots.exe"
    if ($LASTEXITCODE) { throw 'ggml dot build failed' }
    & "$b/bin/ggml-dots.exe" "$base/ggml-dots.bin"
    if ($LASTEXITCODE) { throw 'ggml dot capture failed' }
    cargo test --offline --locked --release -p spud --features hip bench_ggml_dots -- --ignored --nocapture
    if ($LASTEXITCODE) { throw 'Q8_K projection check failed' }
    cargo build --offline --locked --release -p spud --features hip
    if ($LASTEXITCODE) { throw 'Spud build failed' }
    python tests/s8/quality.py --pack $Pack --decoder $Decoder --table $Table --out $base
    if ($LASTEXITCODE) { throw 'Quality panel preparation failed' }
    & "$b/bin/stock-quality.exe" $Decoder $Table "$base/cases.txt" "$base/stock.jsonl" 2> "$base/stock.log"
    if ($LASTEXITCODE) { throw "Stock evaluation failed. See $base/stock.log" }
    foreach ($mode in 'fp32','q8-k') {
        # Always retain the original FP32 activation oracle as a separate control.
        $env:SPUD_QUALITY_GPU = $null
        if ($mode -eq 'q8-k' -and $Gpu -ne 's8') { $env:SPUD_QUALITY_GPU = $Gpu }
        $env:SPUD_QUALITY_MODE = $mode
        cargo test --offline --locked --release -p spud --features hip s8_quality -- --ignored --nocapture
        if ($LASTEXITCODE) { throw "Spud evaluation failed for $mode" }
    }
    python tests/s8/quality.py --pack $Pack --out $base --report
    if ($LASTEXITCODE) { throw 'Quality report failed' }
} finally {
    foreach ($key in $previous.Keys) {
        [Environment]::SetEnvironmentVariable($key, $previous[$key], 'Process')
    }
}
