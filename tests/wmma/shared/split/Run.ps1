param(
    [Parameter(Mandatory)][ValidatePattern('^[A-Za-z0-9_-]+$')][string]$Tag,
    [string]$Root = 'benchmark-results/wmma-gfx1201-da5b3d9',
    [string]$Tree = 'target/lab-direct',
    [string]$CargoOut = 'target/direct',
    [ValidateRange(1,256)][int]$Repeat = 16,
    [switch]$BuildOnly,
    [switch]$Screen
)
$ErrorActionPreference = 'Stop'
if (!$env:ROCM_PATH -or !$env:HIP_DEVICE_LIB_PATH) { throw 'Load rocm-dev.ps1 first' }
$out = "target/lab-split-$Tag"
$staged = "$out-driver"
$results = "$Root/shared/split-$Tag"
foreach ($path in $out,$staged,$results) {
    if (Test-Path -LiteralPath $path) { throw "Use a new tag, found $path" }
}
$driver = "$PSScriptRoot/../../pipeline/Build-Module.ps1"
$guard = "$PSScriptRoot/../guarded/stage.py"
$source = 'crates/spud/kernels/shared'
$adapter = "$source/split/listed.hpp"
$null = New-Item -ItemType Directory -Path $staged
$oldTemp = $env:TEMP
$oldTmp = $env:TMP
try {
    $env:TEMP = $env:TMP = (Resolve-Path -LiteralPath $staged).Path
    Copy-Item -LiteralPath $driver -Destination "$staged/Build-Module.ps1"
    python -B $guard "$staged/gqa"
    if ($LASTEXITCODE) { throw 'Guard staging failed' }
    $header = "$staged/gqa/gqa.hpp"
    if (!(Select-String -LiteralPath $header -SimpleMatch 'H vt=safe_transpose(' -Quiet)) {
        throw 'Guarded listed transpose missing'
    }
    Add-Content -LiteralPath $header -Value (Get-Content -LiteralPath $adapter -Raw) -Encoding utf8
    & "$staged/Build-Module.ps1" -Out $out -Groups gqa -Tree $Tree -CargoOut $CargoOut
    $llvm = "$env:ROCM_PATH/lib/llvm/bin"
    foreach ($unit in 'gqa16','kernels') {
        $image = "$Root/pipeline/p3/linked/$unit.hsaco"
        Copy-Item -LiteralPath $image -Destination "$out/$unit.hsaco"
        & "$llvm/llvm-readobj.exe" --notes "$out/$unit.hsaco" > "$out/$unit.notes"
        if ($LASTEXITCODE) { throw "metadata $unit" }
        & "$llvm/llvm-objdump.exe" --mcpu=gfx1201 -d "$out/$unit.hsaco" > "$out/$unit.isa"
        if ($LASTEXITCODE) { throw "assembly $unit" }
    }
    Get-FileHash -LiteralPath $PSCommandPath,$driver,$guard,$adapter,"$source/gqa/gqa.hpp","$source/gqa/ops.hpp",
        "$staged/gqa/guarded.patch","$PSScriptRoot/bench_split.py","$PSScriptRoot/../gqa/ops_bench.py",
        "$PSScriptRoot/../../pipeline/gqa_bench.py","$Tree/crates/spud/attention.hpp","$Tree/crates/spud/wave.hpp",
        "$out/gqa16.hsaco","$out/gqa16.notes","$out/gqa16.isa","$out/kernels.hsaco","$out/kernels.notes","$out/kernels.isa" |
        Export-Csv -LiteralPath "$out/split-sources.csv"
} finally {
    $env:TEMP = $oldTemp
    $env:TMP = $oldTmp
}
if (!$BuildOnly) {
    $flags = @('--root',$Root,'--module',"$out/trial.hsaco",'--out',$results,'--repeat',$Repeat)
    if ($Screen) { $flags += '--screen' }
    python -B "$PSScriptRoot/bench_split.py" @flags
    if ($LASTEXITCODE) { throw 'Review split data' }
}
