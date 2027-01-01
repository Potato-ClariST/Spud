param([Parameter(Mandatory)][ValidatePattern('^[A-Za-z0-9_-]+$')][string]$Tag,
      [string]$Tree = 'target/lab-direct', [string]$CargoOut = 'target/direct',
      [switch]$Ops, [string]$Root = 'benchmark-results/wmma-gfx1201-da5b3d9')
$ErrorActionPreference = 'Stop'
[System.Diagnostics.Process]::GetCurrentProcess().PriorityClass = 'BelowNormal'
if (!$env:ROCM_PATH) { throw 'Run rocm-dev.ps1 first' }
$buildRoot = 'target/agent-packing/shared'
$out = "$buildRoot/$Tag"
$staged = "$buildRoot/$Tag-driver"
if ((Test-Path -LiteralPath $out) -or (Test-Path -LiteralPath $staged)) {
    throw 'Use a new tag for each build'
}
New-Item -ItemType Directory -Path "$staged/gqa" | Out-Null
$oldTemp = $env:TEMP
$oldTmp = $env:TMP
try {
    $env:TEMP = $env:TMP = (Resolve-Path -LiteralPath $staged).Path
    # Reuse the production-context module driver and its compiler flags.
    $driver = "$PSScriptRoot/../../pipeline/Build-Module.ps1"
    $source = 'crates/spud/kernels/shared/gqa/gqa.hpp'
    Copy-Item -LiteralPath $driver -Destination "$staged/Build-Module.ps1"
    Copy-Item -LiteralPath $source -Destination "$staged/gqa/gqa.hpp"
    if ($Ops) {
        $adapter = 'crates/spud/kernels/shared/gqa/ops.hpp'
        Add-Content -LiteralPath "$staged/gqa/gqa.hpp" -Value (Get-Content -LiteralPath $adapter -Raw) -Encoding utf8
    }
    & "$staged/Build-Module.ps1" -Out $out -Groups gqa -Tree $Tree -CargoOut $CargoOut
    if ($Ops) {
        $llvm = "$env:ROCM_PATH/lib/llvm/bin"
        $image = "$Root/pipeline/p3/linked/gqa16.hsaco"
        Copy-Item -LiteralPath $image -Destination "$out/gqa16.hsaco"
        & "$llvm/llvm-readobj.exe" --notes "$out/gqa16.hsaco" > "$out/gqa16.notes"
        if ($LASTEXITCODE) { throw 'gqa16 metadata' }
        & "$llvm/llvm-objdump.exe" --mcpu=gfx1201 -d "$out/gqa16.hsaco" > "$out/gqa16.isa"
        if ($LASTEXITCODE) { throw 'gqa16 disassembly' }
        Get-FileHash -LiteralPath $adapter,$image,"$out/gqa16.hsaco","$out/gqa16.notes","$out/gqa16.isa" |
            Export-Csv -LiteralPath "$out/transformer.csv"
    }
    Get-FileHash -LiteralPath $PSCommandPath,$source,$driver,"$Tree/crates/spud/gqa.hip","$Tree/crates/spud/attention.hpp","$Tree/crates/spud/wave.hpp" |
        Export-Csv -LiteralPath "$out/shared-sources.csv"
} finally {
    $env:TEMP = $oldTemp
    $env:TMP = $oldTmp
}
