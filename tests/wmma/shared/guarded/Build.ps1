param([Parameter(Mandatory)][ValidatePattern('^[A-Za-z0-9_-]+$')][string]$Tag,
      [string]$Tree = 'target/lab-direct', [string]$CargoOut = 'target/direct',
      [string]$Root = 'benchmark-results/wmma-gfx1201-da5b3d9')
$ErrorActionPreference = 'Stop'
if (!$env:ROCM_PATH -or !$env:HIP_DEVICE_LIB_PATH) { throw 'Load rocm-dev.ps1 first' }
$base = "target/lab-guarded-$Tag"
$out = "$base/module"
if (Test-Path -LiteralPath $base) { throw 'Use a new tag' }
$driver = "$PSScriptRoot/../../pipeline/Build-Module.ps1"
$stage = "$PSScriptRoot/stage.py"
python -B $stage "$base/gqa"
if ($LASTEXITCODE) { throw 'Source staging failed' }
Copy-Item -LiteralPath $driver -Destination "$base/Build-Module.ps1"
& "$base/Build-Module.ps1" -Out $out -Groups gqa -Tree $Tree -CargoOut $CargoOut
$llvm = "$env:ROCM_PATH/lib/llvm/bin"
Copy-Item -LiteralPath "$Root/pipeline/p3/linked/gqa16.hsaco" -Destination "$out/gqa16.hsaco"
& "$llvm/llvm-readobj.exe" --notes "$out/gqa16.hsaco" > "$out/gqa16.notes"
if ($LASTEXITCODE) { throw 'P3 metadata' }
& "$llvm/llvm-objdump.exe" --mcpu=gfx1201 -d "$out/gqa16.hsaco" > "$out/gqa16.isa"
if ($LASTEXITCODE) { throw 'P3 disassembly' }
$src = 'crates/spud/kernels/shared/gqa'
Get-FileHash -LiteralPath $PSCommandPath,$stage,$driver,"$src/gqa.hpp","$src/ops.hpp","$base/gqa/gqa.hpp",
    "$Tree/crates/spud/gqa.hip","$Tree/crates/spud/attention.hpp","$Tree/crates/spud/wave.hpp",
    "$out/gqa16.hsaco","$out/gqa16.notes","$out/gqa16.isa" | Export-Csv "$out/guarded-sources.csv"
