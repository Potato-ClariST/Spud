# Device-only gfx1201 L0 module. Run from the repository root.
param(
    [Parameter(Mandatory)][string]$Out,
    [switch]$Experiments
)
$ErrorActionPreference = 'Stop'
if (!$env:ROCM_PATH -or !$env:HIP_DEVICE_LIB_PATH) { throw 'Run rocm-dev.ps1 first' }
if (Test-Path -LiteralPath $Out) { throw 'Use a new module directory' }
New-Item -ItemType Directory -Path $Out | Out-Null
$llvm = Join-Path $env:ROCM_PATH 'lib/llvm/bin'
$compiler = Join-Path $llvm 'clang++.exe'
$base = Join-Path $Out 'projection'
@'
#define HIP_ENABLE_WARP_SYNC_BUILTINS 1
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "prompt16.hip"
#include "q5.hpp"
#include "q5_lap.hpp"
#include "projection.hpp"
'@ | Set-Content -Encoding utf8 "$base.hip"
$inputs = @(
    $PSCommandPath, $compiler, "$base.hip",
    'crates/spud/wave.hpp', 'crates/spud/prompt16.hip', 'crates/spud/prompt16.hpp',
    'tests/wmma/pipeline/q5/q5.hpp', 'tests/wmma/pipeline/q5/q5_lap.hpp',
    'crates/spud/kernels/shared/projection/projection.hpp'
)
Get-FileHash -LiteralPath $inputs | Export-Csv -NoTypeInformation "$Out/sources.csv"
$flags = @(
    '-std=c++17', '-O3', '-x', 'hip', '--offload-arch=gfx1201', '--offload-device-only',
    '--no-gpu-bundle-output', '-c', "--rocm-path=$env:ROCM_PATH",
    "--rocm-device-lib-path=$env:HIP_DEVICE_LIB_PATH", '-Icrates/spud',
    '-Ithird_party/llama.cpp/ggml/include', '-Ithird_party/llama.cpp/ggml/src',
    '-Itests/wmma/pipeline/q5', '-Icrates/spud/kernels/shared/projection'
)
if ($Experiments) { $flags += '-DSPUD_PROJECTION_EXPERIMENTS' }
$flags += @("$base.hip", '-o', "$base.co")
$flags | ConvertTo-Json | Set-Content "$Out/flags.json"
& $compiler --version > "$Out/compiler.txt"
& $compiler @flags 2> "$Out/build.log"
if ($LASTEXITCODE) { Get-Content "$Out/build.log" -Tail 30; throw 'Compile failed' }
& "$llvm/llvm-objdump.exe" --mcpu=gfx1201 -d "$base.co" > "$base.isa"
if ($LASTEXITCODE) { throw 'Disassembly failed' }
& "$llvm/llvm-readobj.exe" --notes "$base.co" > "$base.notes"
if ($LASTEXITCODE) { throw 'Metadata extraction failed' }
Get-FileHash -LiteralPath "$base.co", "$base.isa", "$base.notes" | Export-Csv -NoTypeInformation "$Out/hashes.csv"
Write-Output "$base.co"
