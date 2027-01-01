param([Parameter(Mandatory)][string]$Out, [string]$Tree = 'target/lab-pipeline-p3')
$ErrorActionPreference = 'Stop'
if (!$env:ROCM_PATH -or !$env:HIP_DEVICE_LIB_PATH) {throw 'Enable rocm-dev.ps1 first'}
if (Test-Path -LiteralPath $Out) {throw 'Use a fresh build directory'}
$base = "$Tree/crates/spud"
$ggml = "$Tree/third_party/llama.cpp/ggml"
$llvm = "$env:ROCM_PATH/lib/llvm/bin"
$source = Get-Content "$base/prompt16_formats.hip" -Raw
$end = $source.IndexOf('// RMSNorm and the gated activation')
if ($end -lt 0) {throw 'Review the P3 decoder boundary'}
New-Item -ItemType Directory -Path $Out | Out-Null
$source.Substring(0,$end) | Set-Content -Encoding utf8 "$Out/formats.hpp"
Copy-Item -LiteralPath 'crates/spud/kernels/shared/iq/dense.hpp' -Destination "$Out/iq.hpp"
@'
#define HIP_ENABLE_WARP_SYNC_BUILTINS 1
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "wave.hpp"
#include "mmvq.hpp"
#pragma clang fp contract(on)
#include "formats.hpp"
#include "iq.hpp"
'@ | Set-Content -Encoding utf8 "$Out/iq.hip"
$flags = @('-std=c++17','-O3','-x','hip','--offload-arch=gfx1201','--offload-device-only',
    '--no-gpu-bundle-output','-c',"$Out/iq.hip",'-o',"$Out/iq.hsaco",
    "--rocm-path=$env:ROCM_PATH","--rocm-device-lib-path=$env:HIP_DEVICE_LIB_PATH",
    "-I$ggml/include","-I$ggml/src","-I$env:ROCM_PATH/include","-I$Out","-I$base")
$flags | ConvertTo-Json | Set-Content "$Out/flags.json"
& "$llvm/clang++.exe" --version > "$Out/compiler.txt"
& "$llvm/clang++.exe" @flags 2> "$Out/build.log"
if ($LASTEXITCODE) {Get-Content "$Out/build.log" -First 28; throw 'clang'}
& "$llvm/llvm-objdump.exe" --mcpu=gfx1201 -d "$Out/iq.hsaco" > "$Out/iq.isa"
if ($LASTEXITCODE) {throw 'objdump'}
& "$llvm/llvm-readobj.exe" --notes "$Out/iq.hsaco" > "$Out/iq.notes"
if ($LASTEXITCODE) {throw 'readobj'}
Get-FileHash -LiteralPath @("$base/prompt16.hpp","$base/prompt16_formats.hip","$base/prompt16_experts.hpp",
    "$base/wave.hpp","$base/mmvq.hpp","$ggml/src/ggml-common.h","$llvm/clang++.exe",$PSCommandPath,
    "$Out/iq.hip","$Out/iq.hpp","$Out/formats.hpp","$Out/flags.json","$Out/iq.hsaco",
    "$Out/iq.isa","$Out/iq.notes") | Export-Csv "$Out/modules.csv"
