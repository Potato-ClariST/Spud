param([Parameter(Mandatory)][string]$Out,[switch]$Flow,[switch]$Pair,[switch]$Family)
$ErrorActionPreference = 'Stop'
if (!$env:ROCM_PATH -or !$env:HIP_DEVICE_LIB_PATH) {throw 'Load the ROCm environment'}
if (Test-Path -LiteralPath $Out) {throw 'Use a fresh output path'}
$null = New-Item -ItemType Directory -Path $Out
$base = 'crates/spud'
$ggml = 'third_party/llama.cpp/ggml'
$llvm = "$env:ROCM_PATH/lib/llvm/bin"
$source = if ($Family) {"$PSScriptRoot/family.hip"} elseif ($Pair) {"$PSScriptRoot/pair.hip"} elseif ($Flow) {"$PSScriptRoot/flow.hip"} else {"$PSScriptRoot/compact.hip"}
$sourceText = Get-Content "$base/prompt16_formats.hip" -Raw
if (!$sourceText.Contains('KERNEL void p16_norm_pack')) {throw 'format helpers moved'}
$sourceText.Substring(0,$sourceText.IndexOf('KERNEL void p16_norm_pack')) | Set-Content "$Out/formats.hpp" -Encoding utf8
$flags = @('-std=c++17','-O3','-x','hip','--offload-arch=gfx1201','--offload-device-only',
    '--no-gpu-bundle-output','-DSPUD_NO_SLOT_PANEL','-c',$source,'-o',"$Out/compact.hsaco",
    "--rocm-path=$env:ROCM_PATH","--rocm-device-lib-path=$env:HIP_DEVICE_LIB_PATH",
    "-I$Out","-I$base","-I$ggml/include","-I$ggml/src","-I$env:ROCM_PATH/include")
$flags | ConvertTo-Json | Set-Content "$Out/flags.json"
& "$llvm/clang++.exe" --version > "$Out/compiler.txt"
& "$llvm/clang++.exe" @flags 2> "$Out/build.log"
if ($LASTEXITCODE) {Get-Content "$Out/build.log" -First 26; throw 'clang'}
& "$llvm/llvm-objdump.exe" --mcpu=gfx1201 -d "$Out/compact.hsaco" > "$Out/compact.isa"
if ($LASTEXITCODE) {throw 'objdump'}
& "$llvm/llvm-readobj.exe" --notes "$Out/compact.hsaco" > "$Out/compact.notes"
if ($LASTEXITCODE) {throw 'readobj'}
Get-FileHash -LiteralPath @($PSCommandPath,$source,"$PSScriptRoot/flow.hpp","$PSScriptRoot/panel.hpp","$PSScriptRoot/pair.hpp",
    "$base/kernels/shared/quant/packed_trit.hpp","$base/kernels/shared/quant/low_bits.hpp","$base/kernels/shared/quant/formats.hpp",
    "$base/kernels/shared/decode/wave_pair.hpp","$base/kernels/shared/projection/dual.hpp","$base/kernels/shared/projection/short_q4.hpp",
    "$base/kernels/shared/projection/gated.hpp","$base/kernels/shared/iq/two.hpp","$base/kernels/shared/projection/projection.hpp",
    "$base/kernels/shared/iq/dense.hpp","$base/kernels/shared/iq/stream.hpp",
    "$base/prompt16.hpp","$Out/formats.hpp","$base/wave.hpp","$base/mmvq.hpp",
    "$ggml/src/ggml-common.h","$llvm/clang++.exe","$Out/flags.json",
    "$Out/compact.hsaco","$Out/compact.notes","$Out/compact.isa") |
    Export-Csv -LiteralPath "$Out/modules.csv"
