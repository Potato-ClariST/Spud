param([Parameter(Mandatory)][string]$Out,[switch]$Planes)
$ErrorActionPreference = 'Stop'
if (!$env:ROCM_PATH -or !$env:HIP_DEVICE_LIB_PATH) {throw 'Load the ROCm environment'}
if (Test-Path -LiteralPath $Out) {throw 'Use a fresh output path'}
$null = New-Item -ItemType Directory -Path $Out
$base = 'crates/spud'
$ggml = 'third_party/llama.cpp/ggml'
$llvm = "$env:ROCM_PATH/lib/llvm/bin"
$source = if ($Planes) {"$PSScriptRoot/planes.hip"} else {"$PSScriptRoot/matrix.hip"}
$flags = @('-std=c++17','-O3','-x','hip','--offload-arch=gfx1201','--offload-device-only',
    '--no-gpu-bundle-output','-c',$source,'-o',"$Out/stream.hsaco",
    "--rocm-path=$env:ROCM_PATH","--rocm-device-lib-path=$env:HIP_DEVICE_LIB_PATH",
    "-I$base","-I$ggml/include","-I$ggml/src","-I$env:ROCM_PATH/include")
$flags | ConvertTo-Json | Set-Content "$Out/flags.json"
& "$llvm/clang++.exe" --version > "$Out/compiler.txt"
& "$llvm/clang++.exe" @flags 2> "$Out/build.log"
if ($LASTEXITCODE) {Get-Content "$Out/build.log" -First 26; throw 'clang'}
& "$llvm/llvm-objdump.exe" --mcpu=gfx1201 -d "$Out/stream.hsaco" > "$Out/stream.isa"
if ($LASTEXITCODE) {throw 'objdump'}
& "$llvm/llvm-readobj.exe" --notes "$Out/stream.hsaco" > "$Out/stream.notes"
if ($LASTEXITCODE) {throw 'readobj'}
Get-FileHash -LiteralPath @($PSCommandPath,$source,"$PSScriptRoot/lanes.hpp","$PSScriptRoot/fixed.hpp","$PSScriptRoot/narrow_output.hpp","$base/kernels/shared/decode/iqs/iqs.hpp","$base/kernels/shared/decode/iq/common.hpp",
    "$base/kernels/shared/decode/iq/raw.hpp","$base/kernels/shared/decode/iq/stream.hpp",
    "$base/dense_math.hpp","$base/wave.hpp","$base/mmvq.hpp",
    "$ggml/src/ggml-common.h","$ggml/src/ggml-cuda/vecdotq.cuh","$llvm/clang++.exe",
    "$Out/flags.json","$Out/stream.hsaco","$Out/stream.notes","$Out/stream.isa") |
    Export-Csv -LiteralPath "$Out/modules.csv"
Copy-Item -LiteralPath "$base/kernels/shared/decode/iq/stream.hpp" -Destination "$Out/stream.hpp"
Get-FileHash "$Out/stream.hsaco"
