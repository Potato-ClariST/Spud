param([Parameter(Mandatory)][string]$Out)
$ErrorActionPreference = 'Stop'
if (!$env:ROCM_PATH -or !$env:HIP_DEVICE_LIB_PATH) {throw 'Load the ROCm environment'}
if (Test-Path -LiteralPath $Out) {throw 'Use a fresh output path'}
$null = New-Item -ItemType Directory -Path $Out
$base = 'crates/spud'
$ggml = 'third_party/llama.cpp/ggml'
$llvm = "$env:ROCM_PATH/lib/llvm/bin"
$source = "$PSScriptRoot/routed.hip"
$flags = @('-std=c++17','-O3','-x','hip','--offload-arch=gfx1201','--offload-device-only',
    '--no-gpu-bundle-output','-c',$source,'-o',"$Out/routed.hsaco",
    "--rocm-path=$env:ROCM_PATH","--rocm-device-lib-path=$env:HIP_DEVICE_LIB_PATH",
    "-I$base","-I$ggml/include","-I$ggml/src","-I$env:ROCM_PATH/include")
$flags | ConvertTo-Json | Set-Content "$Out/flags.json"
& "$llvm/clang++.exe" --version > "$Out/compiler.txt"
& "$llvm/clang++.exe" @flags 2> "$Out/build.log"
if ($LASTEXITCODE) {Get-Content "$Out/build.log" -First 26; throw 'clang'}
& "$llvm/llvm-objdump.exe" --mcpu=gfx1201 -d "$Out/routed.hsaco" > "$Out/routed.isa"
if ($LASTEXITCODE) {throw 'objdump'}
& "$llvm/llvm-readobj.exe" --notes "$Out/routed.hsaco" > "$Out/routed.notes"
if ($LASTEXITCODE) {throw 'readobj'}
Get-FileHash -LiteralPath @($PSCommandPath,$source,"$base/experts.hpp","$base/mmvq.hpp",
    "$base/wave.hpp","$ggml/src/ggml-common.h","$ggml/src/ggml-cuda/vecdotq.cuh","$llvm/clang++.exe",
    "$Out/flags.json","$Out/routed.hsaco","$Out/routed.notes","$Out/routed.isa") |
    Export-Csv -LiteralPath "$Out/modules.csv"
