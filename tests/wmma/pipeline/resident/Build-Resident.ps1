param([Parameter(Mandatory)][string]$Out, [string]$Tree = 'target/lab-direct',
      [string]$CargoOut = 'target/direct')
$ErrorActionPreference = 'Stop'
if (!$env:ROCM_PATH -or !$env:HIP_DEVICE_LIB_PATH) {throw 'Enable rocm-dev.ps1 first'}
if (Test-Path -LiteralPath $Out) {throw 'Use a fresh build directory'}
$base = "$Tree/crates/spud"
$ggml = "$Tree/third_party/llama.cpp/ggml"
$llvm = "$env:ROCM_PATH/lib/llvm/bin"
$abi = @(Get-ChildItem "$CargoOut/release/build/spud" -Recurse -Filter qwen4_attention.hpp)
if ($abi.Count -ne 1) {throw 'Expected one Qwen4 attention ABI'}
New-Item -ItemType Directory -Path $Out | Out-Null
Copy-Item -LiteralPath $abi[0].FullName -Destination "$Out/qwen4_attention.hpp"
Copy-Item -LiteralPath "$PSScriptRoot/balanced.hip" -Destination "$Out/balanced.hip"
$flags = @('-DSPUD_WMMA_TRIAL', '-DSPUD_DFLASH', '-std=c++17', '-O3', '-x', 'hip',
           '--offload-arch=gfx1201', '--offload-device-only', '--no-gpu-bundle-output',
           "--rocm-path=$env:ROCM_PATH", "--rocm-device-lib-path=$env:HIP_DEVICE_LIB_PATH",
           "-I$ggml/include", "-I$ggml/src", "-I$env:ROCM_PATH/include", "-I$Out", "-I$base",
           '-c', "$Out/balanced.hip", '-o', "$Out/balanced.hsaco")
$flags | ConvertTo-Json | Set-Content "$Out/flags.json"
& "$llvm/clang++.exe" --version > "$Out/compiler.txt"
& "$llvm/clang++.exe" @flags 2> "$Out/build.log"
if ($LASTEXITCODE) {Get-Content "$Out/build.log" -First 24; throw 'clang'}
& "$llvm/llvm-objdump.exe" --mcpu=gfx1201 -d "$Out/balanced.hsaco" > "$Out/balanced.isa"
if ($LASTEXITCODE) {throw 'objdump'}
& "$llvm/llvm-readobj.exe" --notes "$Out/balanced.hsaco" > "$Out/balanced.notes"
if ($LASTEXITCODE) {throw 'readobj'}
Get-FileHash -LiteralPath @("$base/quants.hip", "$base/prefill_trial.hpp", "$base/prompt16_formats.hip",
    "$base/prompt16.hpp", "$Out/qwen4_attention.hpp", "$llvm/clang++.exe", $PSCommandPath,
    "$Out/balanced.hip", "$Out/balanced.hsaco", "$Out/balanced.notes", "$Out/balanced.isa",
    "$Out/flags.json") | Export-Csv "$Out/modules.csv"
