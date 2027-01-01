param([Parameter(Mandatory)][string]$Out)
$ErrorActionPreference = 'Stop'
if (!$env:ROCM_PATH) {throw 'Enable rocm-dev.ps1 first'}
if (Test-Path -LiteralPath $Out) {throw 'Use a fresh diagnostic directory'}
New-Item -ItemType Directory -Path $Out | Out-Null
$clang = "$env:ROCM_PATH/lib/llvm/bin/clang++.exe"
$flags = @('-std=c++17', '-O3', '-x', 'hip', '--offload-arch=gfx1201',
    '--offload-device-only', '-nogpuinc', '-nogpulib', '-S', '-emit-llvm',
    "$PSScriptRoot/bitcast.hip", '-o', "$Out/bitcast.ll")
$flags | ConvertTo-Json | Set-Content "$Out/flags.json"
& $clang --version > "$Out/compiler.txt"
& $clang @flags
if ($LASTEXITCODE) {throw 'clang'}
$ir = Get-Content -LiteralPath "$Out/bitcast.ll" -Raw
$direct = [regex]::Match($ir, '(?s)define [^\n]*@direct\(.*?\n\}').Value
$scalar = [regex]::Match($ir, '(?s)define [^\n]*@scalar\(.*?\n\}').Value
if (!$direct -or !$scalar) {throw 'Review missing LLVM functions'}
# This is a compiler diagnostic. Report changes in lowering without assuming
# every compiler must repeat the original broadcast.
$result = [ordered]@{
    direct_broadcast = [bool]($direct -match 'load i32,' -and $direct -match 'shufflevector .*zeroinitializer')
    scalar_vector_load = [bool]($scalar -match 'load <8 x i32>' -and $scalar -notmatch 'shufflevector')
    compiler = (Get-FileHash -LiteralPath $clang).Hash
    source = (Get-FileHash -LiteralPath "$PSScriptRoot/bitcast.hip").Hash
    ir = (Get-FileHash -LiteralPath "$Out/bitcast.ll").Hash
}
$result | ConvertTo-Json | Set-Content "$Out/diagnostic.json"
$result
