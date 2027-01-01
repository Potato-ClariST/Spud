param([Parameter(Mandatory)][string]$Base, [Parameter(Mandatory)][string]$Out)
$ErrorActionPreference = 'Stop'
if (!$env:ROCM_PATH -or !$env:HIP_DEVICE_LIB_PATH) {throw 'Enable rocm-dev.ps1 first'}
if (Test-Path -LiteralPath $Out) {throw 'Use a fresh build directory'}
$llvm = "$env:ROCM_PATH/lib/llvm/bin"
$files = Import-Csv "$Base/modules.csv"
foreach ($file in $files) {
    if ((Get-FileHash -LiteralPath $file.Path).Hash -ne $file.Hash) {throw "Changed input $($file.Path)"}
}
$flags = @(Get-Content "$Base/flags.json" -Raw | ConvertFrom-Json)
if ($flags[7] -ne '-c' -or $flags[9] -ne '-o') {throw 'Review base compiler flags'}
New-Item -ItemType Directory -Path $Out | Out-Null
$flags[8] = "$Out/iq.hip"
$flags[10] = "$Out/iq.hsaco"
Copy-Item -LiteralPath "$Base/iq.hpp","$Base/formats.hpp",
    'crates/spud/kernels/shared/projection/projection.hpp',
    'crates/spud/kernels/shared/iq/stream.hpp' -Destination $Out
Copy-Item -LiteralPath "$Base/iq.hip" -Destination "$Out/iq.hip"
@'
#define SPUD_PROJECTION_TEMPLATE_ONLY 1
#include "projection.hpp"
#include "stream.hpp"
'@ | Add-Content -Encoding utf8 "$Out/iq.hip"
$flags | ConvertTo-Json | Set-Content "$Out/flags.json"
& "$llvm/clang++.exe" --version > "$Out/compiler.txt"
& "$llvm/clang++.exe" @flags 2> "$Out/build.log"
if ($LASTEXITCODE) {Get-Content "$Out/build.log" -First 24; throw 'clang'}
& "$llvm/llvm-objdump.exe" --mcpu=gfx1201 -d "$Out/iq.hsaco" > "$Out/iq.isa"
if ($LASTEXITCODE) {throw 'objdump'}
& "$llvm/llvm-readobj.exe" --notes "$Out/iq.hsaco" > "$Out/iq.notes"
if ($LASTEXITCODE) {throw 'readobj'}
$inputs = @($files.Path | Where-Object { $_ -like '*lab-pipeline-p3*' })
Get-FileHash -LiteralPath ($inputs + @("$llvm/clang++.exe",$PSCommandPath,"$Out/iq.hpp","$Out/iq.hip",
    "$Out/stream.hpp","$Out/projection.hpp","$Out/formats.hpp","$Out/flags.json","$Out/iq.hsaco",
    "$Out/iq.isa","$Out/iq.notes")) | Export-Csv "$Out/modules.csv"
