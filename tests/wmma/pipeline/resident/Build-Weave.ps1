param([Parameter(Mandatory)][string]$Base, [Parameter(Mandatory)][string]$Out)
$ErrorActionPreference = 'Stop'
if (!$env:ROCM_PATH -or !$env:HIP_DEVICE_LIB_PATH) {throw 'Enable rocm-dev.ps1 first'}
if (Test-Path -LiteralPath $Out) {throw 'Use a fresh build directory'}
$llvm = "$env:ROCM_PATH/lib/llvm/bin"
foreach ($file in (Import-Csv "$Base/modules.csv")) {
    if ((Get-FileHash -LiteralPath $file.Path).Hash -ne $file.Hash) {throw "Changed V1 input $($file.Path)"}
}
$flags = @(Get-Content -Raw "$Base/flags.json" | ConvertFrom-Json)
if ($flags[-4] -ne '-c' -or $flags[-2] -ne '-o') {throw 'Review V1 flags'}
New-Item -ItemType Directory -Path $Out | Out-Null
Copy-Item -LiteralPath "$PSScriptRoot/weave.hip" -Destination "$Out/weave.hip"
Copy-Item -LiteralPath "$Base/balanced.hip" -Destination "$Out/balanced.hip"
$flags[-3] = "$Out/weave.hip"
$flags[-1] = "$Out/weave.hsaco"
$flags | ConvertTo-Json | Set-Content "$Out/flags.json"
& "$llvm/clang++.exe" --version > "$Out/compiler.txt"
& "$llvm/clang++.exe" @flags 2> "$Out/build.log"
if ($LASTEXITCODE) {Get-Content "$Out/build.log" -First 24; throw 'clang'}
& "$llvm/llvm-objdump.exe" --mcpu=gfx1201 -d "$Out/weave.hsaco" > "$Out/weave.isa"
if ($LASTEXITCODE) {throw 'objdump'}
& "$llvm/llvm-readobj.exe" --notes "$Out/weave.hsaco" > "$Out/weave.notes"
if ($LASTEXITCODE) {throw 'readobj'}
Get-FileHash -LiteralPath @("$Base/modules.csv", "$Out/balanced.hip", "$Out/weave.hip", $PSCommandPath,
    "$Out/weave.hsaco", "$Out/weave.notes", "$Out/weave.isa", "$Out/flags.json") | Export-Csv "$Out/modules.csv"
