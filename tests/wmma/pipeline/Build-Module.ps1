param([Parameter(Mandatory)][string]$Out, [string]$Groups = 'q5,gqa,scan,conv,norm',
    [string]$Tree = 'target/lab-direct', [string]$CargoOut = 'target/direct',
    [string]$Q5Extras = '')
$ErrorActionPreference = 'Stop'
if (!$env:ROCM_PATH -or !$env:HIP_DEVICE_LIB_PATH) {throw 'Run rocm-dev.ps1 first'}
if (Test-Path $Out) { throw 'Use a new module directory per build' }
New-Item -ItemType Directory -Path $Out | Out-Null
$llvm = "$env:ROCM_PATH/lib/llvm/bin"
$includes = @{
    q5 = @('prompt16', 'q5/q5.hpp')
    gqa = @('qsa', 'gqa/gqa.hpp')
    scan = @('strata', 'scan/scan.hpp')
    conv = @('resident', 'scan/conv.hpp')
    norm = @('prompt_hc', 'norm/norm.hpp')
}
$base = "$Tree/crates/spud"
$ggml = "$Tree/third_party/llama.cpp/ggml"
$abi = @(Get-ChildItem "$CargoOut/release/build/spud" -Recurse -Filter 'qwen4_attention.hpp')
if ($abi.Count -ne 1) { throw 'Supply one Qwen4 attention ABI' }
Copy-Item -LiteralPath $abi[0].FullName -Destination "$Out/qwen4_attention.hpp"
$source = Get-Content -LiteralPath "$base/gemv.hip" -Raw
$inputs = @("$base/gemv.hip", $abi[0].FullName, "$llvm/clang++.exe", $PSCommandPath)
foreach ($part in $Groups.Split(',')) {
    $unit, $file = $includes[$part]
    $token = '#include "' + $unit + '.hip"'
    if (!$file -or ([regex]::Matches($source, [regex]::Escape($token))).Count -ne 1) { throw "Unexpected include $part" }
    $snapshot = "$Out/$part.hpp"
    Copy-Item -LiteralPath "$PSScriptRoot/$file" -Destination $snapshot
    $inputs += @("$base/$unit.hip", $snapshot)
    $source = $source.Replace($token, ($token + [Environment]::NewLine + '#include "' + $part + '.hpp"'))
}
if ($Q5Extras) {
    $token = '#include "q5.hpp"'
    if (!$source.Contains($token)) { throw 'Include q5 in Groups' }
    $text = $token
    foreach ($kind in $Q5Extras.Split(',')) {
        if ($kind -notmatch '^[a-z0-9_]+$') { throw 'Invalid Q5 variant' }
        $snapshot = "$Out/q5_$kind.hpp"
        Copy-Item -LiteralPath "$PSScriptRoot/q5/q5_$kind.hpp" -Destination $snapshot
        $inputs += $snapshot
        $text += [Environment]::NewLine + '#include "q5_' + $kind + '.hpp"'
    }
    $source = $source.Replace($token, $text)
}
$source | Set-Content -Encoding utf8 "$Out/trial.hip"
Get-FileHash -LiteralPath ($inputs + "$Out/trial.hip") | Export-Csv "$Out/sources.csv"
$flags = @('-DSPUD_DFLASH','-std=c++17',"-I$ggml/include","-I$ggml/src","-I$env:ROCM_PATH/include",
    "-I$Out","-I$base",'-O3','-x','hip','--offload-arch=gfx1201','--offload-device-only',
    '--no-gpu-bundle-output','-c',"$Out/trial.hip",'-o',"$Out/trial.hsaco",
    "--rocm-path=$env:ROCM_PATH","--rocm-device-lib-path=$env:HIP_DEVICE_LIB_PATH")
$flags | ConvertTo-Json | Set-Content "$Out/flags.json"
& "$llvm/clang++.exe" --version > "$Out/compiler.txt"
& "$llvm/clang++.exe" @flags 2> "$Out/build.log"
if ($LASTEXITCODE) { Get-Content "$Out/build.log" -TotalCount 28; throw 'clang' }
& "$llvm/llvm-objdump.exe" --mcpu=gfx1201 -d "$Out/trial.hsaco" > "$Out/trial.isa"
if ($LASTEXITCODE) {throw 'objdump'}
& "$llvm/llvm-readobj.exe" --notes "$Out/trial.hsaco" > "$Out/trial.notes"
if ($LASTEXITCODE) {throw 'readobj'}
Get-FileHash -LiteralPath "$Out/trial.hsaco","$Out/trial.isa","$Out/trial.notes" |
    Tee-Object -Variable hashes | Export-Csv "$Out/hashes.csv"
$hashes[0].Hash
