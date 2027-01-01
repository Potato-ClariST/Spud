param([Parameter(Mandatory)][string]$Base, [Parameter(Mandatory)][string]$Out)
$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $Out) {throw 'Use a fresh build directory'}
# The direct bit_cast of a vector subscript produced a broadcast of word 0.
# Materialize a scalar before casting. Keep the original FP contraction mode.
New-Item -ItemType Directory -Path "$Out/source" | Out-Null
$source = Get-Content -LiteralPath "$PSScriptRoot/packed.hip" -Raw
$needle = 'const auto v = __builtin_bit_cast(p16::H2,pair[i]);'
$replacement = @'
const U word = pair[i];
                const auto v = __builtin_bit_cast(p16::H2,word);
'@
if (([regex]::Matches($source, [regex]::Escape($needle))).Count -ne 1) {throw 'Review packed step'}
$source.Replace($needle, $replacement) | Set-Content -Encoding utf8 "$Out/source/weave.hip"
Copy-Item -LiteralPath "$PSScriptRoot/Build-Weave.ps1" -Destination "$Out/source/Build-Weave.ps1"
& "$Out/source/Build-Weave.ps1" -Base $Base -Out "$Out/module"
Get-FileHash -LiteralPath @($PSCommandPath, "$PSScriptRoot/packed.py", "$PSScriptRoot/packed.hip") |
    Export-Csv "$Out/module/modules.csv" -Append
