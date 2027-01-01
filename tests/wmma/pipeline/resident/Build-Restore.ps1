param([Parameter(Mandatory)][string]$Base, [Parameter(Mandatory)][string]$Out)
$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $Out) {throw 'Use a fresh build directory'}
# Freeze the earlier failed packed module. The new source changes only
# the FP32 materialization between packed LDS reads and the dot restore.
New-Item -ItemType Directory -Path "$Out/source" | Out-Null
$source = (Get-Content -LiteralPath "$PSScriptRoot/packed.hip" -Raw).Replace([string][char]13, '')
$needle = @'
lo[i] = float(v[0]);
                hi[i] = float(v[1]);
'@
$replacement = @'
float a = float(v[0]), b = float(v[1]);
                // Materialize 32-bit operands before the group restore.
                // Empty asm constrains folding without issuing instructions.
                __asm__ volatile("" : "+v"(a), "+v"(b));
                lo[i] = a;
                hi[i] = b;
'@
$needle = $needle.Replace([string][char]13, '')
if (([regex]::Matches($source, [regex]::Escape($needle))).Count -ne 1) {throw 'Review packed conversion'}
$source.Replace($needle, $replacement) | Set-Content -Encoding utf8 "$Out/source/weave.hip"
Copy-Item -LiteralPath "$PSScriptRoot/Build-Weave.ps1" -Destination "$Out/source/Build-Weave.ps1"
& "$Out/source/Build-Weave.ps1" -Base $Base -Out "$Out/module"
Get-FileHash -LiteralPath @($PSCommandPath, "$PSScriptRoot/packed.py", "$PSScriptRoot/packed.hip") |
    Export-Csv "$Out/module/modules.csv" -Append
