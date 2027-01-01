param([Parameter(Mandatory)][string]$Base, [Parameter(Mandatory)][string]$Out)
$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $Out) {throw 'Use a fresh build directory'}
# Run the same build recipe on a private source snapshot. Leave V1/V2 intact.
New-Item -ItemType Directory -Path "$Out/source" | Out-Null
Copy-Item -LiteralPath "$PSScriptRoot/packed.hip" -Destination "$Out/source/weave.hip"
Copy-Item -LiteralPath "$PSScriptRoot/Build-Weave.ps1" -Destination "$Out/source/Build-Weave.ps1"
& "$Out/source/Build-Weave.ps1" -Base $Base -Out "$Out/module"
Get-FileHash -LiteralPath @($PSCommandPath, "$PSScriptRoot/packed.py", "$PSScriptRoot/packed.hip") |
    Export-Csv "$Out/module/modules.csv" -Append
