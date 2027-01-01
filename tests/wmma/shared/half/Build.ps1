param(
    [string]$Root = 'benchmark-results/wmma-gfx1201-da5b3d9',
    [Parameter(Mandatory)][string]$Out
)
$ErrorActionPreference = 'Stop'
if (!$env:ROCM_PATH -or !$env:HIP_DEVICE_LIB_PATH) {throw 'Enable rocm-dev.ps1 first'}
if (Test-Path -LiteralPath $Out) {throw 'Use a fresh output directory'}
$llvm = "$env:ROCM_PATH/lib/llvm/bin"
$base = "$Root/pipeline/p3"
$manifest = Import-Csv -LiteralPath "$base/modules.csv"
$headers = 'wave.hpp', 'prompt16.hpp', 'dense_math.hpp', 'kernels/shared/half/pack.hpp',
    'kernels/shared/half/norm.hpp', 'kernels/shared/half/glu.hpp'
New-Item -ItemType Directory -Path "$Out/kernels/shared/half" | Out-Null
foreach ($name in 'kernels','quants') {
    $stock = "$base/linked/$name.hsaco"
    $row = @($manifest | Where-Object { (Split-Path $_.Path -Leaf) -eq "$name.hsaco" })
    if ($row.Count -ne 1 -or (Get-FileHash -LiteralPath $stock).Hash -ne $row[0].Hash) {
        throw "P3 reference changed for $name"
    }
    Copy-Item -LiteralPath $stock -Destination "$Out/$name.hsaco"
}
$files = foreach ($header in $headers) {
    Copy-Item -LiteralPath "crates/spud/$header" -Destination "$Out/$header"
    "$Out/$header"
}
Copy-Item -LiteralPath "$PSScriptRoot/half.hip" -Destination "$Out/half.hip"
Get-FileHash -LiteralPath ($files + @("$Out/half.hip",$PSCommandPath,"$llvm/clang++.exe")) |
    Export-Csv "$Out/sources.csv"
$flags = @('-std=c++17','-O3','-x','hip','--offload-arch=gfx1201','--offload-device-only',
    '--no-gpu-bundle-output','-c',"--rocm-path=$env:ROCM_PATH","--rocm-device-lib-path=$env:HIP_DEVICE_LIB_PATH",
    "-I$Out","$Out/half.hip",'-o',"$Out/half.hsaco")
$flags | ConvertTo-Json | Set-Content "$Out/flags.json"
& "$llvm/clang++.exe" --version > "$Out/compiler.txt"
& "$llvm/clang++.exe" @flags 2> "$Out/build.log"
if ($LASTEXITCODE) { Get-Content "$Out/build.log" -TotalCount 30; throw 'compile' }
foreach ($unit in 'half','kernels','quants') {
    & "$llvm/llvm-objdump.exe" --mcpu=gfx1201 -d "$Out/$unit.hsaco" > "$Out/$unit.isa"
    if ($LASTEXITCODE) {throw "objdump $unit"}
    & "$llvm/llvm-readobj.exe" --notes "$Out/$unit.hsaco" > "$Out/$unit.notes"
    if ($LASTEXITCODE) {throw "readobj $unit"}
}
Get-FileHash "$Out/*.hsaco","$Out/*.isa","$Out/*.notes" | Export-Csv "$Out/hashes.csv"
