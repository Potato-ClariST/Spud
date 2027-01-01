param(
    [string]$Root = 'benchmark-results/wmma-gfx1201-da5b3d9',
    [string]$Out = 'target/agent-norm/shared/build',
    [switch]$Chain,
    [switch]$S2,
    [switch]$ModuleOnly
)
$ErrorActionPreference = 'Stop'
if (!$env:ROCM_PATH -or !$env:HIP_DEVICE_LIB_PATH) { throw 'Enable rocm-dev.ps1 first' }
if (Test-Path -LiteralPath $Out) { throw 'Use a fresh output directory' }
if ($ModuleOnly -and $Chain) { throw 'The P3 chain requires its original control' }
$llvm = "$env:ROCM_PATH/lib/llvm/bin"
$base = "$Root/pipeline/p3"
$control = "$base/linked/kernels.hsaco"
if (!$ModuleOnly) {
    $expected = @(Import-Csv "$base/modules.csv" | Where-Object { (Split-Path $_.Path -Leaf) -eq 'kernels.hsaco' })
    if ($expected.Count -ne 1 -or (Get-FileHash $control).Hash -ne $expected[0].Hash) {
        throw 'P3 linked control changed'
    }
}
New-Item -ItemType Directory -Path "$Out/kernels/shared/norm" | Out-Null
if (!$ModuleOnly) { Copy-Item $control "$Out/control.hsaco" }
if ($S2) {
    python -B "$PSScriptRoot/s2.py" "$Out"
    if ($LASTEXITCODE) { throw 'S2 source reconstruction failed' }
} else {
    Copy-Item crates/spud/wave.hpp "$Out/wave.hpp"
    Copy-Item crates/spud/dense_math.hpp "$Out/dense_math.hpp"
    Copy-Item crates/spud/kernels/shared/norm/prompt.hpp "$Out/kernels/shared/norm/prompt.hpp"
    Copy-Item crates/spud/kernels/shared/norm/weighted.hpp "$Out/kernels/shared/norm/weighted.hpp"
    Copy-Item "$PSScriptRoot/norm.hip" "$Out/norm.hip"
}
Copy-Item "$PSScriptRoot/bench.py" "$Out/driver.py"
Copy-Item "$PSScriptRoot/weighted.py" "$Out/weighted.py"
Copy-Item "$PSScriptRoot/chain.py" "$Out/chain.py"
Copy-Item $PSCommandPath "$Out/Build.ps1"
Get-FileHash "$Out/norm.hip","$Out/kernels/shared/norm/*.hpp","$Out/*.hpp","$PSScriptRoot/s2.py",
    "$PSScriptRoot/bench.py","$PSScriptRoot/weighted.py","$PSScriptRoot/chain.py",
    $PSCommandPath,"$llvm/clang++.exe" | Export-Csv "$Out/sources.csv"
$flags = @('-std=c++17','-O3','-x','hip','--offload-arch=gfx1201','--offload-device-only',
    '--no-gpu-bundle-output','-c',"--rocm-path=$env:ROCM_PATH","--rocm-device-lib-path=$env:HIP_DEVICE_LIB_PATH",
    "-I$Out","$Out/norm.hip",'-o',"$Out/norm.hsaco")
$flags | ConvertTo-Json | Set-Content "$Out/flags.json"
& "$llvm/clang++.exe" --version > "$Out/compiler.txt"
& "$llvm/clang++.exe" @flags 2> "$Out/build.log"
if ($LASTEXITCODE) { Get-Content "$Out/build.log" -TotalCount 24; throw 'compile' }
$units = @('norm')
if (!$ModuleOnly) { $units += 'control' }
if ($Chain) {
    foreach ($unit in 'pipeline','hcdown') {
        Copy-Item "$base/linked/$unit.hsaco" "$Out/$unit.hsaco"
        $units += $unit
    }
}
foreach ($unit in $units) {
    & "$llvm/llvm-objdump.exe" --mcpu=gfx1201 -d "$Out/$unit.hsaco" > "$Out/$unit.isa"
    if ($LASTEXITCODE) { throw "objdump $unit" }
    & "$llvm/llvm-readobj.exe" --notes "$Out/$unit.hsaco" > "$Out/$unit.notes"
    if ($LASTEXITCODE) { throw "readobj $unit" }
}
Get-FileHash "$Out/*.hsaco","$Out/*.isa","$Out/*.notes" | Export-Csv "$Out/hashes.csv"
