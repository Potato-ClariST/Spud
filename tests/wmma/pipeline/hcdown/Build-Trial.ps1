param([Parameter(Mandatory)][string]$Out, [string]$Control)
$ErrorActionPreference = 'Stop'
if (!$env:ROCM_PATH -or !$env:HIP_DEVICE_LIB_PATH) { throw 'Load the ROCm shell first' }
if (Test-Path -LiteralPath $Out) { throw "Choose a new output directory $Out" }
if (!$Control) {
    $objects = @(Get-ChildItem -LiteralPath 'target/direct/release/build/spud' -Recurse -Filter 'mmq.hsaco')
    if ($objects.Count -ne 1) { throw 'Specify the linked baseline --Control mmq.hsaco' }
    $Control = $objects[0].FullName
}
New-Item -ItemType Directory -Path $Out | Out-Null
Copy-Item -LiteralPath $Control -Destination "$Out/mmq.hsaco"
Copy-Item -LiteralPath "$PSScriptRoot/trial.hip","$PSScriptRoot/hcdown.hpp","$PSScriptRoot/pipe.hpp" -Destination $Out
$flags = @('-std=c++17','-O3','-x','hip','--offload-arch=gfx1201',
    '--offload-device-only','--no-gpu-bundle-output','-c',"$Out/trial.hip",
    '-o',"$Out/trial.hsaco","--rocm-path=$env:ROCM_PATH",
    "--rocm-device-lib-path=$env:HIP_DEVICE_LIB_PATH")
$flags | ConvertTo-Json | Set-Content "$Out/flags.json"
clang++ --version | Set-Content "$Out/compiler.txt"
clang++ @flags *> "$Out/build.log"
if ($LASTEXITCODE) { Get-Content "$Out/build.log" -Tail 40 ; throw 'HIP build failed' }
foreach ($name in 'mmq','trial') {
    llvm-readobj --notes "$Out/$name.hsaco" | Set-Content "$Out/$name.notes" -Encoding utf8
    if ($LASTEXITCODE) { throw "Failed metadata $name" }
    llvm-objdump --mcpu=gfx1201 -d "$Out/$name.hsaco" | Set-Content "$Out/$name.isa" -Encoding utf8
    if ($LASTEXITCODE) { throw "Failed ISA $name" }
}
Get-FileHash -LiteralPath $Control,"$Out/mmq.hsaco","$Out/trial.hsaco","$Out/trial.hip","$Out/hcdown.hpp","$Out/pipe.hpp" |
    Export-Csv -LiteralPath "$Out/modules.csv"
