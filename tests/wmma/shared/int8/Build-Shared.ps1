param([Parameter(Mandatory)][string]$Root,
      [Parameter(Mandatory)][string]$Out)
$ErrorActionPreference = 'Stop'
if (!$env:ROCM_PATH -or !$env:HIP_DEVICE_LIB_PATH) { throw 'Load the ROCm shell first' }
if (Test-Path -LiteralPath $Out) { throw "Use a fresh output directory $Out" }
$p3 = "$Root/pipeline/p3/linked"
$headers = 'crates/spud/kernels/shared/int8'
$llvm = "$env:ROCM_PATH/lib/llvm/bin"
New-Item -ItemType Directory -Path "$Out/linked" | Out-Null
Copy-Item -LiteralPath "$PSScriptRoot/trial.hip" -Destination $Out
Get-ChildItem -LiteralPath $headers -Filter '*.hpp' | ForEach-Object {
    Copy-Item -LiteralPath $_.FullName -Destination $Out
}
$flags = @('-std=c++17','-O3','-x','hip','--offload-arch=gfx1201','--offload-device-only',
    '--no-gpu-bundle-output','-c',"$Out/trial.hip",'-o',"$Out/trial.hsaco",
    "--rocm-path=$env:ROCM_PATH","--rocm-device-lib-path=$env:HIP_DEVICE_LIB_PATH")
$flags | ConvertTo-Json | Set-Content -LiteralPath "$Out/flags.json"
& "$llvm/clang++.exe" --version | Set-Content -LiteralPath "$Out/compiler.txt"
& "$llvm/clang++.exe" @flags *> "$Out/build.log"
if ($LASTEXITCODE) { Get-Content "$Out/build.log" -Tail 36 ; throw 'HIP build failed' }
$sets = [ordered]@{
    trial = ''
    hcdown = 'hcxd_next'
    pipeline = 'hcx_cols'
    kernels = 'norm_pack_prompt,hc_code_prompt,pack_rows,pack_reference'
    mmq = 'mmq_q8,mmq_tile_dense_q8_64,mmq_dense_q8_128'
}
foreach ($key in $sets.Keys) {
    $stem = "$Out/trial"
    $extra = @()
    if ($key -ne 'trial') {
        $stem = "$Out/linked/$key"
        Copy-Item -LiteralPath "$p3/$key.hsaco" -Destination "$stem.hsaco"
        if ((Get-FileHash "$stem.hsaco").Hash -ne (Get-FileHash "$p3/$key.hsaco").Hash) {
            throw "Changed control module $key"
        }
        $extra = @("--disassemble-symbols=$($sets[$key])")
    }
    & "$llvm/llvm-readobj.exe" --notes "$stem.hsaco" | Set-Content -LiteralPath "$stem.notes" -Encoding utf8
    if ($LASTEXITCODE) { throw "LLVM metadata $key" }
    & "$llvm/llvm-objdump.exe" --mcpu=gfx1201 -d @extra "$stem.hsaco" |
        Set-Content -LiteralPath "$stem.isa" -Encoding utf8
    if ($LASTEXITCODE) { throw "LLVM disassembly $key" }
}
$artifacts = @(Get-ChildItem -LiteralPath $Out -Recurse -File)
$artifacts | Get-FileHash | Export-Csv -LiteralPath "$Out/hashes.csv"
Get-FileHash -LiteralPath "$Out/trial.hsaco"
