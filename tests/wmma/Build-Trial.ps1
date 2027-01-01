param([Parameter(Mandatory)][string]$Out, [switch]$CodeProducts, [switch]$Panels, [switch]$Reuse,
    [switch]$Tiles, [switch]$Routed, [switch]$ActiveRows, [switch]$Schedule, [switch]$GroupCost,
    [switch]$NextOps, [switch]$Fair, [switch]$FinalIQ, [switch]$Down)
$ErrorActionPreference = 'Stop'
if (!$env:ROCM_PATH -or !$env:HIP_DEVICE_LIB_PATH) { throw 'Enable the ROCm development shell first.' }
New-Item -ItemType Directory -Path $Out -Force | Out-Null
$compiler = Join-Path $env:ROCM_PATH 'lib\llvm\bin\clang++.exe'
$llvm = Split-Path $compiler
$source = Get-Content -LiteralPath 'crates/spud/prompt16_formats.hip' -Raw
# The device-only decoder types precede the production kernel definitions.
$end = $source.IndexOf('// RMSNorm and the gated activation')
if ($end -lt 0) { throw 'Review the shared decoder boundary' }
$source.Substring(0,$end) | Set-Content -Encoding utf8 "$Out/trial_formats.hpp"
$flags = @('-std=c++17','-O3','-x','hip','--offload-arch=gfx1201','--offload-device-only',
    '--no-gpu-bundle-output','-c',"--rocm-path=$env:ROCM_PATH","--rocm-device-lib-path=$env:HIP_DEVICE_LIB_PATH",
    '-Icrates/spud','-Ithird_party/llama.cpp/ggml/include','-Ithird_party/llama.cpp/ggml/src',"-I$Out","-I$PSScriptRoot")
if ($Panels) {
    if (!$CodeProducts) { throw 'Panels require CodeProducts' }
    $flags += '-DSPUD_L0_PANELS=1'
    $ggml = Get-Content -LiteralPath 'crates/spud/ggml.hip' -Raw
    $begin = $ggml.IndexOf('__device__ inline void pack_eight')
    $end = $ggml.IndexOf('// SwiGLU as in the swiglu kernel')
    $vb = $ggml.IndexOf('// Qwen4 verifier projections.')
    $ve = $ggml.IndexOf('// A 256-column Q6_K projection')
    if ($begin -lt 0 -or $end -le $begin -or $vb -le $end -or $ve -le $vb) { throw 'Review packer boundary' }
    ($ggml.Substring($begin,$end-$begin)+$ggml.Substring($vb,$ve-$vb)) |
        Set-Content -Encoding utf8 "$Out/fixed_ggml.hpp"
    Get-FileHash "$Out/fixed_ggml.hpp","crates/spud/ggml.hip","crates/spud/mmvq.hpp" |
        Export-Csv "$Out/control-sha.csv"
}
if ($GroupCost -and !$Schedule) { throw 'GroupCost requires Schedule' }
if ($NextOps -and (!$Schedule -or $GroupCost)) { throw 'NextOps needs Schedule alone' }
if ($Fair -and (!$Schedule -or $NextOps -or $GroupCost)) { throw 'Fair needs Schedule alone' }
if ($FinalIQ -and !$Fair) { throw 'FinalIQ requires Fair' }
if ($Down -and (!$Fair -or $FinalIQ)) { throw 'Down needs Fair without FinalIQ' }
if ($Schedule -and (!$Routed -or $ActiveRows)) { throw 'Schedule requires Routed without ActiveRows' }
if ($ActiveRows) {
    if (!$Routed) { throw 'ActiveRows requires Routed' }
    $flags += '-DSPUD_L0_ACTIVE_ROWS=1'
}
$flags | ConvertTo-Json | Set-Content "$Out/flags.json"
& $compiler --version > "$Out/clang.txt"
Get-FileHash "$env:ROCM_PATH/include/hip/amd_detail/amd_hip_fp8.h","$PSScriptRoot/*.hip","$PSScriptRoot/*.hpp","$Out/trial_formats.hpp","crates/spud/wmma_window.hpp" |
    Export-Csv "$Out/source-sha.csv"
$units = if ($CodeProducts) { 'codes' } else { 'probe','quant' }
if ($Reuse -or $Tiles -or $Routed) {
    if ($Panels -or $CodeProducts -or ($Reuse -and $Tiles) -or ($Routed -and ($Reuse -or $Tiles))) {
        throw 'Choose one independent module'
    }
    Get-FileHash 'crates/spud/prompt16.hip','crates/spud/prompt16.hpp','crates/spud/mmvq.hpp','crates/spud/prompt16_experts.hpp' |
        Export-Csv "$Out/control-sha.csv"
    $units = if ($GroupCost) { 'group_cost' } elseif ($Schedule) { 'schedule' } elseif ($Routed) { 'routed' } elseif ($Tiles) { 'tiles' } else { 'reuse' }
    if ($NextOps) {
        $units = 'composite','p9','iq_next','share'
        Get-FileHash "$PSScriptRoot/affine/share.hpp" | Export-Csv "$Out/extra-sha.csv"
    }
    if ($Fair) { $units = 'compact' }
    if ($FinalIQ) { $units = 'challenge' }
    if ($Down) { $units = 'down' }
}
foreach ($unit in $units) {
    & $compiler @flags "$PSScriptRoot/$unit.hip" -o "$Out/$unit.co" 2> "$Out/$unit-build.log"
    if ($LASTEXITCODE) { throw "See $Out/$unit-build.log" }
    & "$llvm/llvm-objdump.exe" --mcpu=gfx1201 -d "$Out/$unit.co" > "$Out/$unit.isa"
    if ($LASTEXITCODE) { throw "objdump $unit" }
    & "$llvm/llvm-readobj.exe" --notes "$Out/$unit.co" > "$Out/$unit.notes"
    if ($LASTEXITCODE) { throw "readobj $unit" }
}
