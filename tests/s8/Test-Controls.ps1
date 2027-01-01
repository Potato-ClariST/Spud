param([Parameter(Mandatory)] [string]$Radiance, [Parameter(Mandatory)] [string]$Strata)
$ErrorActionPreference = 'Stop'
function Confirm-SourcePin([string]$Root, [string]$Revision) {
    if ((git -C $Root rev-parse HEAD) -ne $Revision -or (git -C $Root status --porcelain)) {
        throw "Expected clean checkout at $Revision"
    }
}
Confirm-SourcePin $Radiance a0958bd695a422f2a4f592b780b1bf9b144a1868
Confirm-SourcePin $Strata 68d642db54d4e41054f74ff09d9d173dbcaa446d
$out = New-Item -ItemType Directory -Force -Path "$PSScriptRoot/../../target/s8-control"
$rad = (Resolve-Path "$Radiance/libr4d").Path
$q4 = (Resolve-Path "$Strata/engine/src/q4lite").Path
$files = foreach ($name in 'kkt_solve_k128_c64','chunk_scan_k128_v128_c64','gated_rmsnorm_h128') {
    # Build just the raw kernels and launchers, omitting Radiance plugin glue.
    $file = "r4d_gdn_${name}_bf16.hip"
    $source = Get-Content -Raw -LiteralPath "$rad/$file"
    $cut = $source.IndexOf('// ============================================================== the plugin ABI')
    if ($cut -lt 0) { throw "Unexpected source in $file" }
    $source.Substring(0,$cut).Replace('#include "r4d_gdn_args.h"', '') |
        Set-Content -Encoding utf8 -LiteralPath "$out/$file"
    "$out/$file"
}
& "$env:ROCM_PATH/lib/llvm/bin/clang++.exe" -O3 -std=c++17 -x hip --offload-arch=gfx1201 `
    "--rocm-path=$env:ROCM_PATH" "--rocm-device-lib-path=$env:HIP_DEVICE_LIB_PATH" `
    -I "$env:ROCM_PATH/include" -I $rad -I $q4 @files "$PSScriptRoot/control.hip" `
    -L "$env:ROCM_PATH/lib" -lamdhip64 -lrocblas -o "$out/control.exe"
if ($LASTEXITCODE) { throw 'S8 control build failed' }
& "$out/control.exe"
if ($LASTEXITCODE) { throw 'S8 control execution failed' }
