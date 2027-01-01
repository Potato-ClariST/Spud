# Keep the isolated profile completely separate, including from previous lab suites.
[CmdletBinding()]
param([Parameter(Mandatory)][string]$Root)
$ErrorActionPreference = 'Stop'
if (!$env:ROCM_PATH -or !$env:HIP_DEVICE_LIB_PATH) { throw '請先載入 rocm-dev.ps1。' }
$Root = (Resolve-Path -LiteralPath $Root).Path
$lab = Join-Path $Root 'pipeline'
$dir = Join-Path $lab 'q4'
$engine = Join-Path $lab 'p3/spud-pipeline.exe'
if ((Get-FileHash -LiteralPath $engine).Hash -ne '120E489E3BA2F5D1B804CF88D0885CBCF7A6E22E2A39E7EA480FA631F692537F') {
    throw '版本有變。'
}
$case = (Get-Content -LiteralPath "$Root/v35.json" -Raw | ConvertFrom-Json).cases.'v35-q4-spud-auto'
if ($case.cmd[5] -cne $case.model -or $case.cmd[7] -cne 'v35-q4-auto') { throw '設定有變。' }
$case.cmd[7] = 'v35-q4-pipeline-pin'
if (Test-Path -LiteralPath "$dir/private") { throw '已有獨立 profile，保留記錄。' }
$previous = $env:LOCALAPPDATA
$prior = @(Get-ChildItem Env: | Where-Object { $_.Name -like 'SPUD_*' })
try {
    $env:LOCALAPPDATA = (New-Item -ItemType Directory -Path "$dir/private").FullName
    foreach ($item in $prior) { Remove-Item -LiteralPath "Env:$($item.Name)" }
    $env:SPUD_I8_PREFILL = 'off'
    $env:SPUD_PIPELINE = 'base'
    $options = @('optimize') + $case.cmd[4..($case.cmd.Count-1)] + @(
        '--ctx','262144','--kv-v','q8','--suite','--gpu-experts','2112','--prefill-chunk','4096',
        '--threads','8','--ple-queue-depth','64','--min-gpu-margin-mib','512')
    (@($engine)+$options) | ConvertTo-Json | Set-Content -LiteralPath "$dir/pin-args.json"
    Get-Date -Format o | Set-Content -LiteralPath "$dir/pin-start.txt"
    & $engine @options 1> "$dir/pin.json" 2> "$dir/pin.log"
    if ($LASTEXITCODE) { throw '請檢查 pin.log。' }
    $show = @('optimize') + $case.cmd[4..($case.cmd.Count-1)] + @('--show')
    & $engine @show 1> "$dir/pin-show.json" 2> "$dir/pin-show.log"
    if ($LASTEXITCODE) { throw '請檢查 pin-show.log。' }
    $s = Get-Content -LiteralPath "$dir/pin-show.json" -Raw | ConvertFrom-Json
    if ($s.profile_status -ne 'applied' -or $s.speculation -ne 'mtp-2' -or $s.settings.ctx -ne 262144 -or
        $s.settings.gpu_experts -ne 2112 -or $s.effective_gpu_experts -ne 2112 -or $s.settings.threads -ne 8 -or
        $s.settings.prefill_chunk -ne 4096 -or $s.settings.kv_v -ne 'q8' -or $s.min_dxgi_margin_mib -lt 512) {
        throw '請檢查實際套用嘅配置。'
    }
    Get-FileHash -LiteralPath $s.profile_path | Export-Csv -LiteralPath "$dir/pin-profile.csv"
    Get-Date -Format o | Set-Content -LiteralPath "$dir/pin-done.txt"
    $s | Select-Object profile_status,speculation,effective_gpu_experts,min_dxgi_margin_mib
} finally {
    $env:LOCALAPPDATA = $previous
    foreach ($key in 'SPUD_I8_PREFILL','SPUD_PIPELINE') { Remove-Item -LiteralPath "Env:$key" -ErrorAction SilentlyContinue }
    foreach ($item in $prior) { Set-Item -LiteralPath "Env:$($item.Name)" -Value $item.Value }
}
