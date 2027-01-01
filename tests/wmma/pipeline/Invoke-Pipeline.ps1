# PowerShell 7. Isolated launcher, no changes to the caller's environment or user profiles.
[CmdletBinding(PositionalBinding=$false)]
param(
    [Parameter(Mandatory)][string]$Root,
    [ValidateSet('IQ3_S','Q4_K_XL')][string]$Model = 'IQ3_S',
    [ValidateSet('Help','Show','Serve')][string]$Action = 'Help',
    [ValidateSet('A','Q','G','S','H','F')][string]$Arm,
    [ValidateRange(0,65535)][int]$Port = 0
)
$ErrorActionPreference = 'Stop'
if (!$env:ROCM_PATH -or !$env:HIP_DEVICE_LIB_PATH) { throw '請先載入 rocm-dev.ps1。' }
if (!$Arm -and $Action -eq 'Serve') { throw '啟動測試伺服器時請指定 -Arm。' }
if (!$Arm) { $Arm = 'A' }
$rootPath = (Resolve-Path -LiteralPath $Root).Path
$lab = Join-Path $rootPath 'pipeline'
$exe = Join-Path $lab 'p3/spud-pipeline.exe'
if ((Get-FileHash -LiteralPath $exe).Hash -ne '120E489E3BA2F5D1B804CF88D0885CBCF7A6E22E2A39E7EA480FA631F692537F') {
    throw '執行檔同 P3 測試記錄唔一致。'
}
$policy = @{ A='base'; Q='q5'; G='gqa'; S='scan,conv'; H='hc,down'; F='q5,gqa,scan,conv,hc,down' }
$settings = @{ SPUD_I8_PREFILL='off' }
$cfg = Get-Content -LiteralPath "$rootPath/v35.json" -Raw | ConvertFrom-Json
if ($Model -eq 'IQ3_S') {
    $settings += @{ SPUD_FP16_IQ3_XXS='fast'; SPUD_FP16_IQ3_S='fast'; SPUD_FP16_GATE_7='skip'
                    SPUD_FP16_DOWN_4='skip'; SPUD_FP16_DOWN_7='fast'; SPUD_FP16_DOWN_12='fast' }
    $private = "$rootPath/private"
    $hashes = "$rootPath/intpref/pin-profile.csv"
    $reference = Get-Content -LiteralPath "$rootPath/direct/direct-speed-1-B/run.json" -Raw | ConvertFrom-Json
    $modelPath = $reference.model
    $label = 'v35-iq3s-intpref-pin'
} else {
    if ($Arm -notin 'A','F') { throw 'Q4_K_XL 只量度過 -Arm A 同 -Arm F。' }
    $policy.F = 'gqa,scan,conv,hc,down'
    $private = "$lab/q4/private"
    $hashes = "$lab/q4/pin-profile.csv"
    $modelPath = $cfg.cases.'v35-q4-spud-auto'.model
    $label = 'v35-q4-pipeline-pin'
}
$settings.SPUD_PIPELINE = $policy[$Arm]
$profileRecord = @(Import-Csv -LiteralPath $hashes)
$private = (Resolve-Path -LiteralPath $private).Path
if ($profileRecord.Count -ne 1 -or
    !(Resolve-Path -LiteralPath $profileRecord[0].Path).Path.StartsWith($private + '\',[StringComparison]::OrdinalIgnoreCase) -or
    (Get-FileHash -LiteralPath $profileRecord[0].Path).Hash -ne $profileRecord[0].Hash) {
    throw '私人測試配置已改動或唔喺實驗目錄。'
}
$repo = (Resolve-Path -LiteralPath "$PSScriptRoot/../../..").Path
# Allow Spud to check model integrity normally when used outside the timed harness.
$options = @('--model',$modelPath,'--environment',$label)
if ($Action -eq 'Serve') {
    $arguments = @('serve','--port',"$Port") + $options
} elseif ($Action -eq 'Show') {
    $arguments = @('optimize','--show') + $options
} else {
    $arguments = @('--help')
}
$original = $env:LOCALAPPDATA
$inherited = @(Get-ChildItem Env: | Where-Object { $_.Name -like 'SPUD_*' })
Push-Location -LiteralPath $repo
try {
    foreach ($item in $inherited) { Remove-Item -LiteralPath "Env:$($item.Name)" }
    $env:LOCALAPPDATA = $private
    foreach ($key in $settings.Keys) { Set-Item -LiteralPath "Env:$key" -Value $settings[$key] }
    & $exe @arguments
    if ($LASTEXITCODE) { throw "Spud 結束碼 $LASTEXITCODE" }
} finally {
    Pop-Location
    $env:LOCALAPPDATA = $original
    foreach ($key in $settings.Keys) { Remove-Item -LiteralPath "Env:$key" -ErrorAction SilentlyContinue }
    foreach ($item in $inherited) { Set-Item -LiteralPath "Env:$($item.Name)" -Value $item.Value }
}
