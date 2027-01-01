# Opt in for one foreground command, with the exact binary selected by the L0 lab.
[CmdletBinding(PositionalBinding=$false)]
param(
    [Parameter(Mandatory)][string]$Root,
    [switch]$Extended,
    [Parameter(Mandatory)][string[]]$SpudArgs
)
$ErrorActionPreference = 'Stop'
if (!$env:ROCM_PATH -or !$env:HIP_DEVICE_LIB_PATH) { throw '請先載入 rocm-dev.ps1。' }
if (!$SpudArgs -or $SpudArgs[0] -notin 'serve','decode','--help') {
    throw '呢個獨立版本只供 serve、decode 或 --help 使用。'
}

$settings = @{ SPUD_I8_PREFILL = 'off'; SPUD_FP16_IQ3_XXS = 'fast'; SPUD_FP16_IQ3_S = 'fast' }
if ($Extended) {
    $lab = Join-Path $Root 'direct'
    $choice = Get-Content -LiteralPath (Join-Path $lab 'dispatch.json') -Raw | ConvertFrom-Json
    $settings += @{ SPUD_FP16_GATE_7 = 'skip'; SPUD_FP16_DOWN_4 = 'skip'
                    SPUD_FP16_DOWN_7 = 'fast'; SPUD_FP16_DOWN_12 = 'fast' }
    $selected = $choice.arms.B
    if (@($selected.PSObject.Properties).Count -ne $settings.Count) { throw '分派欄位數目有變。' }
    foreach ($key in $settings.Keys) {
        if ($selected.$key -cne $settings[$key]) { throw "分派欄位有變 $key" }
    }
} else {
    $lab = Join-Path $Root 'iqfix'
    $choice = Get-Content -LiteralPath (Join-Path $lab 'choice.json') -Raw | ConvertFrom-Json
    if ($choice.xxs -cne 'fast' -or $choice.s -cne 'fast') { throw 'IQ3 分派有變。' }
}
$exe = Join-Path $lab 'spud-prefill.exe'
if ((Get-FileHash -LiteralPath $exe).Hash -ne $choice.exe_sha256) {
    throw '執行檔或分派同已經量度嘅 FP16 修正版唔一致。'
}

# Do not leak the switch to other shells or inherit optional trial controls.
$prior = @(Get-ChildItem Env: | Where-Object { $_.Name -match '^SPUD_(I8_|FP16_(IQ3|GATE|DOWN)_|TRIAL_)' })
try {
    foreach ($item in $prior) { Remove-Item -LiteralPath "Env:$($item.Name)" }
    foreach ($key in $settings.Keys) { Set-Item -LiteralPath "Env:$key" -Value $settings[$key] }
    & $exe @SpudArgs
    if ($LASTEXITCODE) { throw "Spud 結束碼 $LASTEXITCODE" }
} finally {
    foreach ($key in $settings.Keys) {
        Remove-Item -LiteralPath "Env:$key" -ErrorAction SilentlyContinue
    }
    foreach ($item in $prior) { Set-Item -LiteralPath "Env:$($item.Name)" -Value $item.Value }
}
