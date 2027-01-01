#Requires -Version 5.1

<#
.SYNOPSIS
    Check the Rust toolchain and run Spud's gfx1201 probe using the selected ROCm SDK.
.PARAMETER MeasureFile
    Also measure bandwidth and read-only, unbuffered storage latency using this
    local file. Return the resulting measurements as a PowerShell object.
#>
[CmdletBinding(DefaultParameterSetName = 'Run')]
param(
    [string]$Venv = $(if ($env:VIRTUAL_ENV) { $env:VIRTUAL_ENV } else { Join-Path $HOME '.venv-rocm' }),
    [Parameter(ParameterSetName = 'Build')][switch]$BuildOnly,
    [Parameter(Mandatory, ParameterSetName = 'Measure')][string]$MeasureFile
)

$ErrorActionPreference = 'Stop'
$sdk = if ($env:ROCM_PATH -and -not $PSBoundParameters.ContainsKey('Venv')) {
    $env:ROCM_PATH
} else {
    Join-Path $Venv 'Lib\site-packages\_rocm_sdk_devel'
}
if (-not (Test-Path -LiteralPath "$sdk\.info\version" -PathType Leaf)) {
    throw "No ROCm developer SDK at $sdk. Set ROCM_PATH or specify -Venv."
}
$sdk = (Resolve-Path -LiteralPath $sdk).ProviderPath
if ($MeasureFile) { $MeasureFile = (Resolve-Path -LiteralPath $MeasureFile).ProviderPath }

function Invoke-SpudCargoCheck {
    & cargo @args
    if ($LASTEXITCODE -ne 0) { throw "cargo $args failed ($LASTEXITCODE)." }
}

$saved = @{}
foreach ($name in 'ROCM_PATH', 'HIP_PATH', 'HIP_DEVICE_LIB_PATH', 'PATH') {
    $saved[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
}
Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
    $env:ROCM_PATH = $sdk
    $env:HIP_PATH = $env:ROCM_PATH
    $env:HIP_DEVICE_LIB_PATH = "$env:ROCM_PATH\lib\llvm\amdgcn\bitcode"
    $env:PATH = "$env:ROCM_PATH\bin;$env:ROCM_PATH\lib\llvm\bin;$env:PATH"
    $version = (Get-Content -LiteralPath "$sdk\.info\version" -Raw).Trim()
    Write-Host "ROCm $version in $sdk"
    $rust = & rustc -V
    $compiler = "$sdk\lib\llvm\bin\clang++.exe"
    $clang = & $compiler --version
    Write-Host $rust
    $clang | Out-Host
    Invoke-SpudCargoCheck fmt --all --check
    Invoke-SpudCargoCheck clippy --offline --locked --workspace --all-features --all-targets '--' -D warnings
    Invoke-SpudCargoCheck test --offline --locked --workspace --all-features | Out-Host
    Invoke-SpudCargoCheck build --offline --locked --release -p spud --features hip
    if ($BuildOnly) {
        Invoke-SpudCargoCheck build --offline --locked --release -p spud-hip-smoke
    } elseif ($MeasureFile) {
        $lines = Invoke-SpudCargoCheck run --offline --locked --release -p spud-hip-smoke '--' --measure $MeasureFile
        $report = ($lines -join [Environment]::NewLine) | ConvertFrom-Json
        $report | Add-Member -NotePropertyMembers @{
            rocm = $version
            rustc = $rust
            clang = $clang[0]
            clang_sha256 = (Get-FileHash -LiteralPath $compiler -Algorithm SHA256).Hash.ToLowerInvariant()
            hip_dll_sha256 = (Get-FileHash -LiteralPath "$sdk\bin\amdhip64_7.dll" -Algorithm SHA256).Hash.ToLowerInvariant()
        }
        $report
    } else {
        Invoke-SpudCargoCheck run --offline --locked --release -p spud-hip-smoke
        Invoke-SpudCargoCheck test --offline --locked --release -p spud --features hip device_ '--' --ignored --test-threads=1 | Out-Host
    }
} finally {
    Pop-Location
    foreach ($name in $saved.Keys) {
        [Environment]::SetEnvironmentVariable($name, $saved[$name], 'Process')
    }
}
