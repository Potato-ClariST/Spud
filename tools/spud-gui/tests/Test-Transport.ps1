#Requires -Version 5.1
# Build only the transport and plan adapters. No WPF, ROCm, model, or external service.
param([switch]$Portable)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$csc = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
$gui = Split-Path $PSScriptRoot -Parent
$out = Join-Path $PSScriptRoot '..\..\..\target\gui-tests\transport'
$dir = New-Item -ItemType Directory -Force -Path $out
$exe = Join-Path $dir.FullName 'Spud Transport Tests.exe'
$extra = @()
if ($Portable) { $extra += '/define:SPUD_PORTABLE' }
& $csc @extra /nologo /langversion:5 /codepage:65001 /platform:x64 /target:exe /optimize+ `
    /reference:System.Net.Http.dll /reference:System.Web.Extensions.dll "/out:$exe" `
    (Join-Path $gui 'Worker.cs') (Join-Path $gui 'Plan.cs') `
    (Join-Path $gui 'Strings.cs') (Join-Path $PSScriptRoot 'TransportTests.cs')
if ($LASTEXITCODE -ne 0) { throw 'Transport test compilation failed.' }
& $exe
if ($LASTEXITCODE -ne 0) { throw 'GUI transport checks failed.' }
