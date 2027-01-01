#Requires -Version 5.1
# Test the real XAML and event handlers on a hidden dispatcher.
# Use a unique settings directory under target for the offline test.
param([switch]$Portable)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$framework = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319'
$gui = Split-Path $PSScriptRoot -Parent
$out = Join-Path $PSScriptRoot '..\..\..\target\gui-tests\desktop'
$dir = New-Item -ItemType Directory -Force -Path $out
$exe = Join-Path $dir.FullName 'Smoke.exe'
$src = (Get-ChildItem -LiteralPath $gui -File -Filter '*.cs').FullName
$options = @('/nologo', '/langversion:5', '/codepage:65001', '/platform:x64', '/target:exe', '/optimize+',
    '/main:SpudGui.Smoke', "/out:$exe", "/resource:$gui\Main.xaml,Main.xaml",
    '/reference:System.Security.dll','/reference:System.Xaml.dll', "/win32icon:$gui\Spud.ico", '/reference:System.Drawing.dll', '/reference:System.Windows.Forms.dll', '/reference:System.Web.Extensions.dll',
    '/reference:System.Net.Http.dll', "/reference:$framework\WPF\WindowsBase.dll",
    "/reference:$framework\WPF\PresentationCore.dll", "/reference:$framework\WPF\PresentationFramework.dll")
if ($Portable) { $options += '/define:SPUD_PORTABLE' }
& (Join-Path $framework 'csc.exe') @options @src (Join-Path $PSScriptRoot 'Smoke.cs')
if ($LASTEXITCODE -ne 0) { throw 'Desktop smoke test compilation failed.' }
& $exe
if ($LASTEXITCODE -ne 0) { throw 'Desktop smoke tests failed.' }
