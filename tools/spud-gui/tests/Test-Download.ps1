#Requires -Version 5.1
# Use memory streams only. Never launch a GUI or make a network request.
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$framework = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319'
$csc = Join-Path $framework 'csc.exe'
$gui = Split-Path $PSScriptRoot -Parent
$dir = New-Item -ItemType Directory -Force -Path (Join-Path $PSScriptRoot '..\..\..\target\gui-tests\download')
$exe = Join-Path $dir.FullName 'Spud Download Tests.exe'
$options = @('/nologo', '/langversion:5', '/codepage:65001', '/platform:x64', '/target:exe', '/optimize+',
    "/out:$exe", '/reference:System.Xaml.dll', '/reference:System.Windows.Forms.dll',
    "/reference:$framework\WPF\WindowsBase.dll", "/reference:$framework\WPF\PresentationCore.dll",
    "/reference:$framework\WPF\PresentationFramework.dll")
& $csc @options (Join-Path $gui 'Downloads.cs') (Join-Path $gui 'Strings.cs') (Join-Path $PSScriptRoot 'DownloadTests.cs')
if ($LASTEXITCODE -ne 0) { throw 'Download test compilation failed.' }
& $exe
if ($LASTEXITCODE -ne 0) { throw 'Download tests failed.' }
