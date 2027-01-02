#Requires -Version 5.1
# Build the Windows desktop frontend independently of the Rust workspace.
[CmdletBinding()]
param(
    [string]$OutputDirectory = (Join-Path $PSScriptRoot '..\target\gui'),
    [string]$EngineDirectory,
    [switch]$BuildEngine,
    [switch]$Portable
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$source = Join-Path $root 'tools\spud-gui'
$framework = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319'
$csc = Join-Path $framework 'csc.exe'
if (!(Test-Path -LiteralPath $csc)) { throw 'Install .NET Framework 4.8 on Windows x64.' }
if ($Portable -and !$EngineDirectory) { throw 'Use Build-SpudPortable.ps1 to prepare the portable engine.' }
if ($BuildEngine) {
    if ($EngineDirectory) { throw 'Specify either -BuildEngine or -EngineDirectory.' }
    $target = Join-Path $root 'target\desktop-engine'
    & cargo build --locked --release --manifest-path (Join-Path $root 'Cargo.toml') --target-dir $target -p spud -p spud-pack --features spud/hip,spud/dflash-eval
    if ($LASTEXITCODE) { throw 'Spud engine build failed.' }
    $EngineDirectory = Join-Path $target 'release'
}
$out = (New-Item -ItemType Directory -Force -Path $OutputDirectory).FullName
$exe = Join-Path $out 'Spud-GUI.exe'
$sources = @(Get-ChildItem -LiteralPath $source -File -Filter '*.cs' | Sort-Object Name | ForEach-Object { $_.FullName })
$flags = @('/nologo','/langversion:5','/codepage:65001','/platform:x64','/target:winexe','/optimize+',
    "/out:$exe","/win32manifest:$source\app.manifest","/resource:$source\Main.xaml,Main.xaml",'/reference:System.Security.dll','/reference:System.Xaml.dll',
    "/win32icon:$source\Spud.ico", '/reference:System.Drawing.dll', '/reference:System.Windows.Forms.dll','/reference:System.Web.Extensions.dll',
    "/reference:$framework\WPF\WindowsBase.dll","/reference:$framework\WPF\PresentationCore.dll",
    "/reference:$framework\WPF\PresentationFramework.dll")
if ($Portable) { $flags += '/define:SPUD_PORTABLE' }
& $csc @flags @sources
if ($LASTEXITCODE) { throw 'Spud desktop build failed.' }
$assemblyVersion = [Reflection.AssemblyName]::GetAssemblyName($exe).Version.ToString(3)
if ($EngineDirectory) {
    $files = @('spud.exe','spud-pack.exe') | ForEach-Object { Get-Item -LiteralPath (Join-Path $EngineDirectory $_) }
    foreach ($file in $files) {
        if ($Portable) {
            $version = & $file.FullName --version
            if ($LASTEXITCODE -or $version -ne "$($file.BaseName) $assemblyVersion") { throw "Wrong portable version for $($file.Name)" }
        }
        if ($file.DirectoryName -ne $out) { Copy-Item -LiteralPath $file.FullName -Destination $out }
    }
}
foreach ($name in @('spud.exe','spud-pack.exe')) {
    if (!(Test-Path -LiteralPath (Join-Path $out $name))) { Write-Warning "Place $name beside Spud-GUI.exe before use." }
}
Write-Output $exe
