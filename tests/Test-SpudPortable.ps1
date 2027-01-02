#Requires -Version 5.1
# Validate a release artifact without inheriting any ROCm search path.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Archive,
    [ValidatePattern("^[0-9a-f]{40}$")][string]$ExpectedCommit,
    [switch]$Hardware
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$zip = Get-Item -LiteralPath $Archive
$expected = (Get-FileHash -Algorithm SHA256 -LiteralPath $zip.FullName).Hash.ToLowerInvariant()
if ((Get-Content -Raw -LiteralPath ($zip.FullName + '.sha256')).Trim() -cne "$expected  $($zip.Name)") {
    throw 'Checksum or archive filename mismatch.'
}
if ($zip.BaseName -notmatch '^Spud-v(\d+\.\d+\.\d+)-Windows-x64-gfx1201-Portable$') { throw 'Unexpected ZIP name.' }
$version = $Matches[1]
$root = Join-Path $PSScriptRoot '..\target\portable'
$test = (New-Item -ItemType Directory -Force -Path (Join-Path $root ("extracted package " + [Guid]::NewGuid().ToString('N')))).FullName
Add-Type -AssemblyName System.IO.Compression.FileSystem
[IO.Compression.ZipFile]::ExtractToDirectory($zip.FullName, $test)
$dir = Join-Path $test $zip.BaseName
if ((Get-FileHash -LiteralPath "$dir\LICENSE").Hash -ne (Get-FileHash -LiteralPath "$PSScriptRoot\..\LICENSE").Hash) {
    throw 'Portable Apache license differs from source.'
}
if ((Get-FileHash -LiteralPath "$dir\third_party\rust-dependencies.tsv").Hash -ne (Get-FileHash -LiteralPath "$PSScriptRoot\..\third_party\rust-dependencies.tsv").Hash) {
    throw 'Portable dependency index differs from source.'
}
$manifestPath = "$dir\manifest.json"
if ((Get-FileHash $manifestPath).Hash -ne (Get-FileHash ($zip.FullName+'.manifest.json')).Hash) { throw 'Manifest differs.' }
$manifest = Get-Content -Raw -LiteralPath $manifestPath | ConvertFrom-Json
if ($ExpectedCommit -and $manifest.commit -cne $ExpectedCommit) { throw 'Unexpected release commit.' }
if ($manifest.schema -ne 1 -or $manifest.commit -cnotmatch '^[a-f0-9]{40}$' -or $manifest.version -ne $version -or
    $manifest.target -ne 'x86_64-pc-windows-msvc' -or ($manifest.features -join ',') -ne 'spud/portable,spud/dflash-eval,spud-pack/portable') {
    throw 'Invalid release metadata.'
}
$payload = @(Get-ChildItem $dir -File -Force -Recurse | Where-Object FullName -ne $manifestPath |
    ForEach-Object { $_.FullName.Substring($dir.Length+1).Replace('\','/') })
if (Compare-Object $payload $manifest.files.path -CaseSensitive) { throw 'Payload differs from manifest.' }
foreach ($entry in $manifest.files) {
    $actual = Get-Item -LiteralPath (Join-Path $dir $entry.path)
    if ($actual.Length -ne $entry.bytes -or (Get-FileHash -LiteralPath $actual.FullName).Hash -ne $entry.sha256) {
        throw "Payload mismatch $($entry.path)"
    }
}
$allow = @('manifest.json','Spud-GUI.exe' ,'spud.exe','spud-pack.exe','START-HERE.txt','models.md','THIRD_PARTY.md','Check-GPU.cmd','Spud.cmd','third_party')
foreach ($file in 'LICENSE','NOTICE') {
    if (Test-Path -LiteralPath "$PSScriptRoot\..\$file" -PathType Leaf) { $allow += $file }
}
$diff = Compare-Object $allow @(Get-ChildItem -LiteralPath $dir -Force -Name)
if ($diff) { throw "Unexpected archive contents $diff" }
$notices = Join-Path $dir 'third_party'
if (!(Test-Path -LiteralPath "$notices\rust\dependencies.txt") -or
    !(Test-Path -LiteralPath "$notices\radiance\NOTICE")) { throw 'Missing notices.' }
$attribution = Get-Content -LiteralPath "$dir\THIRD_PARTY.md" -Raw
foreach ($match in [regex]::Matches($attribution,'\]\(([^)]+)\)')) {
    $url=$match.Groups[1].Value
    if ($url -match '^(https?://|#)') { continue }
    $url = ($url -split '#',2)[0]
    if ($url -match '(^[\\/]|:|\.\.)' -or !(Test-Path -LiteralPath (Join-Path $dir $url) -PathType Leaf)) {
        throw "Unresolved portable attribution link $url"
    }
}
if (!$attribution.Contains("tandem.cpp") -or !$attribution.Contains("Radiance")) { throw "Missing portable attribution" }
$expectedNotices = @('third_party\serving-dependencies.txt','third_party\vision-dependencies.txt','third_party\radiance\NOTICE','third_party\Qwen\NOTICE','third_party\Basalt\NOTICE')
foreach ($project in 'Basalt','BasinKV','Strata','llama.cpp','radiance','rocBLAS','rocPRIM','tandem.cpp') {
    $license = if ($project -eq 'rocPRIM') { 'LICENSE.md' } else { 'LICENSE' }
    $expectedNotices += "third_party\$project\$license"
}
foreach ($relative in ($expectedNotices + @($allow | Where-Object { $_ -in 'LICENSE','NOTICE' }))) {
    $source = Get-FileHash -LiteralPath "$PSScriptRoot\..\$relative"
    $packed = Get-FileHash -LiteralPath "$dir\$relative"
    if ($source.Hash -ne $packed.Hash) { throw "Notice changed in archive: $relative" }
}
foreach ($item in (Get-ChildItem -LiteralPath $notices -Recurse -File -Force)) {
    if ($item.FullName -ne "$notices\rust-dependencies.tsv" -and $item.Name -notmatch '^(LICENSE|NOTICE|THIRD_PARTY_LICENSES|COPYING)([._-].*)?$|^.+\.(txt|html)$') { throw "Unexpected file $item" }
}

$saved = @{}
foreach ($key in @('PATH','USERPROFILE','LOCALAPPDATA','APPDATA','VIRTUAL_ENV','ROCM_PATH','HIP_PATH','HIP_DEVICE_LIB_PATH')) {
    $saved[$key] = [Environment]::GetEnvironmentVariable($key, 'Process')
}
try {
    $env:PATH = [Environment]::SystemDirectory
    $env:USERPROFILE = $env:LOCALAPPDATA = $env:APPDATA = $test
    $env:VIRTUAL_ENV = $env:ROCM_PATH = $env:HIP_PATH = $env:HIP_DEVICE_LIB_PATH = $null
    foreach ($name in 'spud', 'spud-pack') {
        $info = & "$dir\$name.exe" --version
        if ($LASTEXITCODE -or $info -ne "$name $version") { throw "Version check failed for $name" }
    }
    if ([Reflection.AssemblyName]::GetAssemblyName("$dir\Spud-GUI.exe").Version.ToString(3) -ne $version) {
        throw 'GUI version mismatch.'
    }
    $help = & "$dir\Spud.cmd" --help
    if ($LASTEXITCODE -or !($help -match 'chat \[OPTIONS\]')) { throw 'Browser launcher failed.' }
    foreach ($action in 'serve','plan','optimize','chat') {
        $usage = & "$dir\spud.exe" $action --help
        if ($LASTEXITCODE -or !($usage -match '--dflash2')) { throw "Missing DFlash-2 support in $action." }
    }
    if ($Hardware) {
        $report = & "$dir\spud.exe" hardware --json | ConvertFrom-Json
        if ($LASTEXITCODE -or $report.hip_source -ne 'windows-driver' -or !$report.device_supported -or
            $report.live.runtime -lt $report.hip_build_version) { throw 'Portable driver check failed.' }
        Write-Host "GPU $($report.live.arch), driver $($report.live.display_driver), HIP $($report.live.runtime)"
    }
    Write-Output $dir
} finally {
    foreach ($key in $saved.Keys) { [Environment]::SetEnvironmentVariable($key, $saved[$key], 'Process') }
}
