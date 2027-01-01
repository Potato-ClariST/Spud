#Requires -Version 7.0
# Cost and inspect a release MSI without installing it or changing the user profile.
[CmdletBinding()]
param([Parameter(Mandatory)][string]$Package,
    [ValidatePattern("^[0-9a-f]{40}$")][string]$ExpectedCommit)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$msi = Get-Item -LiteralPath $Package
$hash = (Get-FileHash -LiteralPath $msi.FullName).Hash.ToLowerInvariant()
if ((Get-Content -LiteralPath "$($msi.FullName).sha256" -Raw).Trim() -cne "$hash  $($msi.Name)") {
    throw 'MSI checksum mismatch.'
}
$installer = New-Object -ComObject WindowsInstaller.Installer
$installer.UILevel = 2
$session = $installer.OpenPackage($msi.FullName, 1)
foreach ($action in 'FindRelatedProducts','LaunchConditions','CostInitialize','FileCost','CostFinalize') {
    if ($session.DoAction($action) -ne 1) { throw "Windows Installer failed at $action." }
}
$install = $session.TargetPath('INSTALLDIR')
$local = $session.TargetPath('LocalAppDataFolder')
if ($session.Property('ALLUSERS') -or $install -ne (Join-Path $local 'Programs\Spud\') -or
    $session.FeatureRequestState('Spud') -ne 3) { throw 'Expected a local per-user installation.' }

$db = $installer.OpenDatabase($msi.FullName, 0)
$query = $db.OpenView('SELECT `Target`, `Directory_`, `WkDir` FROM `Shortcut`')
$null = $query.Execute()
$link = $query.Fetch()
$format = $installer.CreateRecord(1)
$format.StringData(0) = $link.StringData(1)
if ($link.StringData(2) -ne 'ProgramMenuFolder' -or $link.StringData(3) -ne 'INSTALLDIR' -or
    $session.FormatRecord($format) -ne (Join-Path $install 'Spud-GUI.exe')) { throw 'Invalid Start shortcut.' }
$null = $query.Close()

# Expand the embedded CAB and resolve the Windows Installer file IDs to their
# long destination paths, then compare every byte with the paired ZIP manifest.
$dir = (New-Item -ItemType Directory -Path "$PSScriptRoot\..\target\portable\msi test $([guid]::NewGuid())").FullName
$query = $db.OpenView('SELECT `Data` FROM `_Streams` WHERE `Name` = ''Spud.cab''')
$null = $query.Execute()
$row = $query.Fetch()
$size = $row.DataSize(1)
$file = [IO.File]::Create("$dir\Spud.cab")
try {
    while ($file.Position -lt $size) {
        # ReadStream format 1 maps each byte to one character.
        $text = $row.ReadStream(1, [Math]::Min(131072, $size-$file.Position), 1)
        if (!$text.Length) { throw 'Incomplete cabinet.' }
        $bytes = [Text.Encoding]::GetEncoding(28591).GetBytes($text)
        $file.Write($bytes, 0, $bytes.Length)
    }
} finally { $file.Dispose(); $null = $query.Close() }
& expand.exe -F:* "$dir\Spud.cab" $dir | Out-Null
if ($LASTEXITCODE) { throw 'MSI cabinet extraction failed.' }

$manifest = Join-Path $msi.DirectoryName "$($msi.BaseName)-Portable.zip.manifest.json"
if ($ExpectedCommit -and (Get-Content -LiteralPath $manifest -Raw | ConvertFrom-Json).commit -cne $ExpectedCommit) {
    throw 'Unexpected release commit.'
}
$expected = @{ 'manifest.json' = (Get-FileHash -LiteralPath $manifest).Hash }
foreach ($item in (Get-Content $manifest -Raw | ConvertFrom-Json).files) { $expected[$item.path] = $item.sha256 }
$query = $db.OpenView('SELECT `File` FROM `File`')
$null = $query.Execute()
while ($row = $query.Fetch()) {
    $id = $row.StringData(1)
    $format.StringData(0) = "[#$id]"
    $path = $session.FormatRecord($format)
    if (!$path.StartsWith($install)) { throw "File outside install folder: $path" }
    $relative = $path.Substring($install.Length).Replace('\','/')
    $source = Join-Path $dir $id
    if ($expected[$relative] -ne (Get-FileHash -LiteralPath $source).Hash) { throw "Unexpected MSI file $relative" }
    $expected.Remove($relative)
    $dest = Join-Path "$dir\Spud" $relative
    $null = New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dest)
    Copy-Item -LiteralPath $source -Destination $dest
}
$null = $query.Close()
if ($expected.Count) { throw "Missing MSI files: $($expected.Keys)" }
Write-Output "$dir\Spud"
