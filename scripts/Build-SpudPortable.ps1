#Requires -Version 5.1
# Run from a Windows x64 MSVC + ROCm developer shell. End users need only the driver.
[CmdletBinding()]
param([switch]$Offline, [switch]$Installer)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$target = Join-Path $root 'target\portable'
$stage = Join-Path $target ('stage-' + [Guid]::NewGuid().ToString('N'))
$oldFlags = $env:CARGO_ENCODED_RUSTFLAGS
$oldTarget = $env:CARGO_TARGET_DIR
$utf8 = [Text.UTF8Encoding]::new($false)
Push-Location -LiteralPath $root
try {
    function Get-ReleaseRevision {
        $id = git rev-parse --verify HEAD
        if ($LASTEXITCODE -or $id -notmatch '^[0-9a-f]{40}$') { throw 'Missing Git revision.' }
        $dirty = git status --porcelain --untracked-files=all
        if ($LASTEXITCODE -or $dirty) { throw 'Release packaging requires a clean worktree.' }
        return $id
    }
    $revision = Get-ReleaseRevision
    & python scripts/rust_notices.py --check
    if ($LASTEXITCODE) { throw 'Update third_party/rust-dependencies.tsv before packaging.' }
    $env:CARGO_TARGET_DIR = $target
    $triple = 'x86_64-pc-windows-msvc'
    $flags = @('-Ctarget-feature=+crt-static', "--remap-path-prefix=$HOME=/user", "--remap-path-prefix=$root=/spud")
    if ($env:CARGO_HOME) { $flags += "--remap-path-prefix=$env:CARGO_HOME=/cargo" }
    if ($env:RUSTUP_HOME) { $flags += "--remap-path-prefix=$env:RUSTUP_HOME=/rustup" }
    $env:CARGO_ENCODED_RUSTFLAGS = $flags -join [char]31
    $options = @('--locked', '--features', 'spud/portable,spud/dflash-eval,spud-pack/portable')
    if ($Offline) { $options += '--offline' }
    & cargo build --release --target $triple -p spud -p spud-pack @options
    if ($LASTEXITCODE) { throw 'Portable native build failed.' }
    $native = Join-Path $target "$triple\release"
    $cli = Join-Path $native 'spud.exe'
    $version = (& $cli --version) -replace '^spud ', ''
    if ($LASTEXITCODE -or $version -notmatch '^\d+\.\d+\.\d+$') { throw 'Invalid Spud version.' }
    $name = "Spud-v$version-Windows-x64-gfx1201-Portable"
    $bundle = Join-Path $stage $name
    $null = & "$PSScriptRoot\Build-SpudGui.ps1" -OutputDirectory $bundle -EngineDirectory $native -Portable
    if ((& "$bundle\spud-pack.exe" --version) -ne "spud-pack $version" -or
        [Reflection.AssemblyName]::GetAssemblyName("$bundle\Spud-GUI.exe").Version.ToString(3) -ne $version) {
        throw 'Mismatched converter or GUI version.'
    }

    # Verify the static CRT and reject unexpected native runtime dependencies.
    $inspect = Join-Path $env:ROCM_PATH 'lib\llvm\bin\llvm-objdump.exe'
    $readobj = Join-Path $env:ROCM_PATH 'lib\llvm\bin\llvm-readobj.exe'
    foreach ($file in @('spud.exe','spud-pack.exe','Spud-GUI.exe')) {
        $headers = & $inspect -p "$bundle\$file"
        if ($LASTEXITCODE) { throw "Cannot inspect $file" }
        # Read both PE import directories. Only the inference executable
        # may delay-load the HIP runtime from System32.
        $records = & $readobj --coff-imports "$bundle\$file"
        if ($LASTEXITCODE) { throw "Cannot inspect PE imports of $file" }
        $imports = @()
        $delayed = @()
        $kind = ''
        foreach ($line in $records) {
            if ($line -match '^(Import|DelayImport) \{$') {
                if ($kind) { throw "Missing DLL name in $file" }
                $kind = $Matches[1]
            } elseif ($kind -and $line -match '^\s+Name:\s*(.+?)\s*$') {
                if ($kind -eq 'DelayImport') { $delayed += $Matches[1] }
                else { $imports += $Matches[1] }
                $kind = ''
            }
        }
        # A pure managed PE can have a CLR entry point and no native imports.
        $hasImports = [bool]($headers -match 'Entry 1\s+[0-9a-f]*[1-9a-f][0-9a-f]*\s+\S+\s+Import Directory')
        if ($kind -or $hasImports -ne ($imports.Count -gt 0) -or
            ($file -ne 'Spud-GUI.exe' -and !$hasImports)) { throw "Incomplete import list for $file" }
        $hasDelay = [bool]($headers -match 'Entry d\s+[0-9a-f]*[1-9a-f][0-9a-f]*\s+\S+\s+Delay Import Directory')
        if ($hasDelay -ne ($delayed.Count -gt 0)) { throw "Incomplete delay-import list for $file" }
        if ($file -eq 'spud.exe') {
            if ($delayed.Count -ne 1 -or $delayed[0] -ne 'amdhip64_7.dll') {
                throw "Unexpected delay imports in $file ($delayed)"
            }
        } elseif ($delayed.Count) { throw "Unexpected delay imports in $file ($delayed)" }
        $managed = $file -eq 'Spud-GUI.exe'
        if ($managed) {
            if (!($headers -match 'Subsystem\s+00000002') -or
                !($headers -match 'Entry e\s+[0-9A-Fa-f]*[1-9A-Fa-f][0-9A-Fa-f]*\s+[0-9A-Fa-f]+\s+CLR Runtime Header')) {
                throw 'Expected a managed Windows GUI executable'
            }
        }
        foreach ($dll in $imports) {
            if ($managed) {
                if ($dll -ne 'mscoree.dll') { throw "Unexpected GUI import ($dll)" }
                continue
            }
            # The HTTPS client's ring/getrandom dependency uses Windows system RNG APIs.
            if ($file -eq 'spud.exe' -and $dll -in 'bcrypt.dll','advapi32.dll') { continue }
            if ($dll -notmatch '^(kernel32|ntdll|bcryptprimitives|dxgi|shell32|comdlg32|ws2_32|api-ms-win-[a-z0-9-]+)\.dll$') {
                throw "Unexpected import in $file ($dll)"
            }
        }
        $bytes = [IO.File]::ReadAllBytes("$bundle\$file")
        $strings = [Text.Encoding]::ASCII.GetString($bytes)
        $strings += [Text.Encoding]::Unicode.GetString($bytes)
        $strings += [Text.Encoding]::Unicode.GetString($bytes,1,$bytes.Length-1)
        foreach ($local in @($HOME, $root)) {
            if ($strings.IndexOf($local, [StringComparison]::OrdinalIgnoreCase) -ge 0) {
                throw "Local build paths present in $file"
            }
        }
    }
    foreach ($file in @('Spud.cmd','Check-GPU.cmd','START-HERE.txt')) {
        Copy-Item -LiteralPath "$PSScriptRoot\portable\$file" -Destination $bundle
    }
    Copy-Item -LiteralPath 'docs\models.md' -Destination $bundle
    $qwen = New-Item -ItemType Directory -Force -Path "$bundle\third_party\Qwen"
    Copy-Item -LiteralPath 'third_party\Qwen\NOTICE' -Destination $qwen.FullName
    foreach ($project in @('Basalt','BasinKV','Strata','llama.cpp','radiance','rocBLAS','rocPRIM','tandem.cpp')) {
        $sub = "third_party\$project"
        $dest = New-Item -ItemType Directory -Force -Path "$bundle\$sub"
        Get-ChildItem -LiteralPath $sub -File | Where-Object Name -Match '^(LICENSE|NOTICE|THIRD_PARTY_LICENSES|COPYING)' |
            Copy-Item -Destination $dest.FullName
        if (!(Get-ChildItem -LiteralPath $dest.FullName -Filter 'LICENSE*')) { throw "Missing license for $project" }
    }

    foreach ($file in 'serving-dependencies.txt','vision-dependencies.txt','rust-dependencies.tsv') {
        Copy-Item -LiteralPath "third_party\$file" -Destination "$bundle\third_party"
    }
    Copy-Item -LiteralPath 'LICENSE' -Destination $bundle -ErrorAction Stop
    foreach ($file in 'NOTICE') {
        if (Test-Path -LiteralPath $file -PathType Leaf) {
            Copy-Item -LiteralPath $file -Destination $bundle
        }
    }

    # Keep all attribution text. Source paths become plain references,
    # while bundled licences and upstream URLs remain navigable links.
    $attribution = [IO.File]::ReadAllText((Join-Path $root 'THIRD_PARTY.md'))
    $portableText = [regex]::Replace($attribution,'\[([^\]]+)\]\(([^)]+)\)',{
        param($match)
        $link = $match.Groups[2].Value
        if ($link -match '^(https?://|#)') { return $match.Value }
        $link = ($link -split '#',2)[0]
        if ($link -notmatch '(^[\\/]|:|\.\.)' -and (Test-Path -LiteralPath (Join-Path $bundle $link) -PathType Leaf)) {
            return '[' + $match.Groups[1].Value + '](' + $link + ')'
        }
        return $match.Groups[1].Value + ' (' + $link + ')'
    })
    [IO.File]::WriteAllText("$bundle\THIRD_PARTY.md",$portableText,$utf8)

    $doc = Join-Path (& rustc --print sysroot) 'share\doc\rust'
    $rust = New-Item -ItemType Directory -Path "$bundle\third_party\rust"
    Copy-Item -LiteralPath "$doc\COPYRIGHT-library.html" -Destination $rust.FullName
    Copy-Item -LiteralPath "$doc\licenses" -Recurse -Destination $rust.FullName
    $metadata = & cargo metadata --format-version 1 --filter-platform $triple @options
    if ($LASTEXITCODE) { throw 'Could not identify locked Rust dependencies.' }
    $packages = ($metadata | ConvertFrom-Json).packages
    $licenses = [Text.StringBuilder]::new()
    foreach ($package in ($packages | Where-Object source | Sort-Object name,version)) {
        $dir = Split-Path -Parent $package.manifest_path
        $files = @(Get-ChildItem -LiteralPath $dir -File | Where-Object Name -Match '^(LICENSE|COPYING|NOTICE|UNLICENSE|THIRD_PARTY_LICENSES)' | Sort-Object Name)
        if (!$files.Count) { throw "Missing notices for $($package.name)" }
        [void]$licenses.AppendLine("=== $($package.name) $($package.version) ($($package.license)) ===")
        foreach ($file in $files) {
            [void]$licenses.AppendLine($file.Name).AppendLine([IO.File]::ReadAllText($file.FullName))
        }
    }
    [IO.File]::WriteAllText("$bundle\third_party\rust\dependencies.txt", $licenses.ToString(), $utf8)

    if ((Get-ReleaseRevision) -ne $revision) { throw 'Source changed during build.' }
    $manifest = [ordered]@{
        schema = 1
        version = $version
        commit = $revision
        target = $triple
        features = $options[2].Split(',')
        rustc = (& rustc --version)
        runtime = 'Windows driver / System32 / amdhip64_7.dll'
        files = @(foreach ($item in (Get-ChildItem $bundle -Recurse -File | Sort-Object FullName)) {
            [ordered]@{
                path = $item.FullName.Substring($bundle.Length+1).Replace('\','/')
                bytes = $item.Length
                sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $item.FullName).Hash.ToLowerInvariant()
            }
        })
    }
    [IO.File]::WriteAllText("$bundle\manifest.json",($manifest | ConvertTo-Json -Depth 5),$utf8)
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $zip = Join-Path $stage "$name.zip"
    [IO.Compression.ZipFile]::CreateFromDirectory($bundle, $zip, [IO.Compression.CompressionLevel]::Optimal, $true)
    $digest = (Get-FileHash -Algorithm SHA256 -LiteralPath $zip).Hash.ToLowerInvariant()
    [IO.File]::WriteAllText("$zip.sha256", "$digest  $name.zip" + [Environment]::NewLine, $utf8)
    Copy-Item -LiteralPath "$bundle\manifest.json" -Destination "$zip.manifest.json"
    Write-Output $zip
    if ($Installer) {
        & python -B "$PSScriptRoot\build_installer.py" $bundle
        if ($LASTEXITCODE) { throw 'Windows MSI packaging failed.' }
    }
} finally {
    $env:CARGO_TARGET_DIR = $oldTarget
    $env:CARGO_ENCODED_RUSTFLAGS = $oldFlags
    Pop-Location
}
