# Build an isolated development binary. Leave the normal Cargo workspace untouched.
param([Parameter(Mandatory)][string]$WiringPatch)
$ErrorActionPreference = 'Stop'
$WiringPatch = (Resolve-Path -LiteralPath $WiringPatch).Path
Push-Location (Resolve-Path "$PSScriptRoot/../..").Path
try {
    $id = [Guid]::NewGuid().ToString("N")
    $copy = "target/basinkv-$id"
    $null = New-Item -ItemType Directory -Path $copy
    Copy-Item -Path Cargo.toml,Cargo.lock,build,crates,tools,third_party -Destination $copy -Recurse
    Copy-Item -LiteralPath "$PSScriptRoot/basin.hip" -Destination "$copy/crates/spud"
    Copy-Item -LiteralPath "$PSScriptRoot/basin.rs" -Destination "$copy/crates/spud/src/resident"
    git apply --ignore-space-change --no-index --directory="$copy" -- "$WiringPatch"
    if ($LASTEXITCODE) { throw 'BasinKV adapter no longer matches the resident sources' }
    Push-Location $copy
    try {
        cargo build --release --locked --offline -p spud --features hip
        if ($LASTEXITCODE) { throw 'Probe build failed' }
        cargo test --release --locked --offline -p spud --features hip device_basin_pages -- --ignored --nocapture | Out-Host
        if ($LASTEXITCODE) { throw 'BasinKV page fixture failed' }
        (Resolve-Path target/release/spud.exe).Path
    } finally {
        Pop-Location
    }
} finally {
    Pop-Location
}
