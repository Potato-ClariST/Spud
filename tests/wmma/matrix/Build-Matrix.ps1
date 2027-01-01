param(
    [Parameter(Mandatory)][string]$Out,
    [Parameter(Mandatory)][ValidatePattern('^[A-Za-z0-9]+$')][string]$Tag,
    [switch]$Control
)
$ErrorActionPreference = 'Stop'
if (!$env:ROCM_PATH -or !$env:HIP_DEVICE_LIB_PATH) {throw 'Load the ROCm environment'}
if (!(Test-Path 'crates/spud/Cargo.toml')) {throw 'Run from the repository root'}
if (!(Test-Path -LiteralPath $Out)) { $null = New-Item -ItemType Directory -Path $Out }
$features = if ($Control) {'wmma-trial,dflash-eval'} else {'matrix-trial,dflash-eval'}
$llvm = "$env:ROCM_PATH/lib/llvm/bin"
foreach ($mode in @('cli','probe')) {
    if ($mode -eq 'probe' -and $Control) {continue}
    $base = "$mode$Tag"
    $obj = "$Out/objects-$base"
    if ((Test-Path "$Out/$base.exe") -or (Test-Path $obj)) {throw "Use a new tag for $base"}
    [string[]]$build = if ($mode -eq 'probe') {@('test','--no-run')} else {@('build')}
    Get-Date -Format o
    & cargo @build --release --locked --offline -p spud --bin spud --features $features --message-format=json > "$Out/$base.jsonl" 2> "$Out/$base.log"
    $rc = $LASTEXITCODE
    $items = Get-Content "$Out/$base.jsonl" | ForEach-Object { $_ | ConvertFrom-Json }
    if ($rc) {
        Get-Content "$Out/$base.log" -Tail 20
        $items | Where-Object {$_.reason -eq 'compiler-message'} | ForEach-Object {$_.message.rendered}
        throw "Build failed for $base"
    }
    $exe = ($items | Where-Object {$_.executable -and $_.target.name -eq 'spud'} | Select-Object -Last 1).executable
    $dir = ($items | Where-Object {$_.reason -eq 'build-script-executed' -and (Test-Path "$($_.out_dir)/kernels.hsaco")} | Select-Object -Last 1).out_dir
    if (!$dir -or !$exe) {throw 'Missing device object or executable'}
    $null = New-Item -ItemType Directory -Path $obj
    Copy-Item -LiteralPath $exe -Destination "$Out/$base.exe"
    Copy-Item "$dir/*.hsaco","$dir/kernels.rs" -Destination $obj
    Get-FileHash "$Out/$base.exe","$obj/*.hsaco"
    Get-Date -Format o
    if ($mode -ne 'cli') {continue}
    foreach ($unit in @('kernels','quants')) {
        & "$llvm/llvm-objdump.exe" --mcpu=gfx1201 -d "$obj/$unit.hsaco" > "$obj/$unit.isa"
        if ($LASTEXITCODE) {throw 'objdump'}
        & "$llvm/llvm-readobj.exe" --notes "$obj/$unit.hsaco" > "$obj/$unit.notes"
        if ($LASTEXITCODE) {throw 'readobj'}
    }
}
