# Work only on a new, ignored copy. The resulting executable is always opt-in.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Root,
    [ValidateSet('intpref','sharedpref','overlap','iqfix','direct')][string]$Lab = 'overlap',
    [ValidateRange(1,32)][int]$Jobs = 3
)
$ErrorActionPreference = 'Stop'
if (!$env:ROCM_PATH -or !$env:HIP_DEVICE_LIB_PATH) { throw 'Load the ROCm shell first' }
if (!(Test-Path -LiteralPath 'tests/wmma/isolated_prefill.py')) { throw 'Run from the Spud repository root' }
$dest = Join-Path $Root $Lab
$source = "target/lab-$Lab"
$build = if ($Lab -eq 'iqfix') { 'target/wmma-iqfix' } else { "target/$Lab" }
foreach ($path in $dest,$source,$build) {
    if (Test-Path -LiteralPath $path) { throw "Keep $path intact. Choose a clean worktree for a fresh rebuild." }
}
$script = @{ intpref='isolated_prefill'; sharedpref='shared_prefill'; overlap='overlap_prefill'; iqfix='iqfix'; direct='stage_direct' }[$Lab]
New-Item -ItemType Directory -Path $dest | Out-Null
Get-Date -Format o | Set-Content "$dest/start.txt"
python "tests/wmma/$script.py" $source
if ($LASTEXITCODE) { throw 'Check source staging' }
$flags = @('--offline','--locked','--release','-j',"$Jobs",'--manifest-path',"$source/Cargo.toml",
           '-p','spud','--bin','spud','--features','dflash-eval,wmma-trial','--target-dir',$build)
$flags | ConvertTo-Json | Set-Content "$dest/flags.json"
cargo build @flags *> "$dest/build.log"
if ($LASTEXITCODE) { throw "Review $dest/build.log" }
Copy-Item -LiteralPath "$build/release/spud.exe" -Destination "$dest/spud-prefill.exe"
Get-FileHash -LiteralPath "$dest/spud-prefill.exe","$source/experiment.patch","$source/crates/spud/prefill_trial.hpp",
    "$source/experiment-sha.json" | Export-Csv "$dest/binary.csv"
Get-Date -Format o | Set-Content "$dest/cli-ready.txt"
$linked = Join-Path $dest 'linked'
New-Item -ItemType Directory -Path $linked | Out-Null
$llvm = "$env:ROCM_PATH/lib/llvm/bin"
$objects = @(Get-ChildItem "$build/release/build/spud" -Recurse -Filter quants.hsaco)
if ($objects.Count -ne 1) { throw 'Check the compiled device modules' }
foreach ($kind in 'kernels','quants') {
    $file = Join-Path $objects[0].Directory.FullName "$kind.hsaco"
    Copy-Item -LiteralPath $file -Destination $linked
    & "$llvm/llvm-readobj.exe" --notes $file > "$linked/$kind.notes"
    if ($LASTEXITCODE) { throw 'Review metadata' }
    & "$llvm/llvm-objdump.exe" --mcpu=gfx1201 -d $file > "$linked/$kind.isa"
    if ($LASTEXITCODE) { throw 'Review ISA' }
}
foreach ($suffix in 'co','notes','isa') {
    $file = Join-Path $Root "L0-group-cost/group_cost.$suffix"
    if (Test-Path -LiteralPath $file) { Copy-Item -LiteralPath $file -Destination $linked }
}
$moduleHashes = Get-ChildItem $linked -File | Get-FileHash
$moduleHashes | Export-Csv "$linked/modules.csv"
Get-FileHash "$dest/spud-prefill.exe"
