param([Parameter(Mandatory)][string]$Root, [Parameter(Mandatory)][string]$Recipe,
    [Parameter(Mandatory)][ValidatePattern('^s[0-9a-z]+$')][string]$Tag)
$ErrorActionPreference = 'Stop'
if (!$env:ROCM_PATH -or !$env:HIP_DEVICE_LIB_PATH) { throw 'Load the ROCm shell first' }
$out = "$Root/shared/$Tag"
$src = "target/lab-shared-$Tag"
$build = 'target/wmma-shared'
foreach ($path in $src,$out) { if (Test-Path -LiteralPath $path) { throw "Already present $path" } }
$null=New-Item -ItemType Directory -Path $out
Get-Date -Format o | Set-Content "$out/start.txt"
Copy-Item -LiteralPath $Recipe -Destination "$out/recipe.json"
python -B "$PSScriptRoot/stage_shared.py" $Root $Tag
if ($LASTEXITCODE) { throw 'Review staged source' }
$flags=@('--offline','--locked','--release','-j','4','--manifest-path',"$src/Cargo.toml",
        '-p','spud','--bin','spud','--features','dflash-eval,wmma-trial','--target-dir',$build)
$flags | ConvertTo-Json | Set-Content "$out/flags.json"
cargo build @flags *> "$out/build.log"
if ($LASTEXITCODE) { Get-Content "$out/build.log" -Tail 20; throw 'Check build log' }
Copy-Item -LiteralPath "$build/release/spud.exe" -Destination "$out/spud-shared.exe"
$objects = @(Get-ChildItem "$build/release/build/spud" -Recurse -Filter shared0.hsaco |
    Where-Object { (Get-FileHash $_.FullName).Hash -eq (Get-FileHash "$src/crates/spud/src/resident/gpu/shared/shared0.hsaco").Hash } |
    Sort-Object LastWriteTimeUtc -Descending)
if (!$objects.Count) {throw 'No matching compiled images'}
$dir = $objects[0].Directory.FullName
$null=New-Item -ItemType Directory -Path "$out/linked"
$names = @('kernels','quants','pipeline','vision','gqa16','mmq','routed','hcdown')
$names += (Get-ChildItem "$src/crates/spud/src/resident/gpu/shared" -Filter '*.hsaco').BaseName
foreach ($unit in $names) {Copy-Item -LiteralPath "$dir/$unit.hsaco" -Destination "$out/linked"}
Get-ChildItem "$out/linked" -File | Get-FileHash | Export-Csv "$out/modules.csv"
python -B "$PSScriptRoot/stage_shared.py" $Root $Tag --check
if ($LASTEXITCODE) {throw 'Embedded images changed'}
Get-FileHash -LiteralPath "$out/spud-shared.exe","$out/recipe.json","$out/modules.csv","$out/embedded.csv",
    "$out/shared-sha.json","$out/staged.patch","$out/images.json" | Export-Csv "$out/binary.csv"
Get-Date -Format o | Set-Content "$out/ready.txt"
Get-FileHash "$out/spud-shared.exe"
