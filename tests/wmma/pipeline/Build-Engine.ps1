param([Parameter(Mandatory)][string]$Root, [Parameter(Mandatory)][string]$Module,
      [Parameter(Mandatory)][string]$Routed,
      [Parameter(Mandatory)][string]$HcDown,
      [Parameter(Mandatory)][string]$Selection, [Parameter(Mandatory)][ValidatePattern('^p[0-9a-z]+$')][string]$Tag)
$ErrorActionPreference = 'Stop'
if (!$env:ROCM_PATH -or !$env:HIP_DEVICE_LIB_PATH) { throw 'Load the ROCm shell first' }
$lab = Join-Path $Root 'pipeline'
$out = "$lab/$Tag"
$src = "target/lab-pipeline-$Tag"
$build = 'target/wmma-pipeline'
foreach ($path in $src,$out) { if (Test-Path -LiteralPath $path) { throw "Already present $path" } }
New-Item -ItemType Directory -Path $out | Out-Null
Get-Date -Format o | Set-Content "$out/start.txt"
Copy-Item -LiteralPath $Selection -Destination "$out/selection.json"
python -B "$PSScriptRoot/stage.py" $src $Module "$out/selection.json" $Routed $HcDown
if ($LASTEXITCODE) { throw 'Review staged source' }
$flags = @('--offline','--locked','--release','-j','4','--manifest-path',"$src/Cargo.toml",
    '-p','spud','--bin','spud','--features','dflash-eval,wmma-trial','--target-dir',$build)
$flags | ConvertTo-Json | Set-Content "$out/flags.json"
cargo build @flags *> "$out/build.log"
if ($LASTEXITCODE) { Get-Content "$out/build.log" -Tail 36; throw 'Check the cargo build log' }
Copy-Item -LiteralPath "$build/release/spud.exe" -Destination "$out/spud-pipeline.exe"
$objects = @(Get-ChildItem "$build/release/build/spud" -Recurse -Filter pipeline.hsaco |
    Where-Object { (Get-FileHash $_.FullName).Hash -eq (Get-FileHash $Module).Hash } | Sort-Object LastWriteTimeUtc -Descending)
if (!$objects.Count) {throw 'No matching linked device module'}
$source = $objects[0].Directory.FullName
New-Item -ItemType Directory -Path "$out/linked" | Out-Null
foreach ($unit in 'kernels','quants','pipeline','vision','gqa16','mmq','routed','hcdown') {
    if (!(Test-Path -LiteralPath "$source/$unit.hsaco")) {throw "Missing $unit"}
    Copy-Item -LiteralPath "$source/$unit.hsaco" -Destination "$out/linked"
    if ($unit -in @('kernels','quants') -and
        (Get-FileHash "$source/$unit.hsaco").Hash -ne (Get-FileHash "$Root/direct/linked/$unit.hsaco").Hash) {
        throw "Changed control $unit"
    }
}
if ((Get-FileHash "$out/linked/routed.hsaco").Hash -ne (Get-FileHash $Routed).Hash) {
    throw 'Different routed module'
}
if ((Get-FileHash "$out/linked/hcdown.hsaco").Hash -ne (Get-FileHash $HcDown).Hash) {
    throw 'Different HC down module'
}
Get-ChildItem "$out/linked" -File | Get-FileHash | Export-Csv "$out/modules.csv"
python -B "$PSScriptRoot/modules.py" $out
if ($LASTEXITCODE) { throw 'Embedded images changed' }
Get-FileHash -LiteralPath "$out/spud-pipeline.exe","$out/selection.json","$out/modules.csv","$out/linked/pipeline.hsaco",
    "$src/experiment-sha.json","$src/pipeline.patch","$src/pipeline-sha.json" | Export-Csv "$out/binary.csv"
Get-Date -Format o | Set-Content "$out/ready.txt"
Get-FileHash "$out/spud-pipeline.exe"
