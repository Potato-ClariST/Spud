param([Parameter(Mandatory)][string]$Root,[Parameter(Mandatory)][string]$Tag)
$ErrorActionPreference = 'Stop'
$lab = "$Root/pipeline/$Tag"
$source = "target/lab-pipeline-$Tag-teacher"
if (Test-Path "$lab/spud-teacher.exe") {throw 'keep the existing harness'}
python -B "$PSScriptRoot/teacher.py" $Root $Tag stage
if($LASTEXITCODE){throw 'staging'}
$flags=@('test','--no-run','--release','--offline','--locked','--manifest-path',"$source/Cargo.toml",
         '-j','4','-p','spud','--bin','spud','--features','dflash-eval,wmma-trial',
         '--target-dir','target/wmma-pipeline','--message-format=json')
$flags|ConvertTo-Json|Set-Content "$lab/teacher-flags.json"
cargo @flags > "$lab/tests.jsonl" 2> "$lab/tests.log"
if ($LASTEXITCODE) {
    Get-Content "$lab/tests.log" -Tail 6
    Get-Content "$lab/tests.jsonl" |ConvertFrom-Json|Where-Object {$_.message.level -eq 'error'}|
        ForEach-Object {$_.message.rendered}|Select-Object -First 3
    throw 'test build'
}
$paths=@(Get-Content "$lab/tests.jsonl" |ConvertFrom-Json|Where-Object {
    $_.target.name -eq 'spud' -and $_.profile.test -and $_.executable} |ForEach-Object {$_.executable})
if($paths.Count -ne 1){throw 'missing harness'}
Copy-Item -LiteralPath $paths[0] -Destination "$lab/spud-teacher.exe"
Get-FileHash "$lab/spud-teacher.exe","$source/teacher-sha.json","$PSScriptRoot/teacher.py",
    "$PSScriptRoot/../quality.py" |Export-Csv "$lab/teacher-binary.csv"
python -B -c 'from pathlib import Path; import sys; base=Path(sys.argv[1]); b=(base/"spud-teacher.exe").read_bytes(); raw=list((base/"linked").glob("*.hsaco")); print("checking",len(raw),"identical embedded modules"); assert len(raw) in (7,8) and all(b.count(f.read_bytes())==1 for f in raw)' $lab
if($LASTEXITCODE){throw 'teacher binary differs'}
