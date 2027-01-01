# Synthetic public bench response. The calling test owns the state.
if ($args[0] -eq '--version') {
    'rustingstrata 0.0.0'
    exit 0
}
$values = @{}
for ($i = 1; $i -lt $args.Count; $i++) {
    if ($args[$i] -eq '--gpu') { continue }
    $values[$args[$i]] = $args[$i + 1]
    $i++
}
if ($args[0] -ne 'bench' -or $args -notcontains '--gpu' -or
    $values['--mmproj'] -ne 'none' -or $values['--spec-type'] -ne 'none' -or
    $values['--temp'] -ne '0' -or $values['--ple'] -ne $SpudFixture.ple -or
    $values['--model'] -ne $SpudFixture.model -or $values['--prompt-file'] -ne $SpudFixture.prompt) {
    throw 'Unexpected benchmark arguments.'
}
$SpudFixture.raw = $values['--json-out']
$index = $SpudFixture.calls % 6
$SpudFixture.calls++
$depth = [int]$values['--mtp']
$rate = @(999, 22, 30, 19, 25, 20)[$index] + $depth
$result = @{
    schema = 'strata.bench.v1'
    backend = $values['--backend']
    device = @([int]$values['--device'])
    ctx = [int]$values['--ctx']
    chunk = [int]$values['--chunk']
    kv = $values['--kv']
    tg = [int]$values['--tg']
    reps = [int]$values['--reps']
    mtp = $depth
    drafts = @{ made = 5 * $depth; accepted = 4 * $depth }
    model = $values['--model']
    results = @(@{
        pp = [int]$values['--pp']
        prefill_tok_s = @{ mean = 150.5 }
        decode_tok_s = @{ mean = $rate }
    })
}
switch ($SpudFixture.scenario) {
    'precision' { $result.kv = 'f16' }
    'wrong-mode' { $result.mtp = 2 }
    'silent-mtp' { $result.drafts = @{ made = 0; accepted = 0 } }
    'unexpected-drafts' { $result.drafts.made = 1 }
    'invalid-count' { $result.drafts.accepted = 1000 }
    'short' { $result.results[0].pp-- }
    'bad-rate' { $result.results[0].decode_tok_s.mean = -1 }
    'partial' { $result.results = @() }
}
$result | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $SpudFixture.raw -Encoding UTF8
if ($SpudFixture.scenario -eq 'exit') { exit 17 }
exit 0
