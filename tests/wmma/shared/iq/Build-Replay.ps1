param([Parameter(Mandatory)][string]$Out, [string]$Tree = '.')
$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $Out) { throw 'Use a fresh output directory' }
if (!$env:ROCM_PATH -or !$env:HIP_DEVICE_LIB_PATH) { throw 'Enable rocm-dev.ps1 first' }

# HIP generates a compilation-unit ID from the input path and command line.
# Preserve those relative paths in an isolated directory on repeated builds.
$p3 = "$Out/target/lab-pipeline-p3"
$ggml = 'third_party/llama.cpp/ggml'
$headers = 'crates/spud/kernels/shared'
foreach ($sub in @("$p3/crates/spud", "$p3/$ggml/src", "$p3/$ggml/include", "$Out/$headers/iq",
                   "$Out/$headers/projection")) {
    New-Item -ItemType Directory -Path $sub | Out-Null
}
foreach ($name in @('prompt16.hpp','prompt16_experts.hpp','prompt16_formats.hip','wave.hpp','mmvq.hpp')) {
    Copy-Item -LiteralPath "$Tree/crates/spud/$name" -Destination "$p3/crates/spud"
}
Copy-Item -Path "$Tree/$ggml/include/*.h" -Destination "$p3/$ggml/include"
Copy-Item -LiteralPath "$Tree/$ggml/src/ggml-impl.h","$Tree/$ggml/src/ggml-common.h" -Destination "$p3/$ggml/src"
Copy-Item -LiteralPath "$Tree/$ggml/src/ggml-cuda" -Recurse -Destination "$p3/$ggml/src"
Copy-Item -LiteralPath "$headers/iq/dense.hpp","$headers/iq/stream.hpp" -Destination "$Out/$headers/iq"
Copy-Item -LiteralPath "$headers/projection/projection.hpp" -Destination "$Out/$headers/projection"

Push-Location -LiteralPath $Out
try {
    $base = 'target/agent-resident8/shared'
    & "$PSScriptRoot/Build-IQ.ps1" -Out "$base/v1"
    & "$PSScriptRoot/Build-Stream.ps1" -Base "$base/v1" -Out "$base/v2"
    $want = @{
        v1 = '9b96cea0a6baede936a556a90c90dc3f1499628d013b1436e51ce1d7665963ce'
        v2 = 'b537eb77afbc98dd8ccfd3c308f624b4eb38cc294cd6de183887f3413ff6a232'
    }
    foreach ($v in 'v1','v2') {
        $actual = Get-FileHash -LiteralPath "$base/$v/iq.hsaco"
        $actual
        if ($actual.Hash -ne $want[$v]) { throw "$v code object differs from the measured module" }
    }
} finally {
    Pop-Location
}
