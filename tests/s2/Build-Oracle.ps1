# Native Windows, from the repository root in a ROCm developer shell.
param([Parameter(Mandatory)][string]$Llama)
$ErrorActionPreference = 'Stop'
$pin = '65c9b1582451bc2033101a7459b2263ff57fd407'
if ((git -C $Llama rev-parse HEAD) -ne $pin -or (git -C $Llama status --porcelain)) {
    throw "Expected clean llama.cpp checkout at $pin"
}
$b = 'target/s2-cpu'
cmake -S $Llama -B $b -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON `
    -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DLLAMA_BUILD_COMMON=OFF `
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF `
    -DLLAMA_BUILD_SERVER=OFF -DGGML_NATIVE=ON -DGGML_LLAMAFILE=OFF -DGGML_OPENMP=OFF
if ($LASTEXITCODE) { throw 'CMake configure failed' }
cmake --build $b --target llama -j 6
if ($LASTEXITCODE) { throw 'CPU build failed' }
clang++ -std=c++17 -O3 -ffp-contract=off -I "$Llama/include" -I "$Llama/ggml/include" `
    tests/s2/llama_trace.cpp "$b/src/llama.lib" "$b/ggml/src/ggml-base.lib" -o "$b/bin/s2-llama.exe"
if ($LASTEXITCODE) { throw 'Callback build failed' }
