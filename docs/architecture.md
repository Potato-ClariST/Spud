# How Spud runs a request

The [Windows console](../tools/spud-gui) manages a local engine process. The browser and API clients use the same [HTTP server](../crates/spud/src/resident/serve). The console can reconnect to a running worker after the window closes.

1. The [GGUF reader](../crates/spud-gguf) resolves shards and metadata. The [format layer](../crates/spud-format) checks the model family, tensor shapes and supported encodings. An encoding alone cannot establish model compatibility.
2. The [weight reader](../crates/spud-reference/src) opens GGUF weights directly or reads a Spud v2 pack. Qwen4 retrieves its Engram n-gram rows from a paged Spud v2 companion. This table is independent of speculative prompt lookup.
3. The planner accounts for weights, cache and scratch space. Automatic placement can keep weights in system RAM while computation runs on the GPU. The portable build uses the Windows driver HIP runtime and targets gfx1201.
4. The [resident engine](../crates/spud/src/resident) processes the prompt and generates the response. Family-specific layers share projection kernels. Optional speculative decoding depends on the model and request.

See [model requirements](models.md), [source entry points](current.md) and [upstream provenance](upstream-provenance.md).
