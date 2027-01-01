# Release notes

## 0.1.0

First public release for Windows 11 x64 and AMD gfx1201.

- Install Spud Console per user or extract the portable ZIP.
- Download GGUF weights from AtomicChat, Unsloth or ISTA-DASLab. For the listed Qwen4 models, use part 1 and the n-gram table converted from Q8_0 by Potato-ClariST. Skip the 4-bit table in part 2. See [tested files](docs/models.md) for exact quantizations.
- Open supported GGUF weights directly or keep using Spud v2 packs. Qwen4 uses a Spud v2 Engram companion.
- Connect OpenAI-compatible apps and monitor requests and memory use from the dashboard.

See [model requirements](docs/models.md) and [troubleshooting](docs/troubleshooting.md).
