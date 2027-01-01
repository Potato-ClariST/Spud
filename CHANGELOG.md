# Release notes

## 0.1.1

For Windows 11 x64 on AMD gfx1201. Tested on a Radeon RX 9070 XT with 16 GB VRAM.

- Qwen4 MTP-2 Auto can now keep part of the Q8 conversation cache in system RAM. When memory permits, BasinKV uses the freed VRAM for more model experts. This can speed up long replies. A fixed GPU expert count keeps the cache on the GPU.
- Auto checks available memory and GPU read speed at startup. Long prompts can use spare cache space for part of the prompt, and shorter replies can move frequently used experts to the GPU sooner.
- Developers can opt in to four-row BasinKV verification in a source build. The packaged engine keeps three-row verification. Adaptive copy remains off by default.

Choose **Auto** and load the model as usual. Spud may tune the model again after the update. Existing GGUF files and Spud v2 packs still work. Qwen4 GGUF requires the matching Spud v2 n-gram table.

[Supported models and downloads](https://github.com/Potato-ClariST/Spud/blob/v0.1.1/docs/models.md) · [Settings](https://github.com/Potato-ClariST/Spud/blob/v0.1.1/docs/configuration.md)

## 0.1.0

First public release for Windows 11 x64 and AMD gfx1201.

- Install Spud Console per user or extract the portable ZIP.
- Download GGUF weights from AtomicChat, Unsloth or ISTA-DASLab. For the listed Qwen4 models, use part 1 and the n-gram table converted from Q8_0 by Potato-ClariST. Skip the 4-bit table in part 2. See [tested files](docs/models.md) for exact quantizations.
- Open supported GGUF weights directly or keep using Spud v2 packs. Qwen4 uses a Spud v2 Engram companion.
- Connect OpenAI-compatible apps and monitor requests and memory use from the dashboard.

See [model requirements](docs/models.md) and [troubleshooting](docs/troubleshooting.md).
