# Release notes

## 0.1.2

For Windows 11 x64 on AMD gfx1201. Tested on a Radeon RX 9070 XT with 16 GB VRAM.

- **More images in one conversation** (#9). Browser Chat and the API now accept as many screenshots or extracted video frames as the available context, memory and request size allow. Vision requests default to 64 MiB including Base64 and chat history. Use `spud serve --vision-request-mib` to set 1–256 MiB. Each image still uses up to 256 visual tokens. Extract frames before sending video.
- **A numbered launcher** (#10). Open `spud.exe` in a terminal or run `spud menu`. Choose a GPU, model, context length and port, then start browser chat or a local API server. Context choices now include 128K.
- **Optional DFlash-2 acceleration**. The installer and portable ZIP include DFlash-2. Select a compatible draft GGUF under **Models → Draft model and GGUF companions** or in the numbered menu. Muse is supported and Nano SWIM-S is in preview. Draft files are separate downloads. DFlash-2 is text-only. Leave the draft unset for normal operation and vision.
- **Muse and Nano** (#11, #12). The engine reuses GPU workspace during inference. Muse adapts verification batches to recent draft acceptance.
- **Update notifications** (#13). Spud Console and the interactive CLI check GitHub Releases for stable versions by default. Choose Stable, Stable and Beta, or Off in Console. To opt out from the CLI, run `spud updates --channel off`. Updates are installed manually.

[Models and downloads](https://github.com/Potato-ClariST/Spud/blob/v0.1.2/docs/models.md) · [Image requests](https://github.com/Potato-ClariST/Spud/blob/v0.1.2/docs/api.md#image-requests)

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
