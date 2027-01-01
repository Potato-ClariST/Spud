# Supported Models

**English** | [繁體中文 (香港)](models.zh-HK.md)

**First time?** Select **Get a model** on the Spud Console dashboard and start with **Muse Glimmer 1.5 30B · IQ3_XXS**. Choose **Prepare download**, pick an empty folder, and select **Start download**. Spud downloads files from upstream sources and verifies their SHA-256 hashes automatically.

## Model families

Spud is **most deeply optimized for Qwen4**; other model families below have **partial support**. Each model family has its own guide covering tested quantizations, direct download links, example memory plans, and setup rules:

| Model family | Support level | Architecture & use | N-gram table | Guide |
| --- | --- | --- | --- | --- |
| **Qwen4 35B A3B** | **Deeply optimized** *(Recommended)* | MoE · Text chat & coding | Required (Spud v2 `.spudple` — download or convert via `spud-pack build-ple`) | [docs/models/qwen4.md](models/qwen4.md) |
| **Muse Glimmer 1.5 30B** | Partial support | Dense · Text chat *(quick starter)* | Not required | [docs/models/muse.md](models/muse.md) |
| **NemoChonk Nano 95B A7B** | Partial support *(Preview)* | MoE · Text chat *(high RAM)* | Not required | [docs/models/nemochonk.md](models/nemochonk.md) |

## General notes

- **Direct GGUF loading:** Spud reads supported GGUF weights directly without converting the main model. Keep original filenames and place each model in its own folder.
- **N-gram tables:** Models that use an Engram n-gram table require the table in Spud v2 paged format (`.spudple`). Download the pre-converted table listed in the model guide, or convert a raw `Q8_0` table locally via **Build PLE** in Spud Console or `spud-pack build-ple`.
- **Memory & licensing:** Review each publisher's model card and license before downloading. Allow additional disk space for Windows and temporary files, and use **Models → Estimate memory** to verify your PC fits the chosen context length.
- **Other quantizations:** Other quantizations of these model families may work, but are untested for v0.1.0.
