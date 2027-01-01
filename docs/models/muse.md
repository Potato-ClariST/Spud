# Muse Glimmer 1.5 30B

**English** | [繁體中文 (香港)](muse.zh-HK.md)

**Support level:** Partial support

Dense text chat model family supported via direct GGUF loading. Useful as a lightweight starter download for verifying a new Spud setup.

## Tested GGUF downloads

| Quantization | Original GGUF | Companion | Total download | Example plan *(RX 9070 XT / 64 GiB @ 256K, RAM / VRAM)* |
| --- | --- | --- | ---: | --- |
| `IQ3_XXS` | [AtomicChat](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-GGUF/blob/1ad9b8e7827f524ccdcf7db6ebb1155c8909b210/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf) | None | 10.38 GiB | `1.78 / 12.76 GiB` |

Other quantizations of this model may work but are untested for v0.1.0. Review the publisher's model card and license (`Apache-2.0`) before downloading.

## Setup notes

- Download the single `.gguf` file (or select **Muse Glimmer 1.5 30B · IQ3_XXS** under **Get a model** in Spud Console).
- Open the `.gguf` directly in **Models**. Leave **GGUF companions** blank for text chat.
- Allow at least 11 GiB of free disk space for the model plus room for temporary files.

[Back to all supported models](../models.md)
