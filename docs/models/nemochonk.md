# NemoChonk Nano 95B A7B (Preview)

**English** | [繁體中文 (香港)](nemochonk.zh-HK.md)

**Support level:** Partial support *(Preview)*

Large Mixture-of-Experts (MoE) preview model family supported via direct GGUF loading. Because of its total parameter count, this model relies heavily on system RAM residency alongside the 16 GB GPU.

## Tested GGUF downloads

| Quantization | Original GGUF | Companion | Total download | Example plan *(RX 9070 XT / 64 GiB @ 256K, RAM / VRAM)* |
| --- | --- | --- | ---: | --- |
| `GSQ-RCO IQ2_S` *(preview)* | [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/blob/e91443894077fb5c48c426c242fe05e277bf9137/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf) | None | 31.71 GiB | `30.96 / 13.03 GiB` |

Other quantizations of this model may work but are untested for v0.1.0. Review the publisher's model card and license before downloading.

## Setup notes

- Download the single `.gguf` file (or select **NemoChonk Nano 95B A7B · GSQ-RCO IQ2_S** under **Get a model** in Spud Console).
- Open the `.gguf` directly in **Models**. Leave **GGUF companions** blank for text chat.
- This model requires substantial system RAM (see the example plan above; the test system has 64 GB RAM). Use **Models → Estimate memory** to check your PC before loading.

[Back to all supported models](../models.md)
