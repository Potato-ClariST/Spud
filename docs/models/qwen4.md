# Qwen4 35B A3B

**English** | [繁體中文 (香港)](qwen4.zh-HK.md)

**Support level:** Deeply optimized *(primary target & recommended)*

Mixture-of-Experts (MoE) model family for text chat and coding, and Spud's most deeply optimized model family on AMD `gfx1201`. Spud reads the main GGUF weights directly and pairs them with a paged Spud v2 n-gram table (`.spudple`) converted from an 8-bit `Q8_0` source.

## Tested GGUF downloads

| Quantization | Status | Original GGUF *(part 1 only)* | Converted n-gram table | Total download | Example plan *(RX 9070 XT / 64 GiB @ 256K, RAM / VRAM)* |
| --- | --- | --- | --- | ---: | --- |
| `UD-IQ4_XS` | **Recommended** | Unsloth [part 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf) | [Q8_0 table](https://huggingface.co/Potato-ClariST/Qwen4-35B-A3B-Spud/blob/25a7ec5f4e843ad96edb534fb0654d5f6ba4fefb/UD-IQ4_XS-Q8.spudple) | 39.45 GiB | `13.15 / 13.03 GiB` |
| `UD-Q4_K_XL` | Supported | Unsloth [part 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf) | [Q8_0 table](https://huggingface.co/Potato-ClariST/Qwen4-35B-A3B-Spud/blob/25a7ec5f4e843ad96edb534fb0654d5f6ba4fefb/UD-Q4_K_XL-Q8.spudple) | 43.37 GiB | `17.14 / 13.03 GiB` |

Other quantizations of this model may work but are untested for v0.1.0. Review the publisher's model card and license (`Apache-2.0`) before downloading.

## Download & pairing rules

- Download **only part 1 (`00001-of-00002`) and the converted `.spudple` n-gram table** from the same row. **Skip part 2**—it contains only the original 4-bit (`IQ4_NL`) n-gram table, which Spud replaces with the paged Spud v2 table converted from the 8-bit `Q8_0` source (hosted by Potato-ClariST).
- Open the `00001-of-00002` GGUF in **Models**. Spud Console automatically looks for the matching `.spudple` in the same folder, or you can select it manually under **GGUF companions**.
- Both quantizations above share the same `Q8_0` n-gram table data, so you can reuse one verified `.spudple` file across both by selecting it manually.

## Convert the n-gram table locally

Instead of downloading the pre-converted `.spudple`, you can convert a raw `Q8_0` Engram n-gram file into Spud v2 format yourself (allow an additional ~20.35 GiB of free disk space):

- **In Spud Console:** Open your Qwen4 part 1 GGUF in **Models**, then select **Build PLE** under **GGUF companions**.
- **From the command line:** Run `spud-pack` directly:

```powershell
spud-pack build-ple --ple path\to\raw-q8_0-engram.gguf --output path\to\model.spudple
```

Keep the generated `.spudple.json` receipt alongside the `.spudple` file. Your main GGUF stays unchanged.

[Back to all supported models](../models.md)
