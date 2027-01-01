# Choosing a model

Start with **Muse Glimmer IQ3_XXS** for text chat. Open **Downloads** in Spud Console to see the file size, source and license. The built-in entries use fixed revisions and SHA-256 checks. Models are separate downloads subject to their own terms.

| Model and quantization | Download | Files | Example RAM / VRAM |
| --- | ---: | --- | ---: |
| [Muse Glimmer 1.5 30B](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-GGUF/tree/1ad9b8e7827f524ccdcf7db6ebb1155c8909b210) IQ3_XXS | 10.38 GiB | GGUF | 1.78 / 12.76 GiB |
| [Qwen4 35B A3B](https://huggingface.co/Potato-ClariST/Qwen4-35B-A3B-Spud/tree/25a7ec5f4e843ad96edb534fb0654d5f6ba4fefb) UD-IQ4_XS | 39.45 GiB | v2 pack + Q8_0 PLE | 13.15 / 13.03 GiB |
| Qwen4 35B A3B UD-Q4_K_XL | 43.36 GiB | v2 pack + Q8_0 PLE | 17.14 / 13.03 GiB |
| [NemoChonk Nano 95B A7B](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/tree/e91443894077fb5c48c426c242fe05e277bf9137) GSQ-RCO IQ2_S (preview) | 31.71 GiB | GGUF | 30.96 / 13.03 GiB |

These estimates use 262,144 context positions on a Radeon RX 9070 XT with 64 GB RAM. Leave room for Windows, other apps and temporary files. Use **Estimate memory** in **Models** to check your machine. Each row covers a specific text model. Other files with a similar name or extension may be incompatible.

## Using your own files

Select a supported `.gguf` in **Models**. Keep all numbered parts together with their original filenames, including any shard containing the original PLE. Spud reads the decoder weights directly. You can also open an existing Spud v2 `.spud` pack.

**Qwen4 needs an extra file.** Its Engram n-gram table uses the Spud v2 paged layout (`.spudple`). The two Qwen4 downloads above include this file. Keep both files together with the same base name and select the `.spud` file.

For Qwen4 GGUF, select the matching Q8_0 `.spudple` under **GGUF companions**. If you have the raw Q8_0 Engram table instead, choose **Build PLE** and allow another 20.35 GiB on disk. Keep the generated `.spudple.json` verification receipt next to the table. This step prepares only the companion. You can reuse it when loading the same model again.
