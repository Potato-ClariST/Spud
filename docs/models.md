# Download a model

**First time?** Select **Get a model** on the dashboard. Start with **Muse Glimmer IQ3_XXS**. Choose **Prepare download**, pick an empty folder and select **Start download**. Spud downloads the files from the sources below and checks their SHA-256 hashes. Leave automatic selection enabled.

## Tested text models

Use the links below to download manually from Hugging Face. Select **Download** on each file page. Keep original filenames and put each model in its own folder. Other quantizations of these models may work but are untested for this release.

| Model and quantization | Original GGUF files | Converted n-gram table | Total download |
| --- | --- | --- | ---: |
| Muse Glimmer 1.5 30B IQ3_XXS | [AtomicChat](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-GGUF/blob/1ad9b8e7827f524ccdcf7db6ebb1155c8909b210/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf) | None | 10.38 GiB |
| Qwen4 35B A3B UD-IQ4_XS | Unsloth [part 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf) + [part 2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf) | [Q8_0 table](https://huggingface.co/Potato-ClariST/Qwen4-35B-A3B-Spud/blob/25a7ec5f4e843ad96edb534fb0654d5f6ba4fefb/UD-IQ4_XS-Q8.spudple) | 50.18 GiB |
| Qwen4 35B A3B UD-Q4_K_XL | Unsloth [part 1](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf) + [part 2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf) | [Q8_0 table](https://huggingface.co/Potato-ClariST/Qwen4-35B-A3B-Spud/blob/25a7ec5f4e843ad96edb534fb0654d5f6ba4fefb/UD-Q4_K_XL-Q8.spudple) | 54.10 GiB |
| NemoChonk Nano 95B A7B GSQ-RCO IQ2_S (preview) | [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/blob/e91443894077fb5c48c426c242fe05e277bf9137/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf) | None | 31.71 GiB |

Review the publisher's model card and license before downloading. Allow additional space for Windows and temporary files. Use **Models → Estimate memory** to check your PC. Nano needs substantial system RAM.

## Open your files

For **Muse** or **Nano**, open the single GGUF in **Models**. Leave GGUF companions blank for text chat.

For **Qwen4**, download all three files in one row. Keep both original GGUF parts, including the second shard. Open part 1. Spud Console looks for the matching `.spudple` in the same folder. You can also select it under **GGUF companions**.

Spud reads the model weights directly from GGUF. The Engram n-gram table uses Spud v2 paging. Only this converted table comes from Potato-ClariST. Both rows use the same table data, so you can reuse an existing verified table by selecting it manually. If you have the raw Q8_0 Engram table, choose **Build PLE** and allow another 20.35 GiB. Keep the generated `.spudple.json` receipt with the table.

Already have a Spud v2 pack? Choose the **Spud v2** file filter and open the `.spud` file. Keep its matching `.spudple` beside it.
