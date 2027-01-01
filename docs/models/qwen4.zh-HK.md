# Qwen4 35B A3B

[English](qwen4.md) | **繁體中文 (香港)**

**支援程度：** 最深度優化 *(主力優化對象・推薦)*

適用於文字對話及編程的混合專家（MoE）模型系列，亦是 Spud 在 AMD `gfx1201` 上優化最深入的主力模型。Spud 直接讀取主模型 GGUF 權重，並配對由 8-bit `Q8_0` 來源轉換而成的 Spud v2 分頁 n-gram 表（`.spudple`）。

## 已測試的 GGUF 下載

| 量化版本 | 支援等級 | 原始 GGUF 檔案 *(只需第一分片)* | 轉換後 n-gram 表 | 總下載大小 | 參考規劃 *(RX 9070 XT / 64 GiB · 256K，RAM / VRAM)* |
| --- | --- | --- | --- | ---: | --- |
| `UD-IQ4_XS` | **推薦** | Unsloth [第一分片](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf) | [Q8_0 分頁表](https://huggingface.co/Potato-ClariST/Qwen4-35B-A3B-Spud/blob/25a7ec5f4e843ad96edb534fb0654d5f6ba4fefb/UD-IQ4_XS-Q8.spudple) | 39.45 GiB | `13.15 / 13.03 GiB` |
| `UD-Q4_K_XL` | 支援 | Unsloth [第一分片](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf) | [Q8_0 分頁表](https://huggingface.co/Potato-ClariST/Qwen4-35B-A3B-Spud/blob/25a7ec5f4e843ad96edb534fb0654d5f6ba4fefb/UD-Q4_K_XL-Q8.spudple) | 43.37 GiB | `17.14 / 13.03 GiB` |

同模型的其他量化版本可能可用，但未經 v0.1.0 測試。下載前請查閱原發佈者的模型說明及授權條款（`Apache-2.0`）。

## 下載與配對規則

- 請**只下載同一列的第一分片（`00001-of-00002`）及轉換後的 `.spudple` n-gram 表**，並**略過第二分片**。第二分片僅包含原本的 4-bit（`IQ4_NL`）n-gram 表，Spud 會改用由 8-bit `Q8_0` 來源轉換、由 Potato-ClariST 託管的 Spud v2 分頁表。
- 在 **模型** 頁面開啟 `00001-of-00002` GGUF 檔案。Spud Console 會自動於同一資料夾尋找對應的 `.spudple` 附檔，你亦可在 **GGUF 附檔** 手動選取。
- 上表兩個量化版本共用相同的 `Q8_0` n-gram 表資料，如已下載並驗證其中一份 `.spudple`，可透過手動選取共用。

## 於本機自行轉換 n-gram 表

除了直接下載預先轉換的 `.spudple`，你亦可從原始 `Q8_0` Engram n-gram 檔案自行轉換為 Spud v2 格式（需額外預留約 20.35 GiB 可用磁碟空間）：

- **在 Spud Console 轉換：** 於 **模型** 頁面開啟 Qwen4 第一分片 GGUF，再在 **GGUF 附檔** 按 **建立附檔**。
- **使用命令列轉換：** 直接執行 `spud-pack`：

```powershell
spud-pack build-ple --ple path\to\raw-q8_0-engram.gguf --output path\to\model.spudple
```

請將產生的 `.spudple.json` 校驗檔與 `.spudple` 放在一起；主模型 GGUF 會保持原樣。

[返回所有支援模型](../models.zh-HK.md)
