# Muse Glimmer 1.5 30B

[English](muse.md) | **繁體中文 (香港)**

**支援程度：** 部分支援

支援直接讀取 GGUF 的 Dense 文字對話模型系列，檔案體積較小，適合作為初次安裝 Spud 時的快速驗證入門模型。

## 已測試的 GGUF 下載

| 量化版本 | 原始 GGUF 檔案 | 附檔 | 總下載大小 | 參考規劃 *(RX 9070 XT / 64 GiB · 256K，RAM / VRAM)* |
| --- | --- | --- | ---: | --- |
| `IQ3_XXS` | [AtomicChat](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-GGUF/blob/1ad9b8e7827f524ccdcf7db6ebb1155c8909b210/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf) | 無 | 10.38 GiB | `1.78 / 12.76 GiB` |

同模型的其他量化版本可能可用，但未經 v0.1.0 測試。下載前請查閱原發佈者的模型說明及授權條款（`Apache-2.0`）。

## 設定說明

- 下載單一 `.gguf` 檔案（或在 Spud Console 的 **下載模型** 選擇 **Muse Glimmer 1.5 30B · IQ3_XXS**）。
- 在 **模型** 頁面直接開啟該 `.gguf` 檔案；文字對話時請將 **GGUF 附檔** 留空。
- 請至少預留 11 GiB 可用磁碟空間供模型及暫存檔使用。

[返回所有支援模型](../models.zh-HK.md)
