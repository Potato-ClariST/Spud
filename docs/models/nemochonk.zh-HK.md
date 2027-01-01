# NemoChonk Nano 95B A7B（預覽）

[English](nemochonk.md) | **繁體中文 (香港)**

**支援程度：** 部分支援 *(預覽)*

支援直接讀取 GGUF 的大型混合專家（MoE）預覽模型系列。由於總參數量龐大，此模型在 16 GB 顯存之外會高度依賴系統 RAM 駐留權重。

## 已測試的 GGUF 下載

| 量化版本 | 原始 GGUF 檔案 | 附檔 | 總下載大小 | 參考規劃 *(RX 9070 XT / 64 GiB · 256K，RAM / VRAM)* |
| --- | --- | --- | ---: | --- |
| `GSQ-RCO IQ2_S` *(預覽)* | [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/blob/e91443894077fb5c48c426c242fe05e277bf9137/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf) | 無 | 31.71 GiB | `30.96 / 13.03 GiB` |

同模型的其他量化版本可能可用，但未經 v0.1.0 測試。下載前請查閱原發佈者的模型說明及授權條款。

## 設定說明

- 下載單一 `.gguf` 檔案（或在 Spud Console 的 **下載模型** 選擇 **NemoChonk Nano 95B A7B · GSQ-RCO IQ2_S**）。
- 在 **模型** 頁面直接開啟該 `.gguf` 檔案；文字對話時請將 **GGUF 附檔** 留空。
- 此模型需要充裕的系統 RAM（見上表參考規劃；測試電腦配備 64 GB RAM）。載入前請先使用 **模型 → 估算記憶體用量** 檢查你的電腦配置。

[返回所有支援模型](../models.zh-HK.md)
