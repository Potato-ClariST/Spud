# 支援模型

[English](models.md) | **繁體中文 (香港)**

**首次使用？** 在 Spud Console 的 **總覽** 頁面按 **下載模型**，並從 **Muse Glimmer 1.5 30B · IQ3_XXS** 開始。依次選擇 **加入下載清單**、挑選一個空資料夾並按 **開始下載**。Spud 會從上游發佈來源下載檔案，並自動校驗 SHA-256 雜湊值。

## 模型系列

Spud 對 **Qwen4** 進行了**最深度優化**，其餘模型系列目前列作**部分支援**。每個模型系列均設有專屬指南，詳列已測試量化版本、直接下載連結、參考記憶體規劃及設定規則：

| 模型系列 | 支援程度 | 架構與用途 | N-gram 表 | 專屬指南 |
| --- | --- | --- | --- | --- |
| **Qwen4 35B A3B** | **最深度優化** *(推薦)* | MoE · 文字對話及編程 | 需要（Spud v2 `.spudple` — 下載或透過 `spud-pack build-ple` 轉換） | [docs/models/qwen4.zh-HK.md](models/qwen4.zh-HK.md) |
| **Muse Glimmer 1.5 30B** | 部分支援 | Dense · 文字對話 *(輕量入門)* | 不需要 | [docs/models/muse.zh-HK.md](models/muse.zh-HK.md) |
| **NemoChonk Nano 95B A7B** | 部分支援 *(預覽)* | MoE · 文字對話 *(需高容量 RAM)* | 不需要 | [docs/models/nemochonk.zh-HK.md](models/nemochonk.zh-HK.md) |

## 通用說明

- **直接讀取 GGUF：** Spud 會直接讀取支援的 GGUF 權重，毋須轉換主模型。請保留原始檔名，並將每個模型放在各自獨立的資料夾內。
- **N-gram 表：** 使用 Engram n-gram 表的模型需要將該表轉為 Spud v2 分頁格式（`.spudple`）。你可直接下載模型指南列出的已轉換附檔，或透過 Spud Console 的 **建立附檔**／`spud-pack build-ple` 在本機轉換原始 `Q8_0` 檔案。
- **記憶體與授權：** 下載前請先查閱原發佈者的模型說明及授權條款，並預留額外磁碟空間供 Windows 及暫存檔使用。載入前可在 **模型 → 估算記憶體用量** 檢查電腦是否符合所選上下文容量。
- **其他量化版本：** 同系列的其他量化版本可能可用，但未經 v0.1.0 測試。
