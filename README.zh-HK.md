# Spud

[English](README.md) | **繁體中文 (香港)**

Spud 是專為 **AMD RDNA 4（`gfx1201`）** 打造的 Windows 本機大型語言模型（LLM）推理引擎及桌面控制台（**Spud Console**）。毋須開啟終端機，即可在圖形介面下載支援的 GGUF 模型、啟動相容 OpenAI 的本機伺服器，並即時在瀏覽器展開對話。

> [!IMPORTANT]
> **硬件支援範圍（v0.1.0）：** Spud **僅支援 AMD `gfx1201` GPU**。目前已在 **Radeon RX 9070 XT（16 GB）** 完成測試，RX 9070 的獨立測試尚待完成，不支援其他 GPU 架構。

---

## 核心特色

- **原生 AMD `gfx1201` HIP 7 引擎** — 直接使用 Windows AMD 顯示卡驅動程式隨附的 HIP 執行時期，執行安裝版或可攜版時毋須另外安裝 ROCm 開發套件。
- **自動 RAM + VRAM 混合駐留規劃** — 自動估算模型權重、KV 快取及暫存空間；即使大型 MoE 模型超出 16 GB 顯存，亦可將部分權重駐留於系統 RAM，同時由 GPU 負責運算。
- **直接讀取 GGUF 及 Qwen4 分頁 Engram 附檔** — 毋須轉換即可直接載入支援的 GGUF 權重檔，同時相容既有的 Spud v2（`.spud`）模型包。Qwen4 模型會將第一分片 GGUF 與由 Q8_0 轉換而成的 Spud v2 分頁 n-gram 附檔（`.spudple`）配對使用。
- **免終端機的桌面控制台（Spud Console）** — 內建模型目錄與 SHA-256 校驗下載器、記憶體用量估算、模型檔案驗證、首次啟動自動調校（**自動**）、即時效能與記憶體分佈儀表板、深／淺色外觀、英文及繁體中文（`zh-HK`）介面，以及系統匣背景常駐。
- **內建瀏覽器對話與相容 OpenAI 的 API** — 一鍵開啟瀏覽器對話，或將其他 AI 應用程式連接至 `http://127.0.0.1:14938/v1`，並支援選用的區域網絡／Tailscale 分享及 API 金鑰保護。
- **依模型啟用的推測解碼（Speculative Decoding）** — 針對支援的模型與請求提供推測解碼加速（例如 Qwen4 的 MTP 與提示詞查表等）。

---

## 系統需求

| 項目 | 需求說明 |
| --- | --- |
| **GPU** | AMD `gfx1201` — 已實測 Radeon RX 9070 XT（16 GB）；RX 9070 獨立測試尚待完成。不支援其他 GPU 架構。 |
| **作業系統與 CPU** | Windows 11 x64、支援 AVX2 的處理器、.NET Framework 4.8 或更新版本。 |
| **顯示卡驅動程式** | 提供相容 HIP 7 執行時期的 AMD 驅動程式（測試環境使用 AMD 驅動程式 `32.0.32029.2010` / HIP 執行時期 `71726434`）。 |
| **系統 RAM** | 視模型大小及上下文容量而定。測試電腦配備 **64 GB RAM**。如 NemoChonk Nano 95B 等大型 MoE 模型需要充裕系統 RAM，載入前可先在 **模型 → 估算記憶體用量** 檢查。 |
| **磁碟空間** | 模型權重另行下載。建議為首選入門模型（Muse Glimmer 1.5 30B IQ3_XXS）預留至少 **11 GiB** 可用空間，另計應用程式及暫存檔所需空間。 |

---

## 快速上手

1. **下載並開啟 Spud Console**
   - 前往 [GitHub Releases](https://github.com/Potato-ClariST/Spud/releases/latest) 下載最新 Windows 版本。
   - **安裝程式（`.msi`）**：完成安裝後，從 Windows 開始功能表開啟 **Spud Console**。
   - **可攜版（`Portable.zip`）**：完整解壓縮整個封存檔，再開啟 `Spud-GUI.exe`（可先執行資料夾內的 `Check-GPU.cmd` 檢查 GPU 相容性）。
   - *備註：上述兩種發佈檔案目前均未經數碼簽署。*

2. **下載或開啟模型**
   - 在 **總覽** 頁面按 **下載模型**，選擇 **Muse Glimmer 1.5 30B · IQ3_XXS**（`10.38 GiB`）作為入門測試。
   - 查看 **來源及授權** 後，依次按 **加入下載清單**、**選擇資料夾** 及 **開始下載**。Spud 會從上游發佈來源下載並自動核對 SHA-256 校驗碼。
   - 如已有[支援的模型](docs/models.md)，可按 **開啟模型** 或直接將 `.gguf`（或 `.spud` v2 模型包）拖放至視窗內。

3. **載入並啟動伺服器**
   - 切換至 **模型** 頁面，確認已選取剛下載的 GGUF 檔案，將設定保持為 **自動**，再按 **載入並啟動**。
   - 檔案驗證及首次自動調校可能需時數分鐘；調校結果會儲存在本機，供日後啟動直接沿用。

4. **開始對話或連接外部應用程式**
   - 回到 **總覽** 頁面並按 **瀏覽器對話**，試試向模型詢問三個晚餐主意。
   - 如要連接其他相容 OpenAI 的應用程式，可在 **總覽** 頁面複製 API 網址（詳見[相容 OpenAI 的 API](#相容-openai-的-api)）。

> [!NOTE]
> **退出 Spud：** 直接關閉主視窗不會停止推理伺服器，已啟用的網絡分享亦會保持運作。如要釋放記憶體，請在總覽按 **停止**；如要完全結束程式，請在 Windows 系統匣的 Spud 圖示上按右鍵並選擇 **停止伺服器並退出**。

---

## 已測試的支援模型

以下模型均已於 Spud v0.1.0 完成測試。同系列的其他量化版本可能可用，但未經本版本測試。下載前請先查閱原發佈者的模型說明及授權條款。

| 模型及量化版本 | 支援等級與用途 | 總下載大小 | 參考規劃 *(RX 9070 XT / 64 GiB · 256K，RAM / VRAM)* | 原始 GGUF 檔案 | 轉換後附檔 |
| --- | --- | ---: | --- | --- | --- |
| **Muse Glimmer 1.5 30B** · `IQ3_XXS` | 支援 · 文字對話 | 10.38 GiB | `1.78 / 12.76 GiB` | [AtomicChat](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-GGUF/blob/1ad9b8e7827f524ccdcf7db6ebb1155c8909b210/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf) | 無 |
| **Qwen4 35B A3B** · `UD-IQ4_XS` | **推薦** · 文字對話及編程 | 39.45 GiB | `13.15 / 13.03 GiB` | Unsloth [第一分片](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf) | [Q8_0 分頁表](https://huggingface.co/Potato-ClariST/Qwen4-35B-A3B-Spud/blob/25a7ec5f4e843ad96edb534fb0654d5f6ba4fefb/UD-IQ4_XS-Q8.spudple) |
| **Qwen4 35B A3B** · `UD-Q4_K_XL` | 支援 · 文字對話及編程 | 43.37 GiB | `17.14 / 13.03 GiB` | Unsloth [第一分片](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf) | [Q8_0 分頁表](https://huggingface.co/Potato-ClariST/Qwen4-35B-A3B-Spud/blob/25a7ec5f4e843ad96edb534fb0654d5f6ba4fefb/UD-Q4_K_XL-Q8.spudple) |
| **NemoChonk Nano 95B A7B** · `GSQ-RCO IQ2_S` | 預覽 · 文字對話 | 31.71 GiB | `30.96 / 13.03 GiB` | [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/blob/e91443894077fb5c48c426c242fe05e277bf9137/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf) | 無 |

> [!TIP]
> **Qwen4 下載須知：** 請**只下載同一列的 GGUF 第一分片（`00001-of-00002`）及對應的 `.spudple` 分頁表**，並**略過第二分片**。第二分片只包含原本的 4-bit（`IQ4_NL`）n-gram 表，Spud 會改用由 8-bit `Q8_0` 來源轉換、由 Potato-ClariST 託管的 Spud v2 `.spudple` 分頁表。請將兩個檔案放在同一資料夾，或在 **GGUF 附檔** 欄位手動選取。如你已持有原始 `Q8_0` Engram 檔案，亦可透過 **建立附檔** 於本機自行轉換。

Spud 可直接讀取支援的 GGUF 權重，亦支援開啟既有的 Spud v2（`.spud`）模型包。手動下載方式及檔案配對說明請參閱 [docs/models.md](docs/models.md)。

---

## 相容 OpenAI 的 API

在 Spud Console 啟動模型後，即可讓任何相容 OpenAI 的用戶端連接：

| 欄位 | 填寫內容 |
| --- | --- |
| **Base URL** | **總覽** 頁面顯示的網址，預設為 `http://127.0.0.1:14938/v1` *(單獨執行 `spud serve` 時預設連接埠為 `8081`)* |
| **Model ID** | 選取由 `GET /v1/models` 回傳的模型 ID |
| **API 金鑰** | 本機預設免金鑰。如有需要，可在 **伺服器設定** 複製金鑰 *(自動產生的金鑰會在重新啟動後變更)* |

伺服器支援 `POST /v1/chat/completions`（JSON 及串流回應）、`GET /v1/models` 以及 `GET /health`。

伺服器預設僅監聽本機 `127.0.0.1`。區域網絡與 Tailscale 分享屬於選用功能，啟用前請先閱讀 [SECURITY.md](SECURITY.md)。完整連線設定請參閱 [docs/api.md](docs/api.md)。

---

## 專案架構與從原始碼建置

Spud 結合了 Rust 推理工作區、Windows 桌面控制台及自訂 HIP 核心：

- [`tools/spud-gui`](tools/spud-gui) — Windows WPF 桌面控制台（**Spud Console**），負責模型下載、驗證、記憶體規劃及伺服器生命週期管理。
- [`crates/spud`](crates/spud) — 駐留推理引擎、HTTP／OpenAI 伺服器、命令列工具（`spud`）及 `gfx1201` HIP 核心。
- [`crates/spud-gguf`](crates/spud-gguf)、[`crates/spud-format`](crates/spud-format)、[`crates/spud-reference`](crates/spud-reference) — GGUF 分片讀取器、模型家族與編碼註冊表、權重讀取器及純量參考對照實作。
- [`crates/spud-chat`](crates/spud-chat) 與 [`crates/spud-control`](crates/spud-control) — 分詞器、對話範本處理及背景程序控制協定。

### 本機快速驗證（CPU）

安裝穩定版 Rust（含 `rustfmt` 與 `clippy`）、Python 3.12 及 Git 後，可在專案根目錄執行：

```powershell
cargo fmt --all --check
cargo clippy --workspace --exclude spud-hip-smoke --locked --all-targets -- -D warnings
cargo test --workspace --exclude spud-hip-smoke --locked
python -B scripts/rust_notices.py --check
python -B scripts/project_docs.py --check
python -B scripts/review_source.py --public
```

如需在本機建置完整的 Windows HIP 版本（`Spud.cmd` / `Build-SpudPortable.ps1`）、設定 ROCm SDK 或執行發佈套件驗證，請參閱 [DEVELOPMENT.md](DEVELOPMENT.md)。

---

## 文件與支援

| 主題 | 文件連結 |
| --- | --- |
| 支援模型與 Qwen4 附檔說明 | [docs/models.md](docs/models.md) |
| 設定與自動調校說明 | [docs/configuration.md](docs/configuration.md) |
| 連接 OpenAI 相容 API | [docs/api.md](docs/api.md) |
| 疑難排解 | [docs/troubleshooting.md](docs/troubleshooting.md) |
| 推理架構說明 | [docs/architecture.md](docs/architecture.md) |
| 效能基準與驗證方法 | [docs/benchmarks.md](docs/benchmarks.md) |
| 開發者原始碼導覽 | [docs/current.md](docs/current.md) |
| 建置與發佈指南 | [DEVELOPMENT.md](DEVELOPMENT.md) |
| 版本更新紀錄 | [CHANGELOG.md](CHANGELOG.md) |
| 參與貢獻 | [CONTRIBUTING.md](CONTRIBUTING.md) |
| 尋求協助與回報問題 | [SUPPORT.md](SUPPORT.md) |
| 安全性與私隱 | [SECURITY.md](SECURITY.md) |

---

## 授權條款

Spud 採用 [Apache License 2.0](LICENSE) 授權。相關版權聲明及第三方元件授權請參閱 [NOTICE](NOTICE) 與 [THIRD_PARTY.md](THIRD_PARTY.md)。
