# Spud

[English](README.md) | **繁體中文 (香港)**

Spud 是專為 **AMD RDNA 4（`gfx1201`）** 打造的 Windows 本機大型語言模型（LLM）推理引擎及桌面控制台（**Spud Console**）。毋須開啟終端機，即可在圖形介面下載支援的 GGUF 模型、啟動相容 OpenAI 的本機伺服器，並即時在瀏覽器展開對話。

> [!IMPORTANT]
> **硬件支援範圍（v0.1.2）：** Spud **僅支援 AMD `gfx1201` GPU**。目前已在 **Radeon RX 9070 XT（16 GB）** 完成測試，RX 9070 的獨立測試尚待完成，不支援其他 GPU 架構。

---

## 快速上手

1. **下載並開啟 Spud Console**
   - 前往 [GitHub Releases](https://github.com/Potato-ClariST/Spud/releases/latest) 下載最新 Windows 版本。
   - **安裝程式（`.msi`）**：完成安裝後，從 Windows 開始功能表開啟 **Spud Console**。
   - **可攜版（`Portable.zip`）**：完整解壓縮整個封存檔，再開啟 `Spud-GUI.exe`（可先執行資料夾內的 `Check-GPU.cmd` 檢查 GPU 相容性）。
   - *備註：上述兩種發佈檔案目前均未經數碼簽署。*

2. **下載或開啟 GGUF 模型**
   - 在 **總覽** 頁面按 **下載模型**，選擇 **Muse Glimmer 1.5 30B · IQ3_XXS**（`10.38 GiB`）作為入門測試。
   - 查看 **來源及授權** 後，依次按 **加入下載清單**、**選擇資料夾** 及 **開始下載**。Spud 會從上游發佈來源下載並自動核對 SHA-256 校驗碼。
   - 如已有[支援的模型](docs/models.zh-HK.md)，可按 **開啟模型** 或直接將 `.gguf` 檔案拖放至視窗內。

3. **載入並啟動伺服器**
   - 切換至 **模型** 頁面，確認已選取剛下載的 GGUF 檔案，將設定保持為 **自動**，再按 **載入並啟動**。
   - 檔案驗證及首次自動調校可能需時數分鐘；調校結果會儲存在本機，供日後啟動直接沿用。

4. **開始對話或連接外部應用程式**
   - 回到 **總覽** 頁面並按 **瀏覽器對話**，試試向模型詢問三個晚餐主意。
   - 如要連接其他相容 OpenAI 的應用程式，可在 **總覽** 頁面複製 API 網址（詳見[相容 OpenAI 的 API](#相容-openai-的-api)）。

> [!NOTE]
> **退出 Spud：** 直接關閉主視窗不會停止推理伺服器，已啟用的網絡分享亦會保持運作。如要釋放記憶體，請在總覽按 **停止**；如要完全結束程式，請在 Windows 系統匣的 Spud 圖示上按右鍵並選擇 **停止伺服器並退出**。

### 從終端機啟動

在終端機執行 HIP 版 `spud.exe` 或輸入 `spud menu`，用數字選擇瀏覽器聊天或本機 API 伺服器、相容的 GPU、模型、上下文長度（64K、128K、256K、512K 或 1M）及連接埠。按 Enter 接受預設值，輸入 0 退出。實際可用的上下文長度取決於模型及可用記憶體。

文字生成可在選單或 Spud Console 的 **模型 → 草稿模型與 GGUF 附檔** 選擇相容的 **DFlash-2 草稿模型**。安裝版及便攜版均支援 Muse，Nano SWIM-S 為預覽功能。草稿模型需另外下載。如要使用視覺功能，請留空草稿模型欄位。[設定及 CLI 示例](docs/configuration.md#optional-dflash-2-draft-model)。

選單會列出上次聊天使用的模型，並搜尋目前目錄、程式所在目錄及兩者下的 `model` 和 `models` 子目錄。可用 **Browse** 選取其他位置的 GGUF 或 Spud 模型。請將所需的 PLE 檔放在模型旁邊。以 GGUF 啟動本機 API 時，可另行選擇 Muse 或 Nano 的視覺投影檔，以及 Nano 的 MTP 檔。預設不載入這些額外檔案。原有指令及重新導向輸入輸出的用法維持不變。

---

## 檢查更新

Spud 控制台和互動式 CLI 啟動時會自動查詢 GitHub Releases，預設為 **只限正式版**。在 **伺服器設定 → 啟動時檢查更新** 選擇 **正式版及 Beta**，即可同時接收預發佈版通知。選擇 **關閉** 會停用兩邊的更新檢查。按下更新提示可前往 GitHub 查看版本詳情，Spud 不會自動安裝更新。

CLI 可用 `spud updates --channel beta`、`spud updates --channel stable` 或 `spud updates --channel off` 更改設定。執行 `spud updates` 可[立即檢查](docs/configuration.md#release-channels)。

## 支援模型

Spud 對 **Qwen4** 進行了最深度優化（**支援**），其餘兩個模型系列目前列作 **預覽**。各模型系列的已測試量化版本、下載連結、參考記憶體規劃及設定細節已獨立分頁存放於 [`docs/models/`](docs/models.zh-HK.md)：

| 模型系列 | 支援程度 | 類型 | N-gram 表 | 專屬指南 |
| --- | --- | --- | --- | --- |
| **Qwen4 35B A3B** | **支援** *(推薦)* | MoE | 需要（`.spudple` — 下載或自行轉換） | [Qwen4 指南](docs/models/qwen4.zh-HK.md) |
| **Muse Glimmer 1.5 30B** | 預覽 | Dense | 不需要 | [Muse 指南](docs/models/muse.zh-HK.md) |
| **NemoChonk Nano 95B A7B** | 預覽 | MoE | 不需要 | [NemoChonk 指南](docs/models/nemochonk.zh-HK.md) |

完整支援模型索引及通用規則請參閱 [docs/models.zh-HK.md](docs/models.zh-HK.md)。

---

## 核心特色

- **原生 AMD `gfx1201` HIP 7 引擎** — 直接使用 Windows AMD 顯示卡驅動程式隨附的 HIP 執行時期，執行安裝版或可攜版時毋須另外安裝 ROCm 開發套件。
- **自動 RAM + VRAM 混合駐留規劃** — 自動估算模型權重、KV 快取及暫存空間；即使大型 MoE 模型超出 16 GB 顯存，亦可將部分權重駐留於系統 RAM，同時由 GPU 負責運算。
- **直接讀取 GGUF** — 毋須轉換即可直接載入支援的 GGUF 模型權重。若模型需要 n-gram 表，請透過工具／腳本（`spud-pack build-ple` 或 Spud Console 的 **建立附檔**）將其轉換為 Spud v2 分頁格式（`.spudple`），或下載已轉換的 n-gram 表。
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
| **系統 RAM** | 視模型大小及上下文容量而定。測試電腦配備 **64 GB RAM**。大型 MoE 模型需要充裕系統 RAM，載入前可先在 **模型 → 估算記憶體用量** 檢查。 |
| **磁碟空間** | 模型權重另行下載。建議為首選入門模型預留至少 **11 GiB** 可用空間，另計應用程式及暫存檔所需空間。 |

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
| 支援模型總覽與分頁指南 | [docs/models.zh-HK.md](docs/models.zh-HK.md) |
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
