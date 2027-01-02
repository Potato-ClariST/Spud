# Spud

**English** | [繁體中文 (香港)](README.zh-HK.md)

Spud is a local LLM inference engine and desktop console (**Spud Console**) for Windows, built natively for **AMD RDNA 4 (`gfx1201`)**. Download a supported GGUF model, launch an OpenAI-compatible local server, and start chatting in your browser without touching a terminal.

> [!IMPORTANT]
> **Hardware scope (v0.1.2):** Spud is built **only for AMD `gfx1201` GPUs**. It has been tested on **Radeon RX 9070 XT (16 GB)**; independent RX 9070 testing is pending. Other GPU architectures are unsupported.

---

## Quick Start

1. **Download and open Spud Console**
   - Get the latest Windows build from [GitHub Releases](https://github.com/Potato-ClariST/Spud/releases/latest).
   - **Installer (`.msi`)**: Install per user and open **Spud Console** from the Start menu.
   - **Portable (`Portable.zip`)**: Extract the entire archive and launch `Spud-GUI.exe`. (You can run `Check-GPU.cmd` inside the extracted folder first to verify GPU compatibility.)
   - *Note: Both release packages are currently unsigned.*

2. **Download or open a GGUF model**
   - On **Dashboard**, select **Get a model** and choose **Muse Glimmer 1.5 30B · IQ3_XXS** (`10.38 GiB`) as a quick first download.
   - Review **Source and license**, then select **Prepare download**, **Choose folder**, and **Start download**. Spud downloads from the upstream publisher and verifies SHA-256 checksums automatically.
   - Already have a [supported model](docs/models.md)? Select **Open model** or drag and drop a `.gguf` file onto the window.

3. **Load and start the server**
   - Open **Models**, verify that your GGUF file is selected, leave settings on **Auto**, and choose **Load and start**.
   - File verification and first-time automatic tuning can take several minutes; tuned profiles are saved locally for subsequent launches.

4. **Start chatting or connect your apps**
   - Return to **Dashboard** and choose **Open browser Chat**. Try asking for three ideas for dinner.
   - To connect an external OpenAI-compatible client, copy the API address from **Dashboard** (see [OpenAI-Compatible API](#openai-compatible-api)).

> [!NOTE]
> **Exiting Spud:** Closing the console window keeps the inference server (and any enabled network sharing) running in the background. To release memory, click **Stop** on the dashboard. To exit completely, right-click the Spud icon in the Windows system tray and choose **Stop server and exit**.

### Launch from a terminal

Run the HIP build of `spud.exe` in a terminal, or use `spud menu`. Enter a number to select browser chat or a local API server, a compatible GPU, a model, context length (64K, 128K, 256K, 512K or 1M) and port. Press Enter for the displayed default or 0 to exit. The model and available memory determine which contexts will fit.

For text generation, choose a matching **DFlash-2 draft model** in the menu or under **Models → Draft model and GGUF companions** in Console. Both packages support Muse and offer Nano SWIM-S in preview. [Setup and CLI examples](docs/configuration.md#optional-dflash-2-draft-model).

The menu lists the last chat model and looks for GGUF and Spud packs in the current and executable directories and their `model` and `models` subfolders. Use **Browse** for other locations. Keep required PLE files beside the model. For a local GGUF API server you can also select an external vision projector for Muse or Nano and an optional Nano MTP file. These companions are opt-in. Existing commands and redirected no-argument invocations keep their usual behavior.

---

## Checking for updates

Spud Console and the interactive CLI check GitHub Releases at startup. The default is **Stable only**. In **Server settings → Check for updates at startup**, choose **Stable and Beta** to include pre-releases, or **Off** to disable checks for both. Select the update notice to open the release on GitHub. Spud never installs updates automatically.

In the CLI, use `spud updates --channel beta`, `spud updates --channel stable` or `spud updates --channel off`. Run `spud updates` to [check now](docs/configuration.md#release-channels).

## Supported Models

Spud is **most deeply optimized for Qwen4** (**Supported**); the other listed model families are currently in **Preview**. Per-model quantizations, download links, memory plans, and setup notes live in separate guides under [`docs/models/`](docs/models.md):

| Model Family | Support Level | Type | N-gram Table | Guide |
| --- | --- | --- | --- | --- |
| **Qwen4 35B A3B** | **Supported** *(Recommended)* | MoE | Required (`.spudple` — download or convert) | [Qwen4 guide](docs/models/qwen4.md) |
| **Muse Glimmer 1.5 30B** | Preview | Dense | Not required | [Muse guide](docs/models/muse.md) |
| **NemoChonk Nano 95B A7B** | Preview | MoE | Not required | [NemoChonk guide](docs/models/nemochonk.md) |

See [docs/models.md](docs/models.md) for the full supported-model index and general rules.

---

## Highlights

- **Native AMD `gfx1201` HIP 7 engine** — Runs directly on the Windows AMD graphics driver's HIP runtime with no separate ROCm development SDK required for packaged builds.
- **Automatic RAM + VRAM residency planning** — Budgets weights, KV cache, and scratch space automatically so large MoE models that exceed 16 GB VRAM keep overflow weights in system RAM while computing on the GPU.
- **Direct GGUF loading** — Reads supported GGUF weights directly without conversion. For models that use an n-gram table, convert the table to Spud v2 format (`.spudple`) via script/tool (`spud-pack build-ple` or **Build PLE** in Spud Console), or download the pre-converted n-gram table.
- **Desktop Console with zero-CLI setup** — Includes a built-in model catalog and SHA-256 verified downloader, memory estimator, file verifier, automatic first-run tuning (**Auto**), live throughput and memory dashboard, light/dark themes, English & Traditional Chinese (`zh-HK`) UI, and system tray background serving.
- **Browser Chat & OpenAI-compatible API** — Open the built-in browser chat in one click or point external AI apps to `http://127.0.0.1:14938/v1` with optional LAN/Tailscale sharing and API key protection.
- **Model-aware speculative decoding** — Supports optional speculative decoding paths (such as MTP and prompt lookup on supported models) to accelerate generation.

---

## System Requirements

| Component | Requirement |
| --- | --- |
| **GPU** | AMD `gfx1201` — Radeon RX 9070 XT (16 GB) tested; independent RX 9070 testing is pending. Other architectures are unsupported. |
| **OS & CPU** | Windows 11 x64, CPU with AVX2 support, .NET Framework 4.8 or later. |
| **Graphics Driver** | AMD driver providing a compatible HIP 7 runtime (tested with AMD driver `32.0.32029.2010` / HIP runtime `71726434`). |
| **System RAM** | Depends on model and context length. The test system has **64 GB RAM**. Large MoE models require substantial system RAM—use **Models → Estimate memory** before loading. |
| **Disk Space** | Model weights are downloaded separately. Allow at least **11 GiB** free space for the suggested starter model, plus room for the app and temporary files. |

---

## OpenAI-Compatible API

Once a model is running in Spud Console, any OpenAI-compatible client can connect to it:

| Field | Value |
| --- | --- |
| **Base URL** | Displayed on **Dashboard**, typically `http://127.0.0.1:14938/v1` *(standalone `spud serve` defaults to port `8081`)* |
| **Model ID** | Returned by `GET /v1/models` |
| **API Key** | Local loopback access is key-free by default. When required, use **Copy key** under **Server settings** *(auto-generated keys rotate on restart)* |

Supported endpoints include `POST /v1/chat/completions` (JSON and streaming), `GET /v1/models`, and `GET /health`.

By default, the server listens only on `127.0.0.1`. LAN and Tailscale access are opt-in—please review [SECURITY.md](SECURITY.md) before exposing the server beyond your machine. For full API setup and troubleshooting, see [docs/api.md](docs/api.md).

---

## Architecture & Building from Source

Spud is organized as a Rust workspace paired with a Windows desktop console and custom HIP kernels:

- [`tools/spud-gui`](tools/spud-gui) — Windows WPF desktop console (**Spud Console**) that manages downloads, verification, memory planning, and worker lifecycle.
- [`crates/spud`](crates/spud) — Resident inference engine, HTTP/OpenAI server, CLI (`spud`), and `gfx1201` HIP kernels.
- [`crates/spud-gguf`](crates/spud-gguf), [`crates/spud-format`](crates/spud-format), [`crates/spud-reference`](crates/spud-reference) — GGUF shard reader, model family/encoding registry, weight readers, and scalar reference oracle.
- [`crates/spud-chat`](crates/spud-chat) & [`crates/spud-control`](crates/spud-control) — Tokenization, chat templating, and worker control protocol.

### Quick developer verification (CPU)

With stable Rust (`rustfmt`, `clippy`), Python 3.12, and Git installed:

```powershell
cargo fmt --all --check
cargo clippy --workspace --exclude spud-hip-smoke --locked --all-targets -- -D warnings
cargo test --workspace --exclude spud-hip-smoke --locked
python -B scripts/rust_notices.py --check
python -B scripts/project_docs.py --check
python -B scripts/review_source.py --public
```

For full Windows HIP builds (`Spud.cmd` / `Build-SpudPortable.ps1`), ROCm SDK setup, and release verification, see [DEVELOPMENT.md](DEVELOPMENT.md).

---

## Documentation & Support

| Topic | Document |
| --- | --- |
| Supported models & per-model guides | [docs/models.md](docs/models.md) |
| Configuration & Auto tuning | [docs/configuration.md](docs/configuration.md) |
| OpenAI API connection | [docs/api.md](docs/api.md) |
| Troubleshooting | [docs/troubleshooting.md](docs/troubleshooting.md) |
| Engine architecture | [docs/architecture.md](docs/architecture.md) |
| Benchmarks & validation rules | [docs/benchmarks.md](docs/benchmarks.md) |
| Developer source map | [docs/current.md](docs/current.md) |
| Build & release guide | [DEVELOPMENT.md](DEVELOPMENT.md) |
| Release notes | [CHANGELOG.md](CHANGELOG.md) |
| Contributing | [CONTRIBUTING.md](CONTRIBUTING.md) |
| Getting help & reporting issues | [SUPPORT.md](SUPPORT.md) |
| Security & privacy | [SECURITY.md](SECURITY.md) |

---

## License

Spud is licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) and [THIRD_PARTY.md](THIRD_PARTY.md) for attribution and third-party license notices.
