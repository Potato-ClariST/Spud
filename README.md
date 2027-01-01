# Spud

Run a local AI chat or connect your AI apps to a model on Windows. Spud v0.1.0 is built **only for AMD gfx1201**. You can download a supported GGUF and start chatting from Spud Console without opening a terminal.

## Before you download

- **GPU** — Radeon RX 9070 XT (16 GB) tested. Independent RX 9070 testing is pending. Other GPU architectures are unsupported.
- **PC** — Windows 11 x64, AVX2 processor, .NET Framework 4.8 or later and an AMD driver with a compatible HIP 7 runtime. The test PC has 64 GB RAM.
- **Model** — Weights are separate. Allow at least 11 GiB of free disk space for the suggested first download, plus room for the app and temporary files.

## Start your first chat

1. [Download Spud for Windows](https://github.com/Potato-ClariST/Spud/releases/latest). Choose the **.msi** installer and open **Spud Console** from Start. For a portable copy, extract the entire **Portable.zip** and open **Spud-GUI.exe**. Both downloads are unsigned.
2. On **Dashboard**, select **Get a model** and choose **Muse Glimmer 1.5 30B · IQ3_XXS** (10.38 GiB). Review **Source and license**, then select **Prepare download**, **Choose folder** and **Start download**. Already have a [supported model](docs/models.md)? Choose **Open model** or drop your GGUF into the window.
3. In **Models**, check that the downloaded GGUF is selected, leave the settings on **Auto** and choose **Load and start**. File checks and first-time tuning can take several minutes.
4. On **Dashboard**, choose **Open browser Chat**. Try asking for three ideas for dinner. To use another app, [copy the API address](docs/api.md).

**To quit**, right-click the Spud icon in the Windows system tray and choose **Stop server and exit**. Closing the window leaves a running server and any network sharing active.

## Help

[Models and Qwen4 companion files](docs/models.md) · [Settings](docs/configuration.md) · [Troubleshooting](docs/troubleshooting.md) · [Report a problem](SUPPORT.md)

Spud reads supported GGUF weights directly and also opens Spud v2 packs. Qwen4 still uses a Spud v2 `.spudple` file for the Engram n-gram table. Model compatibility depends on the architecture and quantization.

[Build from source](DEVELOPMENT.md) · [Security and privacy](SECURITY.md) · [Apache 2.0](LICENSE) · [Third-party notices](THIRD_PARTY.md)
