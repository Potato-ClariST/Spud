# Settings

Start with **Auto** in **Models**. Spud checks available memory and can save tuning results for later runs. To change models or settings, let the current answer finish and choose **Stop** first.

- **Context** sets how much text the model can keep in view. A smaller context leaves more room for weights. A 32K setting means 32,768 tokens.
- **Manual checks and tuning** lets you estimate memory, verify files or run tuning separately. Manual overrides can bypass automatic tuning.
- **Model Placement** shows where the engine stores the weights. Windows, temporary buffers and the conversation cache need additional memory. Seeing weights in RAM is normal.
- **Server settings** lets you change the language, port and access rules. Keep access local unless you intend to share the server. Review [privacy and network settings](../SECURITY.md) first.

With Qwen4, leave **Auto** on for long conversations. When loading an MTP-2 model with a Q8 cache, Spud can keep part of the conversation cache in RAM using BasinKV. This frees video memory for more model weights. Spud checks the selected context size and available memory at load time and keeps the same layout for short and long questions. A fixed GPU expert count keeps the cache on the GPU.

## Optional DFlash-2 draft model

The Windows packages include DFlash-2. A separate, compatible draft GGUF proposes tokens for the main model to verify. Results depend on the task, available memory and how often the main model accepts the proposals.

1. Stop the server. Open the main model in **Models**.
2. Expand **Draft model and GGUF companions**. Browse for a matching **DFlash-2 draft model**. Use a Muse Glimmer draft for Muse or a Nano SWIM-S draft for Nano (preview). Do not select the main weights again. Draft files are not included.
3. Leave speculation and KV on **Auto**. Clear the vision projector and Nano MTP fields. Use **Estimate memory** before starting if memory is tight. Clear the draft field to restore normal operation. Switching the main model also clears the draft.

Run `spud menu` in a terminal and select **DFlash-2 GGUF** at the draft prompt. The picker lists matching files beside the model and in `DFlash2` or `drafts` directories. Choose **Browse** for a different path. Example commands for the same Muse model:

```powershell
spud chat "D:\Models\Muse.gguf" --dflash2 "D:\Models\dflash-Muse.gguf" --ctx 64K
spud serve --model "D:\Models\Muse.gguf" --dflash2 "D:\Models\dflash-Muse.gguf" --ctx 65536
```

Browser chat remembers the draft when reopening the last setup. Supply the main model explicitly without `--dflash2` to start without the saved draft. DFlash-2 is text-only. The normal Qwen4 path keeps its existing defaults.

To release memory, choose **Stop**. To close the app as well, choose **Stop server and exit** from its system tray menu.

## Release channels

Spud Console and the CLI share `%LOCALAPPDATA%\Spud\Desktop\updates.json`. Changes in **Server settings** take effect immediately. The CLI commands below save the preference without contacting GitHub.

| Command | Releases to include |
| --- | --- |
| `spud updates --channel stable` | Published stable releases only (default) |
| `spud updates --channel beta` | Stable releases and pre-releases, including previews and release candidates |
| `spud updates --channel off` | Disable checks until a channel is selected |

Choose **Check now** or run `spud updates` to refresh the selected channel. Use `spud updates --json` for structured output. Spud compares semantic versions in the 100 most recent GitHub releases. It skips drafts, invalid tags and versions at or below the installed version. GitHub's pre-release flag and version suffixes such as `-beta.2` both count as pre-releases.

Interactive CLI launches check in the background and reuse release tags for 15 minutes. A short command can wait up to one second at exit for a notice on stderr. Redirecting stderr, using `--help` or `--version`, or setting `SPUD_NO_UPDATE_CHECK=1` skips the automatic check. The environment variable also skips the Console startup check. Network errors do not prevent normal use.
