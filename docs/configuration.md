# Settings

Start with **Auto** in **Models**. Spud checks available memory and can save tuning results for later runs. To change models or settings, let the current answer finish and choose **Stop** first.

- **Context** sets how much text the model can keep in view. A smaller context leaves more room for weights. A 32K setting means 32,768 tokens.
- **Manual checks and tuning** lets you estimate memory, verify files or run tuning separately. Manual overrides can bypass automatic tuning.
- **Model Placement** shows where the engine stores the weights. Windows, temporary buffers and the conversation cache need additional memory. Seeing weights in RAM is normal.
- **Server settings** lets you change the language, port and access rules. Keep access local unless you intend to share the server. Review [privacy and network settings](../SECURITY.md) first.

To release memory, choose **Stop**. To close the app as well, choose **Stop server and exit** from its system tray menu.
