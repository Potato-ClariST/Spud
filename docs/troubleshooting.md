# Troubleshooting

| Symptom | Try this |
| --- | --- |
| GPU or HIP error | Use a gfx1201 card. In the portable folder, run `Check-GPU.cmd` before downloading a model. Update the [AMD graphics driver](https://www.amd.com/en/support/download/drivers.html) and restart Windows. Avoid third-party DLL downloads. |
| Download interrupted | Leave Spud open and choose **Start download** again. Resume requires a compatible server and a known checksum in the same session. Use a new folder if a previous file is in the way. |
| Model verification failed | Check the exact [model and companion files](models.md). Keep every numbered part together. In **Models**, run **Verify model files**. |
| Startup appears stuck | The first run can take several minutes. If the tuning round stops advancing, choose **Stop**, clear startup tuning in **Models** and try **Load and start** again. |
| Insufficient memory | Close other GPU apps, lower context and run **Estimate memory**. Try the smaller Muse download. |
| Server still running | Look in the hidden system tray icons. Double-click Spud to reopen it or right-click and choose **Stop server and exit**. |

The test system used AMD driver 32.0.32029.2010 with HIP runtime 71726434. The application uses the driver runtime and ships without a development SDK.

[Report a problem](../SUPPORT.md)
