using System;
using System.Diagnostics;
using System.IO;
using System.Threading.Tasks;
using System.Windows;
using Forms = System.Windows.Forms;

namespace SpudGui
{
    internal sealed partial class Shell
    {
        Action<Shell> onClosed;

        // Closing releases the whole window, its polling timer and hardware counters.
        // In the tray we only need a handle to the worker and an exit notification.
        internal sealed class Tray : IDisposable
        {
            readonly Application app;
            readonly Func<Shell> create;
            string statePath;
            readonly System.Drawing.Icon icon;
            readonly Forms.NotifyIcon tray;
            readonly Forms.ContextMenu menu;
            Process worker;
            bool stopping, exiting, notified;
            internal Shell Window { get; private set; }
            internal Func<bool> Confirm = () => MessageBox.Show(
                L.T("停止伺服器並退出 Spud？處理中及排隊的請求將會中斷。",
                    "Stop the server and exit Spud? This interrupts active and queued requests."),
                "Spud", MessageBoxButton.YesNo, MessageBoxImage.Warning, MessageBoxResult.No) == MessageBoxResult.Yes;

            internal Tray(Application app, Func<Shell> create, bool notify = true)
            {
                this.app = app;
                this.create = create;
                notified = !notify;
                icon = System.Drawing.Icon.ExtractAssociatedIcon(typeof(Shell).Assembly.Location);
                menu = new Forms.ContextMenu();
                menu.MenuItems.Add("", delegate { Open(null); }).DefaultItem = true;
                menu.MenuItems.Add("-");
                menu.MenuItems.Add("", async delegate { await StopAndExit(); });
                tray = new Forms.NotifyIcon { Icon = icon, ContextMenu = menu };
                tray.MouseDoubleClick += delegate(object sender, Forms.MouseEventArgs e) {
                    if (e.Button == Forms.MouseButtons.Left) Open(null);
                };
            }

            internal void Open(string file)
            {
                if (stopping || exiting) return;
                if (Window != null) {
                    if (Window.window.WindowState == WindowState.Minimized) Window.window.WindowState = WindowState.Normal;
                    Window.window.Activate();
                    return;
                }
                // Use the normal PID, start time and executable checks on every reconnect.
                var shell = create();
                if (file != null && shell.CanConfigure) shell.OpenFile(file);
                ReleaseWorker();
                Window = shell;
                app.MainWindow = shell.window;
                shell.onClosed = Closed;
                shell.window.Show();
            }

            void Closed(Shell shell)
            {
                Window = null;
                app.MainWindow = null;
                if (shell.server == null) {
                    Exit();
                    return;
                }
                statePath = shell.StatePath;
                worker = shell.server;
                shell.server = null;
                if (worker.HasExited) { Exit(); return; }
                menu.MenuItems[0].Text = L.T("開啟 Spud 控制台", "Open Spud Console");
                menu.MenuItems[2].Text = L.T("停止伺服器並退出", "Stop server and exit");
                tray.Text = L.T("Spud 伺服器 · 按右鍵管理", "Spud server · Right-click to manage");
                tray.Visible = true;
                worker.Exited += WorkerExited;
                try { worker.EnableRaisingEvents = true; }
                catch (InvalidOperationException) {
                    // The worker may have exited between the check and opening its wait handle.
                    if (!worker.HasExited) throw;
                    Exit();
                    return;
                }
                if (!notified) {
                    notified = true;
                    tray.ShowBalloonTip(4000, "Spud", L.T("伺服器仍在運行。按右鍵可停止伺服器，連按兩下可重開控制台。",
                        "Server still running. Right-click to stop it or double-click to reopen the console."), Forms.ToolTipIcon.Info);
                }
            }

            void WorkerExited(object sender, EventArgs args)
            {
                app.Dispatcher.BeginInvoke(new Action(delegate {
                    if (worker == sender && !stopping) Exit();
                }));
            }

            internal async Task StopAndExit()
            {
                if (worker == null || stopping || exiting) return;
                stopping = true;
                try {
                    if (Confirm()) await StopProcess(worker);
                } catch (Exception e) {
                    MessageBox.Show(e.GetBaseException().Message, "Spud", MessageBoxButton.OK, MessageBoxImage.Error);
                } finally {
                    stopping = false;
                    if (worker != null && worker.HasExited) Exit();
                }
            }

            void Exit()
            {
                if (exiting) return;
                exiting = true;
                if (worker != null) {
                    try { File.Delete(statePath); }
                    catch (IOException) { } // The next launch also removes stale identities.
                    catch (UnauthorizedAccessException) { }
                }
                ReleaseWorker();
                app.Shutdown();
            }

            void ReleaseWorker()
            {
                tray.Visible = false;
                if (worker == null) return;
                worker.Exited -= WorkerExited;
                worker.Dispose();
                worker = null;
            }

            public void Dispose()
            {
                ReleaseWorker();
                tray.Dispose();
                menu.Dispose();
                icon.Dispose();
            }
        }
    }
}
