using System;
using System.Diagnostics;
using System.IO;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Windows.Controls;

namespace SpudGui
{
    internal sealed partial class Shell
    {
        sealed class UpdateResult
        {
            public string channel { get; set; }
            public Release update { get; set; }
        }
        sealed class Release
        {
            public string tag { get; set; }
            public bool prerelease { get; set; }
        }

        static readonly string[] Channels = { "stable", "beta", "off" };
        string UpdateFile { get { return Path.Combine(home, "updates.json"); } }
        CancellationTokenSource updateCheck;
        Release available;
        bool updateFailed, checkedUpdates;

        int savedChannel = -1;

        // The CLI shares this file. Refresh without writing or starting a check.
        void RefreshChannel()
        {
            int saved = 0;
            try {
                if (File.Exists(UpdateFile)) {
                    string mode = new JavaScriptSerializer().Deserialize<string>(File.ReadAllText(UpdateFile));
                    saved = Array.IndexOf(Channels, mode);
                    if (saved < 0) throw new InvalidDataException();
                }
            } catch (Exception) {
                saved = 2;
                Status(L.T("無法讀取更新設定，已暫停檢查。", "Could not read update settings. Checks paused."), true);
            }
            if (saved == savedChannel) return;
            if (updateCheck != null) updateCheck.Cancel();
            updateCheck = null;
            available = null;
            checkedUpdates = false;
            savedChannel = saved;
            Ui<ComboBox>("UpdateChannel").SelectedIndex = saved;
            DisplayUpdate();
        }

        void InitUpdates()
        {
            Ui<TextBlock>("InstalledVersion").Text = "Spud   /   v" + typeof(Shell).Assembly.GetName().Version.ToString(3);
            var choices = Ui<ComboBox>("UpdateChannel");
            RefreshChannel();
            window.Activated += delegate { RefreshChannel(); };
            choices.DropDownOpened += delegate { RefreshChannel(); };
            Localize(DisplayUpdate);
            choices.SelectionChanged += async delegate {
                if (choices.SelectedIndex == savedChannel) return;
                try {
                    SaveLocal(UpdateFile, Channels[choices.SelectedIndex]);
                    savedChannel = choices.SelectedIndex;
                } catch (Exception e) {
                    choices.SelectedIndex = savedChannel;
                    Status(e.Message, true);
                    return;
                }
                await CheckUpdates();
            };
            Button("CheckUpdates").Click += async delegate { await CheckUpdates(); };
            Button("OpenRelease").Click += delegate {
                RefreshChannel();
                if (available == null) return;
                string url = "https://github.com/Potato-ClariST/Spud/releases/tag/" + available.tag;
                try { Process.Start(new ProcessStartInfo(url) { UseShellExecute = true }); }
                catch (Exception e) { Status(e.Message, true); }
            };
            window.Loaded += async delegate {
                if (Environment.GetEnvironmentVariable("SPUD_NO_UPDATE_CHECK") == null) await CheckUpdates();
            };
            window.Closed += delegate { if (updateCheck != null) updateCheck.Cancel(); };
        }

        async Task CheckUpdates()
        {
            RefreshChannel();
            if (updateCheck != null) updateCheck.Cancel();
            available = null;
            checkedUpdates = true;
            updateFailed = false;
            int index = Ui<ComboBox>("UpdateChannel").SelectedIndex;
            if (index == 2) {
                updateCheck = null;
                DisplayUpdate();
                return;
            }
            using (var request = new CancellationTokenSource(TimeSpan.FromSeconds(10))) {
                updateCheck = request;
                DisplayUpdate();
                try {
                    string json = await Tool("spud.exe", new[] { "updates", "--json" }, request.Token);
                    if (closed || request != updateCheck) return;
                    RefreshChannel();
                    if (request != updateCheck) return;
                    var result = new JavaScriptSerializer().Deserialize<UpdateResult>(json);
                    if (result.channel != Channels[index] || (result.update != null &&
                        !Regex.IsMatch(result.update.tag, @"\Av?[0-9][0-9A-Za-z.+-]{0,127}\z")))
                        throw new InvalidDataException();
                    available = result.update;
                } catch (Exception) {
                    if (request == updateCheck) updateFailed = true;
                } finally {
                    if (request == updateCheck) {
                        updateCheck = null;
                        if (!closed) DisplayUpdate();
                    }
                }
            }
        }

        void DisplayUpdate()
        {
            bool off = Ui<ComboBox>("UpdateChannel").SelectedIndex == 2;
            Button("CheckUpdates").IsEnabled = !off && updateCheck == null;
            Show("OpenRelease", available != null);
            string message;
            if (off) message = L.T("已關閉更新檢查。", "Update checks are off.");
            else if (!checkedUpdates) message = L.T("尚未檢查更新。", "Updates have not been checked.");
            else if (updateCheck != null) message = L.T("正在檢查 GitHub…", "Checking GitHub…");
            else if (updateFailed) message = L.T("暫時無法檢查更新，請稍後再試。", "Could not check for updates. Try again later.");
            else if (available == null) message = L.T("此頻道沒有更新版本。", "No newer version on this channel.");
            else {
                message = "Spud " + available.tag + (available.prerelease
                    ? L.T(" 預發佈版已推出", " pre-release is available")
                    : L.T(" 正式版已推出", " stable release is available"));
                Ui<TextBlock>("ReleaseLabel").Text = message + L.T("　前往 GitHub 查看 ↗", "    View on GitHub ↗");
            }
            Ui<TextBlock>("UpdateStatus").Text = message;
        }
    }
}
