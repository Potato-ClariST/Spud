using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Markup;
using System.Windows.Media;
using Microsoft.Win32;

[assembly: AssemblyTitle("Spud GUI")]
[assembly: System.Runtime.Versioning.TargetFramework(".NETFramework,Version=v4.8")]
[assembly: AssemblyVersion("0.1.2.0")]

namespace SpudGui
{
    internal sealed partial class Shell
    {
        internal readonly Window window;
        readonly string home;
        readonly string bin;
        Process server;
        int port;
        string key;
        bool closed;
        bool initializing = true;
        readonly List<string> startupWarnings = new List<string>();
        string page;
        readonly string[] pages = { "Dashboard", "Stats", "Home", "Downloads", "Import", "Jobs", "General" };
        string planJson;
        int planExit;
        string lastPlanMessage;

        void Heading()
        {
            string[] titles = L.English ? new[] { "Dashboard", "Requests", "Models", "Downloads", "Convert GGUF", "Tasks", "Server settings" }
                : new[] { "總覽", "請求", "模型", "下載", "轉換 GGUF", "工作清單", "伺服器設定" };
            for (int n=0;n<pages.Length;n++) Ui<TextBlock>(pages[n]+"Label").Text=titles[n];
            int i = Array.IndexOf(pages, page);
            Ui<TextBlock>("Heading").Text = titles[i];

        }

        [STAThread]
        public static int Main(string[] args)
        {
            try {
                RenderOptions.ProcessRenderMode = System.Windows.Interop.RenderMode.SoftwareOnly;
                string sid = System.Security.Principal.WindowsIdentity.GetCurrent().User.Value;
                bool first;
                using (var show = new EventWaitHandle(false, EventResetMode.AutoReset, @"Local\SpudConsole-Show-" + sid))
                using (var single = new Mutex(true, @"Local\SpudConsole-" + sid, out first)) {
                    if (!first) { show.Set(); return 0; }
                    var app = new Application { ShutdownMode = ShutdownMode.OnExplicitShutdown };
                    string local = Environment.GetEnvironmentVariable("LOCALAPPDATA") ?? Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
                    using (var tray = new Tray(app, () => new Shell(AppDomain.CurrentDomain.BaseDirectory,
                        Path.Combine(LocalPath(local), "Spud", "Desktop")))) {
                        tray.Open(FirstModel(args));
                        var listener = ThreadPool.RegisterWaitForSingleObject(show, delegate {
                            app.Dispatcher.BeginInvoke(new Action(() => tray.Open(null)));
                        }, null, Timeout.Infinite, false);
                        try { return app.Run(); }
                        finally { listener.Unregister(null); }
                    }
                }
            } catch (Exception ex) {
                MessageBox.Show(ex.GetBaseException().Message, "Spud", MessageBoxButton.OK, MessageBoxImage.Error);
                return 1;
            }
        }

        internal Shell(string binaries, string folder)
        {
            bin = binaries;
            home = folder;
            using (var stream = typeof(Shell).Assembly.GetManifestResourceStream("Main.xaml"))
                window = (Window)XamlReader.Load(stream);
            window.Height = Math.Min(window.Height, SystemParameters.WorkArea.Height);
            InitAppearance();
            InitUpdates();
            InitApi();
            Button("QuickModel").Click += delegate {
                Go("Home");
                if (CanConfigure && String.IsNullOrWhiteSpace(Ui<TextBox>("Model").Text)) BrowseModel();
            };
            Button("QuickLoad").Click += delegate {
                if (String.IsNullOrWhiteSpace(Ui<TextBox>("Model").Text)) { Go("Downloads"); return; }
                Run("Start", L.T("正在啟動…", "Starting…"), Start);
            };
            Button("Restart").Click += delegate { if (ConfirmStop()) Run("Restart", L.T("正在重新啟動…","Restarting…"), Restart); };
            for (int i = 0; i < pages.Length; i++) {
                string section = pages[i];
                Button(section + "Nav").Click += delegate { Go(section); };
            }
            Button("Browse").Click += delegate { BrowseModel(); };
            Button("Cancel").Click += delegate { CancelJob(ForegroundJob); };
            Button("Unload").Click += delegate { if (ConfirmStop()) Run("Unload", L.T("正在卸載模型…", "Unloading model…"), Stop); };
            Button("Plan").Click += delegate {
                Run("Plan", L.T("正在讀取模型目錄與硬件預算…", "Checking model and memory…"), async token => { await Preflight(token); });
            };
            Button("Verify").Click += delegate {
                Run("Verify", L.T("正在逐一驗證張量及附檔，可能需要數分鐘…", "Verifying tensors and companion files. This may take a few minutes…"), async token => {
                    string model = ModelPath();
                    if (IsGguf(model)) {
                        var args = ModelArgs("verify");
                        var result = await Tool("spud.exe", args.ToArray(), token);
                        var fields = new System.Web.Script.Serialization.JavaScriptSerializer().Deserialize<Dictionary<string,object>>(result);
                        Remember();
                        Status(L.T("已驗證模型檔案。來源指紋 ", "Model files verified. Source fingerprint ") + fields["fingerprint"]);
                        return;
                    }
                    await Tool("spud-pack.exe", new[] { "verify", "--model", model }, token);
                    Remember();
                    Status(L.T("模型及附檔已通過完整驗證。", "Model and companion files verified."));
                });
            };
            Button("Tune").Click += delegate { Run("Tune", "", Tune); };
            Button("Start").Click += delegate { Run("Start", L.T("正在檢查啟動條件…", "Checking startup requirements…"), Start); };
            InitDirectModel();
            Ui<TextBox>("Model").TextChanged += delegate { foreach (string id in new[]{"PagedPle","Projector","Draft","DFlash"}) Ui<TextBox>(id).Clear(); Invalidate(); };
            var context = Ui<ComboBox>("Context");
            // Disable WPF prefix completion so typing 64 does not turn it into 64K.
            // With completion off, WPF leaves the old preset selected on edits.
            bool clearingPreset = false;
            context.AddHandler(TextBox.TextChangedEvent, new TextChangedEventHandler(delegate(object sender, TextChangedEventArgs e) {
                if (clearingPreset) return;
                var editor = e.OriginalSource as TextBox;
                var preset = context.SelectedItem as ComboBoxItem;
                if (editor != null && preset != null && editor.Text != (string)preset.Content) {
                    string typed = editor.Text;
                    int caret = editor.SelectionStart;
                    clearingPreset = true;
                    try {
                        context.SelectedIndex = -1;
                        context.Text = typed;
                        editor.Select(caret, 0);
                    } finally { clearingPreset = false; }
                }
                Invalidate();
            }), true);
            foreach (string field in new [] { "Threads", "Experts", "Tile", "Vram" })
                Ui<TextBox>(field).TextChanged += delegate { Invalidate(); };
            Button("Defaults").Click += delegate {
                Ui<ComboBox>("Cache").SelectedIndex = Ui<ComboBox>("Spec").SelectedIndex = 0;
                Ui<CheckBox>("StartupTune").IsChecked = true;
                Ui<ComboBox>("Context").SelectedIndex = 0;
                Ui<ComboBox>("Context").Text = L.T("自動", "Auto");
                foreach (string field in new [] { "Threads", "Experts", "Tile", "Vram" }) Ui<TextBox>(field).Clear();
            };
            window.AllowDrop = true;
            window.PreviewDragOver += delegate(object s, DragEventArgs e) {
                e.Effects = CanConfigure && e.Data.GetDataPresent(DataFormats.FileDrop)
                    ? DragDropEffects.Copy : DragDropEffects.None;
                e.Handled = true;
            };
            window.PreviewDrop += delegate(object s, DragEventArgs e) {
                e.Handled = true;
                var files = e.Data.GetData(DataFormats.FileDrop) as string[];
                if (files != null && files.Length != 0 && CanConfigure) OpenFile(FirstModel(files));
            };
            InitJobs();
            InitImport();
            InitDownloads();
            Go("Dashboard");
            try {
                string last = Path.Combine(home, "recent.txt");
                if (File.Exists(last)) Ui<TextBox>("Model").Text = File.ReadAllText(last);
            } catch (Exception e) { Status(e.Message, true); }
            if (!File.Exists(Path.Combine(bin, "spud.exe"))) Status(L.T("找不到 spud.exe。請使用包含引擎的完整資料夾。", "Missing spud.exe. Open the folder containing the engine."), true);
#if SPUD_PORTABLE
            if (!File.Exists(Path.Combine(Environment.SystemDirectory, "amdhip64_7.dll")))
                Status(Plan.Failure(1, "amdhip64_7.dll"), true);
#endif
            InitConsole();
            initializing = false;
            Refresh();
            if (startupWarnings.Count > 0) Status(String.Join("  ", startupWarnings), true);
        }

        internal T Ui<T>(string name) where T : FrameworkElement
        {
            var element = window.FindName(name) as T;
            if (element == null) throw new InvalidDataException("Missing GUI element " + name);
            return element;
        }

        Button Button(string name) { return Ui<Button>(name); }
        internal static Brush ColorOf(string color) { return (Brush)new BrushConverter().ConvertFromString(color); }
        void Show(string name, bool visible) { Ui<FrameworkElement>(name).Visibility = visible ? Visibility.Visible : Visibility.Collapsed; }
        void Go(string next)
        {
            bool changed = page != next;
            page = next;
            foreach (string id in pages) {
                bool on = id == next;
                Show(id + "Page", on);

                var nav = Button(id + "Nav");
                if (on) nav.SetResourceReference(Control.BackgroundProperty, "Active");
                else nav.ClearValue(Control.BackgroundProperty);
            }
            Heading();
            if (next == "General") {
                if (server == null) FindNetworks();
                RefreshApi();
                Ui<ScrollViewer>("GeneralPage").ScrollToTop();
            }
            RefreshJobs();
            if (changed && !initializing && operation == null) {
                var job = ForegroundJob;
                Status(job == null ? "" : JobState(job) + "  " + job.Detail);
            }
        }

        void RefreshLanguage()
        {
            Heading();
            shown=-1;
            if (server==null) ResetMonitor();
            ModelHint();
            Refresh();
            if (planJson != null) {
                bool showMessage = Ui<TextBlock>("Status").Text == lastPlanMessage;
                DisplayPlan(Plan.Parse(planJson, planExit), showMessage);
            } else EmptyPlan();
            if (ForegroundJob == null && Ui<TextBlock>("Status").Text != lastPlanMessage) Status("");
        }

        void Refresh()
        {
            bool busy = operation != null, online = server != null, idle = CanConfigure;
            bool selected = !String.IsNullOrWhiteSpace(Ui<TextBox>("Model").Text);
            Ui<FrameworkElement>("ModelForm").IsEnabled = idle;
            Show("Locked",online);
            Ui<ScrollViewer>("ImportPage").IsEnabled = idle;
            if (setDownloadEnabled != null) setDownloadEnabled(!busy && downloadJob == null);
            foreach (string name in new[] { "Plan", "Verify", "Start", "Tune" }) Button(name).IsEnabled = selected;
            Button("Start").IsEnabled = selected && !recoveryBlocked;
            Button("InspectProfile").IsEnabled = selected;
            Button("ImportNav").IsEnabled = idle;
            Button("DownloadsNav").IsEnabled = !busy;
            Button("Unload").IsEnabled = Button("Restart").IsEnabled = !busy;
            Show("Unload", online);
            Show("Restart", online && port > 0);
            string selectedName = Ui<TextBox>("Model").Text.Trim();
            selectedName = selectedName.Substring(Math.Max(selectedName.LastIndexOf('/'), selectedName.LastIndexOf('\\')) + 1);
            Ui<TextBlock>("ModelTitle").Text = online ? current.Model : selected ? selectedName : L.T("拖放 GGUF 模型到這裏", "Drop a GGUF model here");
            Button("QuickModel").SetResourceReference(ContentControl.ContentProperty, selected || online ? "UI.ModelSettings" : "UI.OpenModel");
            Button("QuickLoad").SetResourceReference(ContentControl.ContentProperty, selected ? "UI.StartServer" : "UI.GetModel");
            Button("QuickModel").ToolTip = Ui<TextBox>("Model").Text;
            Show("QuickLoad", !online);
            Button("QuickLoad").IsEnabled = idle && !recoveryBlocked;
            Ui<TextBlock>("Service").Text = port > 0 ? L.T("運行中", "Running") : online ? L.T("載入中", "Loading") : L.T("已停止", "Stopped");
            Ui<System.Windows.Shapes.Ellipse>("Led").Fill = ColorOf(port > 0 ? "#22C895" : online ? "#ECCA78" : "#8692A5");
            RefreshApi();
            RefreshJobs();
        }

        void Status(string message, bool bad = false)
        {
            if (initializing && bad) startupWarnings.Add(message);
            var label = Ui<TextBlock>("Status");
            label.Text = message;
            label.ToolTip = message;
            label.SetResourceReference(TextBlock.ForegroundProperty, bad ? "Warning" : "Subtle");
        }

        string Exe(string name)
        {
            string exe = Path.Combine(bin, name);
            if (!File.Exists(exe)) throw new FileNotFoundException(String.Format(L.T("請將 {0} 放在 GUI 旁邊。", "Place {0} next to Spud-GUI.exe."), name));
            return exe;
        }

        async Task<string> Tool(string exeName, string[] args, CancellationToken token, Action<string> progress = null)
        {
            string last = "";
            using (var child = new Worker(Exe(exeName), args, null, line => {
                bool tuning = progress != null && line.StartsWith("@tune ", StringComparison.Ordinal);
                if (!tuning && !String.IsNullOrWhiteSpace(line)) last = line;
                if (tuning || line.StartsWith("Encoding ") || line.StartsWith("Verifying every ") || line.StartsWith("Trial ")) {
                    window.Dispatcher.BeginInvoke(new Action(delegate {
                        if (operation == null || operation.Stop.Token != token || token.IsCancellationRequested) return;
                        if (tuning) progress(line.Substring(6));
                        else Status(line);
                    }));
                }
            })) {
                int code = await child.RunAsync(token);
                if (code != 0) throw new InvalidOperationException(Plan.Failure(code, last));
                return child.Output;
            }
        }

        internal static string LocalPath(string path)
        {
            // Reject UNC, device prefixes, drive-relative paths and alternate streams.
            if (String.IsNullOrWhiteSpace(path) || !Regex.IsMatch(path, @"\A[A-Za-z]:[\\/]") ||
                path.IndexOfAny(new[] {':', '*', '?'}, 2) >= 0 ||
                Regex.IsMatch(path, @"[\\/](?:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|LPT[0-9¹²³]|COM[0-9¹²³]) *(?:\.|[\\/]|\z)",
                    RegexOptions.IgnoreCase | RegexOptions.CultureInvariant))
                throw new IOException(L.T("請選擇本機磁碟上的路徑。", "Choose a path on a local drive."));
            string full = Path.GetFullPath(path);
            full = Char.ToUpperInvariant(full[0]) + full.Substring(1);
            return full.Length == 3 ? full : full.TrimEnd('\\');
        }

        void BrowseModel()
        {
            var dialog = new OpenFileDialog { Filter=L.T("GGUF 模型|*.gguf|Spud v2 模型包|*.spud",
                "GGUF models|*.gguf|Spud v2 packs|*.spud"), CheckFileExists=true };
            if (dialog.ShowDialog(window) == true) SelectModel(dialog.FileName);
        }

        static string FirstModel(string[] files)
        {
            return files.FirstOrDefault(IsGguf) ??
                files.FirstOrDefault(f => f.EndsWith(".spud", StringComparison.OrdinalIgnoreCase)) ??
                files.FirstOrDefault();
        }

        void OpenFile(string file)
        {
            if (IsGguf(file) || file.EndsWith(".spud", StringComparison.OrdinalIgnoreCase)) SelectModel(file);
            else Status(L.T("請選擇 .gguf 或 .spud 檔案。", "Choose a .gguf or .spud file."), true);
        }
        void SelectModel(string path)
        {
            Go("Home");
            Ui<TextBox>("Model").Text = path;
            string table = CatalogTable(path);
            if (table.Length != 0) Ui<TextBox>("PagedPle").Text = table;
            Invalidate();
        }

        void Remember()
        {
            try {
                Directory.CreateDirectory(home);
                File.WriteAllText(Path.Combine(home, "recent.txt"), ModelPath());
            } catch (Exception e) { Status(L.T("無法儲存最近模型。", "Could not save the recent model. ") + e.Message, true); }
        }

        void ModelHint()
        {
            string path = Ui<TextBox>("Model").Text.Trim();
            Show("DirectOptions", IsGguf(path));
            Ui<TextBlock>("FileInfo").Text = IsGguf(path)
                ? L.T("Muse 和 Nano 文字對話請留空。清單中的 Qwen4 只需第一分片及 Q8_0 .spudple，也可選擇現有附檔，或用「建立附檔」處理 Q8_0 Engram。",
                    "Leave this blank for Muse or Nano text chat. The listed Qwen4 models need only part 1 and a Q8_0 .spudple. You can also browse for one or use Build PLE with a Q8_0 Engram file.")
                : path.EndsWith(".spud", StringComparison.OrdinalIgnoreCase)
                    ? L.T("Qwen4 的 Spud v2 模型包需與同名 .spudple 放在一起。", "Keep a Qwen4 Spud v2 pack and its matching .spudple together.")
                    : L.T("請開啟支援的 GGUF 主模型，毋須轉換。也可選擇 Spud v2 模型包。", "Open a supported GGUF without converting it. Spud v2 packs also work.");
        }

        void EmptyPlan()
        {
            Show("MemoryResult", false);
            Ui<TextBlock>("Gpu").Text = Ui<TextBlock>("Host").Text = "—";
            Ui<TextBlock>("Details").Text = Ui<TextBlock>("PlanState").Text = "";
            Ui<ProgressBar>("HostBar").Value = Ui<ProgressBar>("GpuBar").Value = 0;
        }

        void Invalidate()
        {
            modelRevision++;
            Show("ProfileResult",false);
            ModelHint();
            EmptyPlan();
            planJson = lastPlanMessage = null;
            Status("");
            Refresh();
        }

        string ModelPath()
        {
            string path = Ui<TextBox>("Model").Text.Trim();
            path = LocalPath(path);
            if ((!IsGguf(path) && !path.EndsWith(".spud", StringComparison.OrdinalIgnoreCase)) || !File.Exists(path))
                throw new FileNotFoundException(L.T("請選擇本機的 .gguf 或 .spud 模型。", "Choose an existing local .gguf or .spud model."));
            // The engine validates companions against the model family.
            // CPU reference packs do not contain PLE.
            return path;
        }

        internal static string ContextTokens(string text)
        {
            string raw = text.Trim();
            if (raw == "" || raw == "自動" || raw.Equals("Auto", StringComparison.OrdinalIgnoreCase)) return null;
            ulong scale = raw.EndsWith("K", StringComparison.OrdinalIgnoreCase) ? 1024UL :
                raw.EndsWith("M", StringComparison.OrdinalIgnoreCase) ? 1048576UL : 1UL;
            if (scale != 1) raw = raw.Substring(0, raw.Length - 1).TrimEnd();
            ulong count;
            if (!UInt64.TryParse(raw, NumberStyles.None, CultureInfo.InvariantCulture, out count) ||
                count == 0 || count > UInt64.MaxValue / scale)
                throw new ArgumentException(L.T("上下文容量請輸入正整數（例如 70000 或 96K），留空由引擎決定。",
                    "Enter a positive context length (e.g. 70000 or 96K), or leave blank for automatic sizing."));
            // The CLI checks the model limit and the live memory budget.
            return (count * scale).ToString(CultureInfo.InvariantCulture);
        }

        List<string> Args(string action)
        {
            var args = ModelArgs(action);
            var ctx = ContextTokens(Ui<ComboBox>("Context").Text);
            if (!String.IsNullOrEmpty(ctx)) args.AddRange(new[] { "--ctx", ctx });
            Action<string,string,int,int> add = (name, flag, lo, hi) => {
                string raw = Ui<TextBox>(name).Text.Trim();
                int n;
                if (raw == "") return;
                if (!Int32.TryParse(raw, NumberStyles.None, CultureInfo.InvariantCulture, out n) || n < lo || n > hi)
                    throw new ArgumentException(String.Format(L.T("{0} 允許範圍為 {1} 至 {2}", "{0} must be between {1} and {2}."), flag, lo, hi));
                args.AddRange(new[] { flag, raw });
            };
            add("Threads", "--threads", 1, 1024);
            add("Experts", "--gpu-experts", 0, 10240);
            add("Tile", "--prefill-chunk", 128, 8192);
            add("Vram", "--gpu-mib", 1, Int32.MaxValue);
            RuntimeArgs(args, action);
            return args;
        }

        void Meter(string id, long required, long available)
        {
            Ui<TextBlock>(id).Text = Plan.GiB(required) + " / " + Plan.GiB(available) + " GiB";
            var bar = Ui<ProgressBar>(id+"Bar");
            bar.SetResourceReference(Control.ForegroundProperty, required <= available ? "Accent" : "Warning");
            bar.Value = available == 0 ? 100 : Math.Min(100, 100.0 * required / available);
        }

        async Task<bool> Preflight(CancellationToken token)
        {
            var args = Args("plan");
            args.AddRange(new[] { "--json", "--audit-memory" });
            string last = "";
            using (var child = new Worker(Exe("spud.exe"), args.ToArray(), null, line => last = line)) {
                int code = await child.RunAsync(token);
                if (String.IsNullOrWhiteSpace(child.Output)) throw new InvalidOperationException(Plan.Failure(code,last));
                var p = Plan.Parse(child.Output, code);
                planJson = child.Output;
                planExit = code;
                DisplayPlan(p, true);
                if (!p.Fits && operation != null && operation.Stop.Token == token) {
                    operation.State = Phase.Failed;
                    operation.Detail = p.Message;
                }
                return p.Fits;
            }
        }

        void DisplayPlan(Plan p, bool message)
        {
            Show("MemoryResult", true);
            Meter("Gpu", p.Gpu, p.GpuAvailable);
            Meter("Host", p.Host, p.HostAvailable);
            Ui<TextBlock>("PlanState").Text = p.Fits ? L.T("預計用量 / 可用預算", "Required / available") : L.T("容量不足", "Insufficient memory");
            Ui<TextBlock>("Details").Text = p.Details;
            lastPlanMessage = p.Message;
            if (message) {
                Status(p.Message, !p.Fits);
                if (page == "Home") Ui<Border>("MemoryResult").BringIntoView();
            }
        }
    }
}
