using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Controls;
using Microsoft.Win32;

namespace SpudGui
{
    internal sealed partial class Shell
    {
        TextBox gguf, ple, mtp, mmproj, destination;
        string suggestedPack;

        void InitImport()
        {
            var sources = Ui<StackPanel>("Sources");
            gguf = ImportField(sources, () => L.T("主模型", "Main model"),
                () => L.T("主模型 GGUF 或其中一個分片", "Main GGUF model or any one of its shards"));
            ple = ImportField(sources, () => "PLE",
                () => L.T("如需外接或替換 PLE，請指定 .gguf 或 .gguf_file", "Choose a .gguf or .gguf_file to add or replace PLE weights"));
            mtp = ImportField(sources, () => "MTP",
                () => L.T("選填，外接 MTP 推測解碼權重", "Optional MTP weights for speculative decoding"));
            mmproj = ImportField(sources, () => L.T("視覺投影", "Projector"),
                () => L.T("選填，外接 mmproj GGUF", "Optional mmproj GGUF for vision"));
            destination = ImportField(Ui<StackPanel>("Dest"), () => L.T("模型檔", "Output"),
                () => L.T("新的 .spud 檔案", "New .spud file"), true);
            foreach (var box in new[] { gguf, ple, mtp, mmproj, destination })
                box.TextChanged += delegate { modelRevision++; };
            gguf.LostKeyboardFocus += delegate { SuggestPack(); };
            Ui<Button>("Inspect").Click += delegate { Run("Inspect", L.T("正在檢查來源目錄…", "Checking the source directory…"), t => ImportAsync(false, t)); };
            Ui<Button>("ConvertPack").Click += delegate { Run("ConvertPack", L.T("正在檢查來源及輸出位置…", "Checking the source and output location…"), t => ImportAsync(true, t)); };
        }

        TextBox ImportField(StackPanel parent, Func<string> label, Func<string> hint, bool save = false)
        {
            var row = new DockPanel { Margin = new Thickness(0, 0, 0, 8) };
            var name = new TextBlock { Width = 96, VerticalAlignment = VerticalAlignment.Center };
            var button = new Button { Margin = new Thickness(8, 0, 0, 0) };
            var box = new TextBox { MaxLines = 1 };
            Localize(delegate {
                name.Text = label();
                button.Content = L.T("瀏覽…", "Browse…");
                box.ToolTip = hint();
                AutomationProperties.SetName(box, name.Text);
                AutomationProperties.SetHelpText(box, (string)box.ToolTip);
                AutomationProperties.SetName(button, String.Format(L.T("瀏覽{0}", "Browse for {0}"), name.Text));
            });
            DockPanel.SetDock(button, Dock.Right);
            row.Children.Add(name);
            row.Children.Add(button);
            row.Children.Add(box);
            parent.Children.Add(row);
            button.Click += delegate {
                FileDialog dialog = save
                    ? (FileDialog)new SaveFileDialog {
                        DefaultExt = ".spud", Filter = L.T("Spud 模型|*.spud", "Spud models|*.spud"),
                        AddExtension = true, OverwritePrompt = false
                    }
                    : new OpenFileDialog {
                        CheckFileExists = true, Filter = L.T("GGUF 檔案|*.gguf;*.gguf_file|所有檔案|*.*",
                            "GGUF files|*.gguf;*.gguf_file|All files|*.*")
                    };
                dialog.Title = hint();
                // Never give the native shell a remote or device path, even as a suggestion.
                if (ImportPath(box).Length != 0)
                {
                    string local = null;
                    try { local = LocalPath(ImportPath(box)); }
                    catch (IOException) { }
                    catch (ArgumentException) { }
                    catch (NotSupportedException) { }
                    if (local != null) dialog.FileName = local;
                }
                if (dialog.ShowDialog(window) != true) return;
                if (box == gguf) SetGguf(dialog.FileName);
                else box.Text = dialog.FileName;
            };
            return box;
        }

        void SetGguf(string path)
        {
            gguf.Text = path;
            SuggestPack();
        }

        static string ImportPath(TextBox field)
        {
            return field.Text.Trim().Trim('"');
        }

        void SuggestPack()
        {
            string source = ImportPath(gguf);
            try { source = LocalPath(source); }
            catch (IOException) { return; }
            catch (ArgumentException) { return; }
            catch (NotSupportedException) { return; }
            if (!File.Exists(source)) return;
            if (ImportPath(destination).Length != 0 && destination.Text != suggestedPack) return;
            suggestedPack = Path.ChangeExtension(source, ".spud");
            destination.Text = suggestedPack;
        }

        static void AddSource(List<string> args, string option, TextBox field)
        {
            string path = ImportPath(field);
            if (path.Length == 0 && option != "--model") return;
            path = LocalPath(path);
            if (!File.Exists(path))
                throw new FileNotFoundException(String.Format(L.T("請為「{0}」選擇有效的檔案。", "Choose a valid file for {0}."),
                    AutomationProperties.GetName(field)));
            args.Add(option);
            args.Add(path);
        }

        string NewPackPath()
        {
            string path = ImportPath(destination);
            if (path.Length == 0 || !String.Equals(Path.GetExtension(path), ".spud", StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException(L.T("請指定新的 .spud 檔案。", "Choose a new .spud file."));
            path = LocalPath(path);
            if (!Directory.Exists(Path.GetDirectoryName(path)))
                throw new DirectoryNotFoundException(L.T("請選擇現有的輸出資料夾。", "Choose an existing output folder."));
            foreach (string file in new[] { path, Path.ChangeExtension(path, ".spudple") })
                if (File.Exists(file) || Directory.Exists(file))
                    throw new IOException(String.Format(L.T("{0} 已存在，請另選檔名。", "{0} already exists. Choose a different filename."), Path.GetFileName(file)));
            return path;
        }

        // Query the actual destination directory, including volumes mounted below a drive root.
        [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
        static extern bool GetDiskFreeSpaceEx(string directory, out ulong available, out ulong total, out ulong free);

        // Read only the inspection fields used by this page. Existing schema-1
        // converters do not report the individual checks or resource sources.
        sealed class PackReport
        {
            public int schema { get; set; }
            public string architecture { get; set; }
            public long tensor_bytes { get; set; }
            public Dictionary<string,PackResource> resources { get; set; }
            public Compatibility compatibility { get; set; }
        }

        sealed class PackResource
        {
            public string source { get; set; }
        }

        sealed class Compatibility
        {
            public bool convertible { get; set; }
            public bool? metadata_readable { get; set; }
            public bool? graph_validated { get; set; }
            public string reason { get; set; }
            public NativeHip native_hip { get; set; }
        }

        // The native_hip object includes a numeric version alongside capabilities.
        // Only bind the adapter capability used by this page.
        sealed class NativeHip
        {
            public Capability rdna4 { get; set; }
        }

        sealed class Capability
        {
            public bool supported { get; set; }
            public string reason { get; set; }
        }

        async Task<PackReport> InspectPack(string[] args, CancellationToken token)
        {
            string last = "";
            using (var child = new Worker(Exe("spud-pack.exe"), args, null, line => {
                if (!String.IsNullOrWhiteSpace(line)) last = line;
            })) {
                int code = await child.RunAsync(token);
                token.ThrowIfCancellationRequested();
                PackReport report;
                try {
                    var json = new JavaScriptSerializer { MaxJsonLength = 16 * 1024 * 1024 };
                    report = json.Deserialize<PackReport>(child.Output);
                } catch (Exception) {
                    if (code != 0) throw new InvalidDataException(Plan.Failure(code, last));
                    throw;
                }
                if (report == null || report.schema != 1 || report.compatibility == null)
                    throw new InvalidDataException(code != 0 ? Plan.Failure(code, last) :
                        L.T("檢查報告格式不符，請檢查 spud-pack 版本。", "Invalid inspection report. Check the spud-pack version."));
                var caps = report.compatibility;
                if (code != 0 || !caps.convertible || caps.metadata_readable == false || caps.graph_validated == false) {
                    PackResource pleInfo;
                    bool missing = report.resources != null && report.resources.TryGetValue("ple", out pleInfo)
                        && pleInfo != null && pleInfo.source == "missing";
                    string hint = missing ? L.T("缺少 PLE，請選擇配套的 PLE 檔案。", "Missing PLE. Choose the matching PLE file. ")
                        : caps.metadata_readable == false ? L.T("無法讀取 GGUF 元資料。", "Cannot read GGUF metadata. ")
                        : L.T("來源未能通過檢查。", "Source inspection failed. ");
                    throw new InvalidDataException(hint + (String.IsNullOrWhiteSpace(caps.reason) ? last : caps.reason));
                }
                if (report.tensor_bytes <= 0)
                    throw new InvalidDataException(L.T("檢查報告缺少張量大小。", "Inspection did not report a valid tensor size."));
                return report;
            }
        }

        static string DescribePack(PackReport report)
        {
            var labels = new List<string>();
            if (!String.IsNullOrEmpty(report.architecture)) labels.Add(report.architecture);
            if (report.resources != null) {
                foreach (string key in new[] { "ple", "mtp", "mmproj" }) {
                    PackResource item;
                    if (!report.resources.TryGetValue(key, out item) || item == null) continue;
                    if (item.source == "embedded" || item.source == "external")
                        labels.Add(key.ToUpperInvariant() + " " + (item.source == "external" ?
                            L.T("外接", "external") : L.T("內置", "embedded")));
                }
            }
            string text = String.Join("   ·   ", labels);
            var native = report.compatibility.native_hip;
            if (native != null && native.rdna4 != null && !native.rdna4.supported)
                text += L.T("  可轉換，但目前的 gfx1201 核心不支援此配置。", "  Convertible, but unsupported by the current gfx1201 kernels. ") + native.rdna4.reason;
            return text;
        }

        async Task ImportAsync(bool convert, CancellationToken token)
        {
            var args = new List<string> { "inspect", "--json" };
            AddSource(args, "--model", gguf);
            AddSource(args, "--ple", ple);
            AddSource(args, "--mtp", mtp);
            AddSource(args, "--mmproj", mmproj);
            string output = convert ? NewPackPath() : null;
            var report = await InspectPack(args.ToArray(), token);
            long bytes = report.tensor_bytes;
            string minimum = String.Format(L.T("輸出至少需要 {0} GiB，另需預留對齊及索引空間。",
                "The output needs at least {0} GiB plus space for alignment and indexing."), Plan.GiB(bytes));
            if (!convert)
            {
                Status(DescribePack(report) + L.T("  未驗證權重及硬件。", "  Weights and hardware unchecked. ") + minimum);
                return;
            }
            ulong available, total, free;
            if (!GetDiskFreeSpaceEx(Path.GetDirectoryName(output), out available, out total, out free))
                throw new IOException(L.T("無法檢查輸出資料夾的可用空間。", "Could not check free space in the output folder."));
            if (available < (ulong)bytes)
                throw new IOException(String.Format(L.T("可用空間只有 {0} GiB。", "Only {0} GiB is available. "), Plan.GiB((long)available)) + minimum);

            args[0] = "convert";
            args.Add("--reverify-after-write"); // The desktop promises verified output.
            args.RemoveAt(1); // --json belongs to inspect.
            args.Add("--output");
            args.Add(output);
            Status(L.T("正在轉換並驗證模型。中途取消可能保留 .partial 暫存檔。", "Converting and verifying the model. Cancelling may leave .partial files."));
            await Tool("spud-pack.exe", args.ToArray(), token);
            token.ThrowIfCancellationRequested();
            FinishConversion(output);
        }

        internal void FinishConversion(string output)
        {
            SelectModel(output);
            // The first Models layout initializes the editable context box and
            // clears stale plan messages. Publish success after those events.
            window.UpdateLayout();
            Status(String.Format(L.T("已轉換並驗證 {0}。", "Converted and verified {0}."), Path.GetFileName(output)));
        }
    }
}
