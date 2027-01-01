using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Controls;
using System.Windows.Interop;

namespace SpudGui
{
    internal sealed partial class Shell
    {
        // Production always uses ModelDownload.FetchAsync. The hidden desktop tests
        // supply a local stream and exercise the same file publisher.
        internal Action<ModelDownload,string,CancellationToken,Action<long,long>,Func<bool>> FetchDownload { get; set; }

        Action<bool> setDownloadEnabled;
        // A modeless owner keeps Cancel and Close usable during a redirect.
        internal async Task<bool> ConfirmRedirect(string from, string to, CancellationToken token)
        {
            var dispatcher = window.Dispatcher;
            token.ThrowIfCancellationRequested();
            if (dispatcher.HasShutdownStarted) return false;
            var answer = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            Window dialog = null;
            using (token.Register(() => {
                answer.TrySetCanceled();
                if (!dispatcher.HasShutdownStarted)
                    dispatcher.BeginInvoke(new Action(() => { if (dialog != null && dialog.IsVisible) dialog.Close(); }));
            })) {
                await dispatcher.InvokeAsync(new Action(() => {
                    if (closing || closed || token.IsCancellationRequested) { answer.TrySetCanceled(); return; }
                    var panel = new StackPanel { Margin = new Thickness(16) };
                    panel.Children.Add(new TextBlock { Text = L.T("允許轉往其他網站下載？","Allow this download redirect?") +
                        "\n" + from + "\n→ " + to, TextWrapping = TextWrapping.Wrap });
                    var buttons = new StackPanel { Orientation = Orientation.Horizontal, HorizontalAlignment = HorizontalAlignment.Right };
                    var no = new Button { Content = L.T("拒絕","Decline"), Margin = new Thickness(4) };
                    var yes = new Button { Content = L.T("允許","Allow"), Margin = new Thickness(4) };
                    buttons.Children.Add(no); buttons.Children.Add(yes); panel.Children.Add(buttons);
                    new WindowInteropHelper(window).EnsureHandle();
                    dialog = new Window { Owner = window, Title = "Spud", Content = panel, Width = 440,
                        SizeToContent = SizeToContent.Height, WindowStartupLocation = WindowStartupLocation.CenterOwner };
                    dialog.Closed += delegate { answer.TrySetResult(false); };
                    no.Click += delegate { dialog.Close(); };
                    yes.Click += delegate { answer.TrySetResult(!closing && !closed && !token.IsCancellationRequested); dialog.Close(); };
                    dialog.Show();
                    no.Focus();
                })).Task.ConfigureAwait(false);
                return await answer.Task.ConfigureAwait(false);
            }
        }

        void InitDownloads()
        {
            var page = new StackPanel();
            Ui<ScrollViewer>("DownloadsPage").Content = page;
            var muted = (Style)window.FindResource("Muted");
            Func<Func<string>,StackPanel> card = heading => {
                var stack = new StackPanel();
                page.Children.Add(new Border { Style = (Style)window.FindResource("Card"), Child = stack });
                var title = new TextBlock { Style = (Style)window.FindResource("Label") };
                Localize(delegate { title.Text = heading(); });
                stack.Children.Add(title);
                return stack;
            };
            var catalogCard = card(() => L.T("選擇模型及量化","Model and quantization"));
            var input = card(() => L.T("下載連結", "Download links"));
            var directions = new TextBlock { Style = muted };
            input.Children.Add(directions);
            var links = new TextBox { AcceptsReturn = true, Height = 102, VerticalContentAlignment = VerticalAlignment.Top,
                VerticalScrollBarVisibility = ScrollBarVisibility.Auto, HorizontalScrollBarVisibility = ScrollBarVisibility.Auto,
                Margin = new Thickness(0,12,0,10), IsUndoEnabled = false };
            input.Children.Add(links);
            Discover(catalogCard, links);
            var checksum = new TextBlock { Style = muted, FontSize = 13 };
            input.Children.Add(checksum);

            var folder = card(() => L.T("儲存位置", "Save location"));
            var row = new DockPanel();
            var browse = new Button { Margin = new Thickness(10,0,0,0) };
            DockPanel.SetDock(browse, Dock.Right);
            row.Children.Add(browse);
            var target = new TextBox();
            row.Children.Add(target);
            folder.Children.Add(row);
            var follow = new CheckBox { IsChecked = true, Margin = new Thickness(0,16,0,0) };
            folder.Children.Add(follow);
            browse.Click += delegate {
                using (var dialog = new System.Windows.Forms.FolderBrowserDialog()) {
                    dialog.Description = L.T("選擇模型儲存位置", "Choose where to save the model");
                    try {
                        string initial = LocalPath(target.Text.Trim());
                        if (Directory.Exists(initial)) dialog.SelectedPath = initial;
                    } catch (IOException) { }
                      catch (ArgumentException) { }
                      catch (NotSupportedException) { }
                    var owner = new FolderOwner { Handle = new WindowInteropHelper(window).Handle };
                    if (dialog.ShowDialog(owner) == System.Windows.Forms.DialogResult.OK) target.Text = dialog.SelectedPath;
                }
            };
            var bottom = new DockPanel();
            var start = new Button { Style = (Style)window.FindResource("Primary"), Margin = new Thickness(16,0,0,0) };
            DockPanel.SetDock(start,Dock.Right);
            bottom.Children.Add(start);
            pause = new Button { Visibility = Visibility.Collapsed };
            DockPanel.SetDock(pause,Dock.Right);
            bottom.Children.Add(pause);
            pause.Click += delegate {
                if (activeDownload != null) { activeDownload.Pause = true; CancelJob(downloadJob); }
            };
            var info = new TextBlock { Style = muted, VerticalAlignment = VerticalAlignment.Center };
            bottom.Children.Add(info);
            page.Children.Add(bottom);
            var bar = new ProgressBar { Margin = new Thickness(0,12,0,0), Visibility = Visibility.Collapsed };
            page.Children.Add(bar);
            Func<string> describe = () => L.T("依次下載，保留已完成的檔案，不覆寫同名檔案。",
                "Files download one at a time. Completed files are kept. Existing files are never overwritten.");
            Action explainLinks = delegate {
                directions.Text = L.T("每行貼上一個 HTTPS 直接下載連結或 Hugging Face 檔案頁面。請先列出主模型，再列出其餘分片和附檔。",
                    "Paste one direct HTTPS link or Hugging Face file page per line. List the main model first, then the remaining shards and companion files.");
            };
            Localize(explainLinks);
            Localize(delegate {
                checksum.Text = L.T("可在網址後留一個空格，再貼上發佈者提供的 SHA-256。只下載受信任的檔案。",
                    "Add a space and the publisher’s SHA-256 after each URL to verify it. Only download files you trust.");
                AutomationProperties.SetName(links, L.T("模型下載連結", "Model download links"));
                AutomationProperties.SetName(target, L.T("目的資料夾", "Destination folder"));
                browse.Content = L.T("選擇資料夾", "Choose folder");
                follow.Content = L.T("完成後在「模型」選取下載的模型", "Select the downloaded model in Models when finished");
                pause.Content = L.T("暫停","Pause");
                start.Content = L.T("開始下載", "Start download");
                if (describe != null) info.Text = describe();
            });
            // Keep the page scrollable while its form is locked.
            setDownloadEnabled = enabled => {
                start.IsEnabled = links.IsEnabled = enabled;
                catalogCard.IsEnabled = enabled;
                browse.IsEnabled = target.IsEnabled = enabled;
                follow.IsEnabled = enabled && server == null;
            };
            window.RegisterName("BeginDownload", start);
            window.RegisterName("DownloadLinks", links);
            window.RegisterName("DownloadTarget", target);
            links.TextChanged += delegate {
                downloadRevision++;
                explainLinks();
                setDownloadEnabled(operation == null && downloadJob == null);
            };
            target.TextChanged += delegate { downloadRevision++; };
            start.Click += delegate {
                Download(async token => {
                    var job = downloadJob;
                    downloadRevision++;
                    bool openAfter = follow.IsChecked == true && server == null;
                    long selected = modelRevision;
                    Status(L.T("正在檢查連結和目的地…", "Checking the links and destination…"));
                    string dir = target.Text.Trim();
                    dir = LocalPath(dir);
                    if (!Directory.Exists(dir))
                        throw new InvalidDataException(L.T("請選擇已存在的目的資料夾。", "Choose an existing destination folder."));
                    var lines = links.Text.Split(new[] {'\n','\r'}, StringSplitOptions.RemoveEmptyEntries)
                        .Where(x => !String.IsNullOrWhiteSpace(x)).ToArray();
                    var items = ModelDownload.Prepare(lines, dir, true);
                    var offer = catalog.FirstOrDefault(o=>o.Links == String.Join(Environment.NewLine, lines));
                    if (offer != null) ModelDownload.RequireSpace(offer.Total - items.Sum(x=>x.Offset(Path.Combine(dir,x.Name))), ModelDownload.Available(dir));
                    long completedBytes = 0;
                    int done = 0;
                    bar.Visibility = Visibility.Visible;
                    try {
                        foreach (var item in items) {
                            token.ThrowIfCancellationRequested();
                            string dest = Path.Combine(dir,item.Name);
                            string label = String.Format("{0}/{1}   {2}", done + 1, items.Count, item.Name);
                            job.Detail = label;
                            if (this.page == "Downloads") Status(L.T("正在下載 ", "Downloading ") + label);
                            bar.Value = 0;
                            bar.IsIndeterminate = true;
                            describe = () => L.T("正在連線…", "Connecting…");
                            info.Text = describe();
                            activeDownload = item;
                            pause.Visibility = item.CanResume ? Visibility.Visible : Visibility.Collapsed;
                            long previous = completedBytes, initial = item.Offset(dest);
                            var timer = Stopwatch.StartNew();
                            Action<long,long> report = (bytes, total) => {
                                if (token.IsCancellationRequested || window.Dispatcher.HasShutdownStarted) return;
                                window.Dispatcher.InvokeAsync(new Action(delegate {
                                    if (downloadJob != job || token.IsCancellationRequested || closing) return;
                                    if (activeDownload != item) return;
                                    double rate = (bytes - initial) / Math.Max(.01, timer.Elapsed.TotalSeconds);
                                    if (offer != null) { total = offer.Total; bytes += previous; }
                                    describe = null; // Numeric progress stays visible across language changes.
                                    bar.IsIndeterminate = total <= 0;
                                    if (total > 0) bar.Value = 100.0 * bytes / total;
                                    var progress = total > 0 ? String.Format("{0:F1}%   ", bar.Value) : "";
                                    info.Text = progress + Plan.GiB(bytes) + (total > 0 ? " / " + Plan.GiB(total) : "") + " GiB" +
                                        (rate > 0 ? String.Format("   ·   {0:N1} MiB/s",rate/1048576) : "") +
                                        (rate > 0 && total > bytes ? "   ·   ETA " + Math.Ceiling((total-bytes)/rate/60) + " min" : "");
                                    job.Detail = label + "   " + progress;
                                    if (this.page == "Jobs") UpdateJobProgress(job);
                                }));
                            };
                            Action<Action> publish = work => work();
                            await Task.Run(async () => {
                                if (FetchDownload != null)
                                    publish(() => FetchDownload(item, dest, token, report, () => inferenceActive));
                                else
                                    await item.FetchAsync(dest, token, report, () => inferenceActive, ConfirmRedirect, publish).ConfigureAwait(false);
                            }, token);
                            completedBytes += new FileInfo(dest).Length;
                            done++;
                            links.Text = String.Join(Environment.NewLine, lines.Skip(done));
                        }
                    }
                    finally {
                        pause.Visibility = Visibility.Collapsed;
                        bool paused = activeDownload != null && activeDownload.Pause;
                        activeDownload = null;
                        bar.IsIndeterminate = false;
                        bar.Visibility = Visibility.Collapsed;
                        int completed = done, count = items.Count;
                        describe = () => String.Format(L.T("已完成 {0}/{1} 個檔案。", "{0} of {1} files downloaded."), completed, count);
                        if (paused) describe = () => L.T("已暫停。按「開始下載」嘗試續傳。","Paused. Select Start download to resume.");
                        info.Text = describe();
                    }
                    job.Detail = info.Text;
                    bool here = this.page == "Downloads" && !closing;
                    if (here && openAfter && selected == modelRevision && server == null) {
                        var next = CompletedQwen(lines,dir) ?? ModelDownload.NextModel(items,dir);
                        if (next != null) SelectModel(next);
                    }
                    if (here) Status(info.Text + (
                        L.T("  使用前請驗證模型。", "  Verify the model before use.")));
                });
            };
        }

        sealed class FolderOwner : System.Windows.Forms.IWin32Window
        {
            public IntPtr Handle { get; set; }
        }
    }
}
