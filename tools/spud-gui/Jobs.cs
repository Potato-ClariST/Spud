using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;

namespace SpudGui
{
    internal sealed partial class Shell
    {
        // All scheduling and publication happens on the dispatcher. Only the
        // download thread reads inferenceActive to slow down its file writes.
        enum Phase { Waiting, Running, Cancelling, Done, Cancelled, Failed }

        sealed class Job
        {
            public long Number, Revision;
            public string Command, Detail = "";
            public Phase State;
            public bool Submitted;
            public bool Active { get { return State <= Phase.Cancelling; } }
            public CancellationTokenSource Stop = new CancellationTokenSource();
            public TaskCompletionSource<bool> Ended = new TaskCompletionSource<bool>();
            public Func<CancellationToken,Task> Work;
        }

        readonly List<Job> jobs = new List<Job>();
        Job operation, downloadJob;
        long serial, modelRevision, downloadRevision;
        bool closing;
        volatile bool inferenceActive;
        bool CanConfigure { get { return !closing && operation == null && server == null && downloadJob == null; } }

        Job ForegroundJob
        {
            get {
                if (page == "Jobs") return null;
                if (page == "Downloads") return downloadJob;
                if (operation != null) return operation;
                return null;
            }
        }

        internal Func<string,bool> ConfirmCancellation;

        void InitJobs()
        {
            ConfirmCancellation = prompt => MessageBox.Show(window, prompt, "Spud", MessageBoxButton.YesNo,
                MessageBoxImage.Warning, MessageBoxResult.No) == MessageBoxResult.Yes;
            window.Closing += ConfirmClose;
            window.Closed += delegate {
                closed = true;
                if (onClosed != null) onClosed(this);
                ReleaseConsole();
            };
        }

        async void ConfirmClose(object sender, CancelEventArgs e)
        {
            if (closing) { e.Cancel = true; return; }
            var pending = jobs.Where(j => j.Active).ToArray();
            if (pending.Length == 0) return;
            e.Cancel = true;
            if (pending.Length != 0) {
                var prompt = L.T("關閉 Spud 會取消以下工作，確定離開？", "Close Spud and cancel these tasks?");
                if (!ConfirmCancellation(prompt + "\n\n" + String.Join("\n", pending.Select(JobTitle)))) return;
            }
            // The confirmation dialog runs a nested dispatcher. Re-read the
            // active set, then prevent another request from starting mid-drain.
            await DrainJobs();
            await System.Windows.Threading.Dispatcher.Yield();
            window.Close();
        }

        internal async Task DrainJobs()
        {
            closing = true;
            window.IsEnabled = false;
            var pending = jobs.Where(j => j.Active).ToArray();
            foreach (var job in pending) CancelJob(job);
            await Task.WhenAll(pending.Select(j => j.Ended.Task));
            window.Closing -= ConfirmClose;
        }

        Job NewJob(string command)
        {
            var job = new Job { Number = ++serial, Command = command };
            jobs.Add(job);
            return job;
        }

        void Run(string command, string message, Func<CancellationToken,Task> action)
        {
            if (closed || closing || operation != null) return;
            if (command != "Unload" && command != "Restart" && !CanConfigure) return;
            operation = NewJob(command);
            operation.Revision = modelRevision;
            operation.Work = action;
            Status(message);
            Execute(operation);
        }

        void Download(Func<CancellationToken,Task> action)
        {
            if (closed || closing || downloadJob != null || operation != null) return;
            downloadJob = NewJob("Download");
            downloadJob.Work = action;
            Execute(downloadJob);
        }

        async void Execute(Job job)
        {
            job.Submitted = true;
            job.State = Phase.Running;
            Refresh();
            try {
                await job.Work(job.Stop.Token);
                // The last file may already have been atomically published.
                // A late cancellation must not claim it was removed.
                if (job.State != Phase.Failed) job.State = Phase.Done;
            } catch (Exception e) {
                if (job.Stop.IsCancellationRequested) {
                    job.State = Phase.Cancelled;
                    job.Detail = job.Command == "ConvertPack"
                        ? L.T("轉換目錄可能仍有 .partial 暫存檔。", "The output folder may still contain .partial files.") : "";
                } else {
                    job.State = Phase.Failed;
                    job.Detail = e.GetBaseException().Message;
                }
            } finally {
                Finish(job);
            }
        }

        void CancelJob(Job job)
        {
            if (job == null || !job.Active || job.State == Phase.Cancelling) return;
            bool queued = !job.Submitted;
            job.State = Phase.Cancelling;
            job.Stop.Cancel();
            if (queued) {
                job.State = Phase.Cancelled;
                Finish(job);
            } else RefreshJobs();
        }

        void Finish(Job job)
        {
            bool foreground = job == ForegroundJob || job.Command == "Tune";
            if (job == operation) operation = null;
            if (job == downloadJob) {
                downloadJob = null;
                job.Revision = downloadRevision;
            }
            job.Work = null;
            job.Stop.Dispose();
            jobs.RemoveAll(j => !j.Active && j.Number <= serial - 24);
            if (!closed && !closing) {
                if (foreground && job.State == Phase.Failed) Status(job.Detail, true);
                if (foreground && job.State == Phase.Cancelled) Status(JobState(job) + "  " + job.Detail);
                Refresh();
            }
            job.Ended.TrySetResult(true);
        }

        static string JobTitle(Job job)
        {
            switch (job.Command) {
                case "Download": return L.T("下載模型", "Download");
                case "Start": return L.T("載入模型", "Load model");
                case "Unload": return L.T("卸載模型", "Unload model");
                case "Tune": return L.T("自動調校", "Auto-tune");
                case "Plan": return L.T("估算記憶體用量", "Estimate memory");
                case "BuildPle": return L.T("建立附檔","Build PLE");
                case "InspectProfile": return L.T("查看調校結果", "View saved settings");
                case "Verify": return L.T("驗證模型", "Verify model");
                case "Inspect": return L.T("檢查 GGUF", "Inspect GGUF");
                case "ConvertPack": return L.T("轉換 GGUF", "Convert GGUF");
                case "Restart": return L.T("重新啟動", "Restart server");
                default: return job.Command;
            }
        }

        static string JobState(Job job)
        {
            switch (job.State) {
                case Phase.Waiting: return L.T("等候中", "Waiting");
                case Phase.Running: return L.T("執行中", "Running");
                case Phase.Cancelling: return L.T("正在取消", "Cancelling");
                case Phase.Cancelled: return L.T("已取消", "Cancelled");
                case Phase.Failed: return L.T("失敗", "Failed");
                default: return L.T("已完成", "Completed");
            }
        }

        bool CanRetry(Job job)
        {
            if (closing || closed || (job.State != Phase.Cancelled && job.State != Phase.Failed)) return false;
            if (job.Command == "Download") return downloadJob == null && operation == null && downloadRevision == job.Revision;
            return job.Command != "Unload" && job.Command != "Restart" && CanConfigure && modelRevision == job.Revision;
        }

        void RetryJob(Job job)
        {
            if (!CanRetry(job)) return;
            job.Revision = -1;
            {
                bool download = job.Command == "Download";
                Go(download ? "Downloads" : job.Command == "Inspect" || job.Command == "ConvertPack" ? "Import" : "Home");
                Button(download ? "BeginDownload" : job.Command).RaiseEvent(new RoutedEventArgs(System.Windows.Controls.Button.ClickEvent));
            }
        }

        void RefreshJobs()
        {
            Job focused = ForegroundJob;
            bool busy = jobs.Any(j => j.Active);
            Show("Busy", busy);
            Ui<ProgressBar>("Busy").IsIndeterminate = busy;
            Show("Cancel", focused != null);
            if (focused != null) {
                Button("Cancel").IsEnabled = focused.State != Phase.Cancelling;
                Button("Cancel").Content = focused == downloadJob ? L.T("取消下載", "Cancel download")
                    : focused.State == Phase.Waiting ? L.T("取消等候", "Leave queue")
                    : L.T("取消工作", "Cancel");
            }
            // Discard detached rows on navigation so action buttons do not
            // hold jobs beyond the bounded, in-memory list.
            if (page == "Jobs") DrawJobs();
            else Ui<StackPanel>("JobRows").Children.Clear();
        }

        void UpdateJobProgress(Job job)
        {
            foreach (Border row in Ui<StackPanel>("JobRows").Children) {
                var label = row.Tag as TextBlock;
                if (label != null && label.Tag == job)
                    label.Text = "#" + job.Number + "    " + JobState(job) + "    " + job.Detail;
            }
        }

        void DrawJobs()
        {
            var rows = Ui<StackPanel>("JobRows");
            rows.Children.Clear();
            if (jobs.Count == 0)
                rows.Children.Add(new TextBlock { Text = L.T("暫時未有工作。", "No tasks yet."), Style = (Style)window.FindResource("Muted") });
            foreach (var job in jobs.OrderBy(j => j.Active ? j.Number : Int64.MaxValue).ThenByDescending(j => j.Number)) {
                var row = new DockPanel();
                var body = new StackPanel { VerticalAlignment = VerticalAlignment.Center };
                var title = new TextBlock { Text = JobTitle(job), FontWeight = FontWeights.SemiBold,
                    TextTrimming = TextTrimming.CharacterEllipsis };
                body.Children.Add(title);
                var state = new TextBlock { Text = "#" + job.Number + "    " + JobState(job) + "    " + job.Detail,
                    Style = (Style)window.FindResource("Muted"), Margin = new Thickness(0,4,0,0) };
                if (job.State == Phase.Failed) state.SetResourceReference(TextBlock.ForegroundProperty, "Warning");
                state.Tag = job;
                body.Children.Add(state);
                if (job.Active || CanRetry(job)) {
                    var action = new Button { Content = job.Active ? L.T("取消", "Cancel") : L.T("重試", "Retry"),
                        Tag = job.Number, Margin = new Thickness(12,0,0,0), VerticalAlignment = VerticalAlignment.Center,
                        IsEnabled = job.State != Phase.Cancelling };
                    bool cancel = job.Active;
                    action.Click += delegate { if (cancel) CancelJob(job); else RetryJob(job); };
                    DockPanel.SetDock(action, Dock.Right);
                    row.Children.Add(action);
                }
                row.Children.Add(body);
                rows.Children.Add(new Border { Tag = state, Style = (Style)window.FindResource("Card"), Child = row });
            }
        }
    }
}
