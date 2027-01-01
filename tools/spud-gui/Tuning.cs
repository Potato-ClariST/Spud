using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Windows.Controls;
using System.Windows.Threading;

namespace SpudGui
{
    internal sealed partial class Shell
    {
        // The optimizer writes these events to stderr. Its final report stays on stdout.
#pragma warning disable 0649
        sealed class TrialSettings
        {
            public int prefill_chunk;
            public int? gpu_experts, gpu_mib;
            public int threads, ple_queue_depth;
            public bool prefill_loan;
        }

        sealed class TuneEvent
        {
            public string stage, speculation;
            public int step, total, round, runs, gpu_experts;
            public TrialSettings settings;
#pragma warning restore 0649

            public static TuneEvent Parse(string line)
            {
                try {
                    var value = new JavaScriptSerializer { MaxJsonLength = 8192 }.Deserialize<TuneEvent>(line);
                    return value == null || String.IsNullOrEmpty(value.stage) ? null : value;
                } catch (ArgumentException) { return null; }
                  catch (InvalidOperationException) { return null; }
                  catch (FormatException) { return null; }
                  catch (OverflowException) { return null; }
            }

            public string Heading()
            {
                string title;
                switch (stage) {
                    case "probe": return L.T("測試顯存容量", "Testing VRAM capacity") + " · " + step;
                    case "warmup": return L.T("預熱模型", "Warming up");
                    case "validate": return L.T("驗證最佳設定", "Validating the best settings");
                    case "memory": return L.T("重新檢查記憶體", "Rechecking memory");
                    case "load": return String.Format(L.T("載入配置 {0}", "Loading configuration {0}"), step);
                    case "direct": title = String.Format(L.T("配置 {0}", "Configuration {0}"), step); break;
                    case "combined": title = L.T("比較組合設定", "Comparing combined settings"); break;
                    case "revived": title = L.T("重測配置", "Retesting settings"); break;
                    case "measure": title = L.T("測試中", "Measuring"); break;
                    default: return L.T("準備測試", "Preparing benchmark");
                }
                if (runs > 0) title += String.Format(L.T(" · 第 {0}/{1} 輪", " · Round {0}/{1}"), round, runs);
                if (total > 0) title += String.Format(L.T(" · 配置 {0}/{1}", " · Configuration {0}/{1}"), step, total);
                return title;
            }

            public string Details()
            {
                if (stage == "probe") return String.Format(L.T("測試 {0} 個 GPU 專家能否放入顯存", "Checking whether {0} GPU experts fit"), gpu_experts);
                if (stage == "memory") return L.T("正在核對所需的 RAM 及 VRAM。", "Checking RAM and VRAM requirements.");
                var s = settings;
                if (s == null) return L.T("正在讀取模型及檢查硬件。首次測試可能需時數分鐘。", "Reading the model and checking hardware. This can take several minutes.");
                if (s.gpu_experts.HasValue)
                    return String.Format(L.T("GPU 專家 {0} · 預填 {1} 行 · CPU 執行緒 {2} · PLE 深度 {3} · 預填借用{4}",
                        "{0} GPU experts · {1} prefill rows · {2} CPU threads · PLE depth {3} · Prefill loan {4}"),
                        s.gpu_experts, s.prefill_chunk, s.threads, s.ple_queue_depth, s.prefill_loan ? L.T("開啟","on") : L.T("關閉","off"));
                string mode = speculation == "ngram" ? "N-gram" : speculation == "dflash2" ? "DFlash2" : L.T("關閉","off");
                return String.Format(L.T("預填 {0} 行 · 顯存上限 {1} MiB · 推測解碼 {2}",
                    "{0} prefill rows · VRAM limit {1} MiB · Speculation {2}"), s.prefill_chunk, s.gpu_mib, mode);
            }
        }

        // The detached server has no stderr connection. Read the benchmark's
        // temporary snapshot only until the normal telemetry pipe is ready.
        static TuneEvent ReadStartupTrial(string path)
        {
            try {
                using (var stream = File.Open(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete))
                using (var reader = new StreamReader(stream)) {
                    return stream.Length <= 8192 ? TuneEvent.Parse(reader.ReadToEnd()) : null;
                }
            } catch (IOException) { return null; }
              catch (UnauthorizedAccessException) { return null; }
        }

        bool showingStartupTrial;
        void StartupProgress(TuneEvent trial)
        {
            if (trial == null && !showingStartupTrial) return;
            showingStartupTrial = trial != null;
            Show("TuneStage", showingStartupTrial);
            if (trial == null) {
                Status(L.T("正在載入模型…", "Loading model…"));
                return;
            }
            Set("TuneStage", L.T("啟動調校", "Startup tuning") + "    ·    " + trial.Heading());
            Status(trial.Details());
        }

        async Task Tune(CancellationToken token)
        {
            var args = Args("optimize");
            args.Add("--suite");
            var job = operation;
            var clock = Stopwatch.StartNew();
            var tick = new DispatcherTimer { Interval = TimeSpan.FromSeconds(1) };
            var trial = new TuneEvent();
            Action draw = delegate {
                string heading = (token.IsCancellationRequested ? JobState(job) : trial.Heading()) +
                    "    ·    " + clock.Elapsed.ToString(@"hh\:mm\:ss");
                string detail = trial.Details();
                Ui<TextBlock>("TuneStage").Text = JobTitle(job) + "    ·    " + heading;
                job.Detail = heading + "    " + detail;
                UpdateJobProgress(job);
                if (Ui<TextBlock>("Status").Text != detail) Status(detail);
            };
            tick.Tick += delegate { draw(); };
            Show("TuneStage", true);
            tick.Start();
            try {
                draw();
                var json = new JavaScriptSerializer { MaxJsonLength = 16*1024*1024 };
                string raw = await Tool("spud.exe", args.ToArray(), token, line => {
                    if (trial.stage == "memory") return;
                    var next = TuneEvent.Parse(line);
                    if (next == null) return;
                    trial = next;
                    draw();
                });
                var result = json.Deserialize<Dictionary<string,object>>(raw);
                token.ThrowIfCancellationRequested();
                trial = new TuneEvent { stage = "memory" };
                draw();
                if (await Preflight(token)) {
                    object unchanged;
                    if (result.TryGetValue("unchanged", out unchanged) && Equals(unchanged, true))
                        job.Detail = L.T("沒有可比較的其他配置，保留原設定。已重新核對容量。", "No other settings to compare. Kept existing settings and checked memory again.");
                    else if (result.ContainsKey("profile_path"))
                        job.Detail = L.T("本機調校已完成。已儲存設定並重新核對容量。", "Tuning complete. Settings saved and memory checked.");
                    else job.Detail = L.T("已完成調校檢查，未確認有新設定檔。", "Tuning check complete. No new profile confirmed.");
                    Status(job.Detail);
                }
            } finally {
                tick.Stop();
                Show("TuneStage", false);
            }
        }
    }
}
