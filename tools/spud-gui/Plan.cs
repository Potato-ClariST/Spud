using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;
using System.Web.Script.Serialization;

namespace SpudGui
{
    using Map = Dictionary<string, object>;

    internal sealed class Plan
    {
        public bool Fits;
        public long Suggested, Gpu, Host, GpuAvailable, HostAvailable;
        public string Details, Message;

        static object Get(Map obj, string name)
        {
            object value;
            if (!obj.TryGetValue(name, out value) || value == null)
                throw new InvalidDataException(String.Format(L.T("缺少規劃欄位 {0}，請更新 Spud 引擎。",
                    "The plan is missing the {0} field. Update the Spud engine."), name));
            return value;
        }

        static long Number(Map obj, string name)
        {
            long value;
            if (!Int64.TryParse(Get(obj, name).ToString(), out value) || value < 0)
                throw new InvalidDataException(String.Format(L.T("規劃欄位 {0} 的數值無效。", "The plan value for {0} is invalid."), name));
            return value;
        }

        internal static string GiB(long bytes)
        {
            return (bytes / 1073741824.0).ToString("0.00", CultureInfo.InvariantCulture);
        }

        static string Source(string name)
        {
            switch (name) {
                case "fixed": return L.T("已鎖定", "locked");
                case "balanced": return L.T("平衡配置", "balanced");
                case "profile": return L.T("已儲存的設定", "saved profile");
                case "planner": return L.T("自動規劃", "automatic");
                case "tuning": return L.T("調校建議", "tuning recommendation");
                case "default_or_fixed": return L.T("預設或手動", "default or manual");
                default: return L.T("引擎配置", "engine settings");
            }
        }

        public static Plan Parse(string json, int exit)
        {
            var data = new JavaScriptSerializer().Deserialize<Map>(json);
            if (data == null || Number(data, "schema") != 1 || !Equals(Get(data,"units"), "bytes"))
                throw new InvalidDataException(L.T("規劃資料格式不相容。", "The plan format is incompatible."));
            var b = (Map)Get(data, "budget");
            var p = (Map)Get(data, "placement");
            var plan = new Plan {
                Gpu = Number(p, "gpu_required"), Host = Number(p, "host_required"),
                GpuAvailable = Number(b, "gpu_available"), HostAvailable = Number(b, "host_available"),
                Fits = (bool)Get(data, "fits")
            };
            if (plan.Fits != (exit == 0) || plan.Fits != (plan.Gpu <= plan.GpuAvailable && plan.Host <= plan.HostAvailable))
                throw new InvalidDataException(L.T("引擎傳回的容量判斷不一致，請重新檢查。",
                    "The engine reported inconsistent capacity results. Run the check again."));
            if (!Equals(Get((Map)Get(data,"memory_audit"),"matches"), true))
                throw new InvalidDataException(L.T("逐層記憶體核對不符，已停止啟動。",
                    "The per-layer memory totals did not match. Startup stopped."));
            string source = Source(null);
            if (data.ContainsKey("diagnostics")) {
                var d = (Map)data["diagnostics"];
                source = Source((string)Get((Map)Get(d, "effective"), "experts_source"));
            }
            if (p.ContainsKey("layers") && p.ContainsKey("weights")) {
                var weights = (Map)Get(p, "weights");
                plan.Details = String.Format(L.T(
                    "{0:N0} 個位置    ·    KV {1}/{2}    ·    預填 {3:N0} 列\n權重用量　顯存 {4} GiB　映射 {5} GiB　可分頁 {6} GiB",
                    "Context {0:N0}    ·    KV {1}/{2}    ·    Tile {3:N0} rows\nWeights in VRAM {4} GiB, mapped {5} GiB, pageable {6} GiB"),
                    Number(data,"ctx"), Get(data,"kv_k"), Get(data,"kv_v"), Number(data,"prefill_chunk"),
                    GiB(Number(weights,"vram")), GiB(Number(weights,"mapped")), GiB(Number(weights,"pageable")));
            } else plan.Details = String.Format(L.T(
                "{0:N0} 個位置    ·    KV {1}/{2}    ·    {3}    ·    {4} 個執行緒\nGPU 專家 {5:N0}（{6}）    ·    預填 {7:N0} 列    ·    主機預留 {8} GiB",
                "Context {0:N0}    ·    KV {1}/{2}    ·    {3}    ·    Threads {4}\nGPU experts {5:N0} ({6})    ·    Prefill tile {7:N0} rows    ·    Host reserve {8} GiB"),
                Number(data, "ctx"), Get(data, "kv_k"), Get(data, "kv_v"), Get(data, "speculation"),
                Number(data, "threads"), Number(p, "gpu_experts"), source, Number((Map)Get(p, "reserve"), "prefill_tile"), GiB(Number(b, "host_headroom")));
            if (plan.Fits) {
                plan.Message = L.T("容量檢查通過。實際載入時會重新檢查硬件和可用空間。",
                    "Capacity check passed. Spud will check the hardware and available memory again when loading.");
            } else {
                var deficits = new List<string>();
                if (plan.Gpu > plan.GpuAvailable) deficits.Add(String.Format(L.T("顯存尚欠 {0}", "{0} more VRAM"), MiB(plan.Gpu - plan.GpuAvailable)));
                if (plan.Host > plan.HostAvailable) deficits.Add(String.Format(L.T("主機記憶體尚欠 {0}", "{0} more host memory"), MiB(plan.Host - plan.HostAvailable)));
                plan.Message = String.Format(L.T("{0}。請釋放資源或縮小上下文後再試。",
                    "You need {0}. Free up memory or shorten the context and try again."), String.Join(L.T("，", " and "), deficits));
                object choices;
                if (data.TryGetValue("alternatives", out choices) && choices is System.Collections.IEnumerable) {
                    var alt = ((System.Collections.IEnumerable)choices).OfType<Map>().FirstOrDefault(x => x.Count == 1 && x.ContainsKey("ctx"));
                    if (alt != null) plan.Suggested = Number(alt,"ctx");
                    if (alt != null) plan.Details += String.Format(L.T("\n引擎建議上下文上限  {0:N0}", "\nSuggested context limit  {0:N0}"), Number(alt,"ctx"));
                }
            }
            return plan;
        }

        static string MiB(long bytes)
        {
            return Math.Ceiling(bytes / 1048576.0).ToString("N0") + " MiB";
        }

        internal static string Failure(int code, string last)
        {
            if (code == unchecked((int)0xc0000135) || (last != null &&
                (last.Contains("amdhip64_7.dll") || last.Contains("requires AMD driver HIP"))))
                return L.T("請更新 AMD Radeon 顯示卡驅動程式，重新啟動 Windows，再試一次。便攜版毋須安裝 ROCm SDK。",
                    "Update the AMD Radeon graphics driver and restart Windows. The portable build does not need the ROCm SDK.");
            var m = Regex.Match(last ?? "", @"exceeds GPU by (\d+) bytes and host by (\d+) bytes");
            if (m.Success) return String.Format(L.T("容量不足。顯存缺額 {0}，主機記憶體缺額 {1}。請縮小上下文或釋放資源。",
                "Insufficient memory. VRAM shortfall {0}, host memory shortfall {1}. Shorten the context or free up memory."),
                MiB(Int64.Parse(m.Groups[1].Value)), MiB(Int64.Parse(m.Groups[2].Value)));
            if (String.IsNullOrWhiteSpace(last)) return String.Format(L.T("引擎提早結束，退出碼 {0}。", "The engine exited early with code {0}."), code);
            if (last.Contains("10048") || last.Contains("os error 10013") || last.Contains("Address already in use"))
                return L.T("無法使用指定的連接埠。請檢查是否已有引擎在運行，或在本機 API 伺服器更改連接埠。",
                    "Cannot bind this port. Check for a running engine or change the port in Local API server.");
            if (last.Contains("live DXGI budget exceeded")) return L.T("Windows 顯存預算不足，請釋放顯存或減少 GPU 專家。",
                "The Windows VRAM budget is too low. Free up VRAM or reduce the number of GPU experts.");
            string hint = null;
            string reason = last.ToLowerInvariant();
            if (reason.Contains("unsupported") && (reason.Contains("arch") || reason.Contains("family") || reason.Contains("gguf")))
                hint = L.T("此架構未能載入。請在下載模型頁選用已驗證的版本。","Unsupported architecture. Choose a supported model in Downloads.");
            else if (reason.Contains("checksum") || reason.Contains("digest") || reason.Contains("hash mismatch"))
                hint = L.T("驗證失敗，已停止載入。請核對版本，重新下載至新資料夾。","Verification failed. Check the revision and download into a new folder.");
            else if (reason.Contains("opening qwen4 --ple"))
                hint = L.T("在「模型」選擇配套的 .spudple，或用「建立附檔」處理 Q8_0 Engram。", "In Models, browse for the matching .spudple or use Build PLE with the Q8_0 Engram file.");
            else if (reason.Contains("spudple") || reason.Contains("sidecar") || reason.Contains("shard"))
                hint = L.T("未能讀取配套檔案。請補齊同版本的分片和附檔再試。","Check matching shards and companions before retrying.");
            else if (reason.Contains("context") && (reason.Contains("limit") || reason.Contains("exceed")))
                hint = L.T("上下文太長。請縮短上下文或開新對話。","Shorten the context or start a new chat.");
            else if (reason.Contains("weight reserve exceeded") || reason.Contains("out of memory") || reason.Contains("hiperroroutofmemory"))
                hint = L.T("可用記憶體不足，請關閉其他應用程式，改用較短上下文。","Free memory and retry with a shorter context.");
            if (hint != null) last = hint + "\n" + last;
            return last.Length <= 460 ? last : last.Substring(0,460) + "…";
        }
    }
}
