using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Threading;
using Microsoft.Win32.SafeHandles;

namespace SpudGui
{
    // Only redraw on a changed 1 Hz sample or a layout/theme change.
    sealed class Trend : FrameworkElement
    {
        readonly double[] values = new double[60];
        readonly string color;
        public Trend(string resource) { color=resource; }
        public void Clear() { Array.Clear(values,0,60); InvalidateVisual(); }
        public void Push(double value)
        {
            if (value==0 && values.All(x => x==0)) return;
            Array.Copy(values,1,values,0,59);
            values[59]=value;
            InvalidateVisual();
        }
        protected override void OnRender(DrawingContext dc)
        {
            double w=ActualWidth, h=ActualHeight-2, peak=values.Max();
            if (w<2 || h<1) return;
            var line=new Pen((Brush)FindResource("Line"),1);
            for (int i=0;i<=3;i++) dc.DrawLine(line,new Point(0,h*i/3+1),new Point(w,h*i/3+1));
            var brush=(SolidColorBrush)FindResource(color);
            if (peak<=0) return;
            var path=new StreamGeometry();
            using (var g=path.Open()) {
                g.BeginFigure(new Point(0,h+1),true,false);
                for (int i=0;i<60;i++)
                    g.LineTo(new Point(w*i/59,1+h*(1-.94*values[i]/peak)),i!=0,false);
                g.LineTo(new Point(w,h+1),false,false);
            }
            path.Freeze();
            var c=brush.Color;
            var fill=new LinearGradientBrush(Color.FromArgb(65,c.R,c.G,c.B),Color.FromArgb(4,c.R,c.G,c.B),90);
            dc.DrawGeometry(fill,new Pen(brush,1.8),path);
        }
    }

    internal sealed partial class Shell
    {
        // Read-only wire DTOs, populated by JavaScriptSerializer.
#pragma warning disable 0649
        sealed class Snapshot {
            public int port, context;
            public ulong[] dxgi;
            public Settings settings;
            public Health queue;
            public Session session;
        }
        sealed class Settings { public Placement placement; public bool cpu; public string kv, speculation, profile; public int tile; public int? experts, threads; }
        sealed class Health {
            public int active,queued,queue_size;
            public string active_stage;
            public long active_ms,progress_age_ms;
            public long queue_rejections,cancelled_active,cancelled_waits,oldest_wait_ms;
        }
        class Counts { public long prompt,cached,generated,accepted,proposed; }
        sealed class Session : Counts { public long completed; public Sample[] recent; public Sample live; }
        sealed class Sample : Counts {
            public long time;
            public double? prefill_tps, decode_tps, ttft_s;
            public bool stream;
        }
#pragma warning restore 0649

        readonly DispatcherTimer timer=new DispatcherTimer { Interval=TimeSpan.FromSeconds(1) };
        readonly Trend prefill=new Trend("Accent"), decode=new Trend("Blue");
        Hardware hardware;
        bool polling;
        long shown=-1;
        long lastCompleted;
        ulong adapter;

        [DllImport("kernel32.dll")] static extern bool GetNamedPipeServerProcessId(SafeFileHandle pipe,out int pid);
        [DllImport("kernel32.dll", CharSet=CharSet.Unicode, SetLastError=true)]
        static extern SafeFileHandle CreateFileW(string name, uint access, uint share, IntPtr security, uint disposition, uint flags, IntPtr template);
        static Snapshot ReadSnapshot(Instance instance)
        {
            // Try once per tick. The server recreates its pipe after each snapshot.
            const uint read=0x80000000, openExisting=3, sqosPresent=0x100000, identification=0x10000;
            using (var pipe=CreateFileW(@"\\.\pipe\Spud-"+instance.Pipe, read, 0, IntPtr.Zero, openExisting,
                                        sqosPresent | identification, IntPtr.Zero)) {
                if (pipe.IsInvalid) return null;
                int pid;
                if (!GetNamedPipeServerProcessId(pipe,out pid) || pid!=instance.Pid)
                    throw new IOException("Unexpected monitor process.");
                using (var stream=new FileStream(pipe,FileAccess.Read))
                using (var reader=new StreamReader(stream)) {
                    var line=reader.ReadLine();
                    if (line==null) throw new IOException("No snapshot.");
                    return new JavaScriptSerializer {MaxJsonLength=65536}.Deserialize<Snapshot>(line);
                }
            }
        }

        void InitMonitor()
        {
            Ui<Border>("PrefillChart").Child=prefill;
            Ui<Border>("DecodeChart").Child=decode;
            Button("SeeRequests").Click+=delegate {Go("Stats");};
            hardware=new Hardware();
            timer.Tick+=delegate {Poll();};
            window.Loaded+=delegate {ResumeMonitor();};
            window.StateChanged+=delegate {ResumeMonitor();};
            ResetMonitor();
        }

        void ResumeMonitor()
        {
            timer.Stop();
            if (closed || window.WindowState==WindowState.Minimized) {
                prefill.Clear(); decode.Clear(); lastCompleted=-1;
                return;
            }
            Poll();
            timer.Start();
        }
        void ReleaseConsole()
        {
            timer.Stop();
            if (server!=null) server.Dispose();
            if (!polling) hardware.Dispose();
        }
        void Set(string field,string value)
        {
            var t=Ui<TextBlock>(field);
            if (t.Text!=value) t.Text=value;
        }
        void ResetMonitor()
        {
            Show("PlacementCard",false);
            Set("ProcessMemory","");
            adapter=0;
            shown=-1;
            lastCompleted=-1;
            prefill.Clear(); decode.Clear();
            foreach (string id in new[]{"Prefill","Decode","TTFT","Reuse","ContextUse","Mtp","VramUse","ActiveCount","QueuedCount","CompletedCount"}) Set(id,"—");
            foreach (string id in new[]{"Uptime","TTFTDetail","ReuseDetail","ContextUseDetail","MtpDetail","Waiting"}) Set(id,"");
            Set("Headroom",L.T("DXGI 餘額    —","DXGI headroom    —"));
            Set("Runtime",L.T("只支援 AMD gfx1201 顯示卡。關閉視窗後，可從系統匣停止伺服器。","AMD gfx1201 only. After closing this window, use the system tray to stop the server."));
            Show("RequestStage",false);
            Set("Tokens",L.T("暫無已完成的請求","No completed requests"));
            Set("Totals",L.T("啟動伺服器後即可監察所有 API 用戶端。","Start the server to monitor all API clients."));
            Ui<ProgressBar>("VramUseBar").Value=0;
            Ui<StackPanel>("History").Children.Clear();
        }

        async void Poll()
        {
            if (closed || polling || window.WindowState==WindowState.Minimized) return;
            polling=true;
            var instance=current;
            var owner=server;
            try {
                if (owner!=null && owner.HasExited && operation==null) {
                    int code=owner.ExitCode;
                    var report=Path.Combine(home,instance.Pipe+".error");
                    ClearServer();
                    string reason=File.Exists(report)?File.ReadAllText(report):null;
                    Status(Plan.Failure(code,reason),true);
                    if (reason!=null) File.Delete(report);
                    return;
                }
                Snapshot data=null;
                TuneEvent trial=null;
                await Task.Run(delegate {
                    if (owner!=null) {
                        try { data=ReadSnapshot(instance); }
                        catch (TimeoutException) {}
                        catch (IOException) {}
                        if (data==null && port==0)
                            trial=ReadStartupTrial(Path.Combine(home,instance.Pipe+".tune"));
                    }
                    hardware.Sample(data!=null && data.dxgi!=null ? data.dxgi[2] : adapter);
                });
                if (closed || owner!=server || window.WindowState==WindowState.Minimized) return;
                MeterPercent("Cpu",hardware.Cpu);
                MeterPercent("GpuLoad",hardware.Gpu);
                if (hardware.Total>0) Meter("Ram",hardware.Used,hardware.Total);
                long ws=0;
                if (owner!=null && !owner.HasExited) { owner.Refresh(); ws=owner.WorkingSet64; }
                using (var self=Process.GetCurrentProcess())
                    Set("ProcessMemory",String.Format(L.T("推理 RAM    {0}    ·    控制台 RAM    {1:N0} MiB","Inference RAM    {0}    ·    Console RAM    {1:N0} MiB"),ws>0?Size(ws):"—",self.WorkingSet64/1048576.0));
                if (owner==null) return;
                StartupProgress(trial);
                Set("Uptime",(DateTime.UtcNow-owner.StartTime.ToUniversalTime()).ToString(@"hh\:mm\:ss"));
                if (data==null) {
                    Show("PlacementCard",false);
                    Show("RequestStage",false);
                    if (port!=0) {
                        Set("Service",L.T("重新連線中","Reconnecting"));
                        Button("Browser").IsEnabled=Button("CopyEndpoint").IsEnabled=false;
                    }
                    return;
                }
                if (port!=data.port || !Button("Browser").IsEnabled) {
                    port=data.port;
                    Refresh();
                    Status(L.T("已連線。","Connected to server process ") + owner.Id);
                }
                Display(data);
                DisplayPlacement(data.settings==null ? null : data.settings.placement, ws, data.dxgi);
            } catch (Exception e) { if (!closed) Status(e.Message,true); }
            finally { polling=false; if (closed) hardware.Dispose(); }
        }

        void MeterPercent(string id,double? n)
        {
            Set(id,n.HasValue ? n.Value.ToString("0")+"%" : "—");
            Ui<ProgressBar>(id+"Bar").Value=n??0;
        }

        static string Percent(long n,long d) { return d==0?"—":(100.0*n/d).ToString(n<d && n>0.999*d ? "0.##" : "0.#")+"%"; }
        static string Rate(double? n) { return n.HasValue ? n.Value.ToString("N1") : "—"; }
        static string TimeToFirst(Sample s) { return s!=null && s.ttft_s.HasValue ? (s.ttft_s.Value*1000).ToString("N0")+" ms" : "—"; }

        static string RequestPhase(string stage)
        {
            switch (stage) {
                case "dispatch": return L.T("等待推理程序接收請求","Waiting for the worker");
                case "loading": return L.T("載入模型","Loading model");
                case "memory": return L.T("檢查 GPU 及系統記憶體","Checking GPU and system memory");
                case "cache": return L.T("準備快取","Preparing cache");
                case "prefill": return L.T("處理輸入","Processing prompt");
                case "placement": return L.T("準備專家權重","Preparing expert weights");
                case "first_token": return L.T("生成首個 token","Generating first token");
                case "decode": return L.T("生成回覆","Generating reply");
                case "finishing": return L.T("完成請求中","Finishing request");
                default: return L.T("準備輸入","Preparing input");
            }
        }

        void DisplayActivity(Health h, Sample live)
        {
            bool stalled=h.active>0 && h.progress_age_ms>=120000;
            Set("Service",stalled ? L.T("無回應","Unresponsive") : L.T("運行中","Running"));
            Show("RequestStage",h.active>0);
            if (h.active==0) return;
            string text=RequestPhase(h.active_stage)+"  ·  "+h.active_ms/1000+" s";
            if (live!=null) text+="  ·  "+(live.generated>0
                ? live.generated.ToString("N0")+L.T(" 個輸出 token"," tokens generated")
                : live.prompt.ToString("N0")+L.T(" 個輸入 token"," prompt tokens"));
            if (h.queued>0) text+="  ·  "+h.queued+L.T(" 個排隊中"," queued");
            if (h.progress_age_ms>=15000)
                text+="  ·  "+String.Format(L.T("{0} 秒未有新進度","No progress for {0} s"),h.progress_age_ms/1000);
            if (stalled) text+=L.T("。請重新啟動伺服器後再試。",". Restart the server and retry.");
            Ui<TextBlock>("RequestStage").SetResourceReference(TextBlock.ForegroundProperty,stalled?"Warning":"Accent");
            Set("RequestStage",text);
        }

        void Display(Snapshot data)
        {
            var h=data.queue;
            var session=data.session;
            var last=session.recent.FirstOrDefault();
            inferenceActive=h.active>0;
            var live=inferenceActive ? session.live : null;
            DisplayActivity(h,live);
            var sample=inferenceActive ? live : last;
            if (sample==null) {
                Set("Prefill","—");
                Set("Decode","—");
            }
            var settings=data.settings;
            Set("Runtime",String.Format(L.T("{0}   ·   上下文 {1:N0}   ·   {2}","{0}   ·   {1:N0} context   ·   {2}"),current.Id,data.context,settings==null ? "" : settings.cpu ? "CPU · FP32" :
                String.Format(L.T("KV {0}   ·   推測 {1}   ·   預填 {2:N0}   ·   設定檔 {3}{4}","KV {0}   ·   Speculation {1}   ·   Tile {2:N0}   ·   Profile {3}{4}"),settings.kv=="q4"?"q8/q4":settings.kv,
                    settings.speculation,settings.tile,settings.profile,settings.experts.HasValue?"   ·   "+settings.experts+L.T(" GPU 專家   ·   "," GPU experts   ·   ")+settings.threads+L.T(" 執行緒"," threads"):"")));
            if (data.dxgi!=null) {
                adapter=data.dxgi[2];
                long used=(long)data.dxgi[0], budget=(long)data.dxgi[1];
                Meter("VramUse",used,budget);
                Set("Headroom",L.T("DXGI 餘額    ","DXGI headroom    ")+Plan.GiB(budget-used)+" GiB");
            } else {
                Set("Headroom",L.T("未能讀取 DXGI","DXGI unavailable")); Set("VramUse","—"); Ui<ProgressBar>("VramUseBar").Value=0;
            }
            Set("ActiveCount",h.active.ToString()); Set("QueuedCount",h.queued.ToString()); Set("CompletedCount",session.completed.ToString("N0"));
            Set("Tokens",String.Format(L.T("{0:N0} 輸入    ·    {1:N0} 輸出","{0:N0} input    ·    {1:N0} output"),session.prompt,session.generated));
            Set("Totals",String.Format(L.T("完成 {0:N0}    ·    輸入 {1:N0}    ·    快取 {2:N0}    ·    生成 {3:N0}    ·    MTP {4} / {5}","{0:N0} completed    ·    {1:N0} prompt    ·    {2:N0} cached    ·    {3:N0} generated    ·    MTP {4} / {5}"),
                session.completed,session.prompt,session.cached,session.generated,session.accepted,session.proposed));
            Set("Waiting",String.Format(L.T("處理中 {0}    ·    排隊 {1} / {2}    ·    最長等候 {3} ms    ·    拒絕 {4}    ·    取消 {5}","{0} active    ·    {1} / {2} queued    ·    Oldest wait {3} ms    ·    {4} rejected    ·    {5} cancelled"),
                h.active,h.queued,h.queue_size,h.oldest_wait_ms,h.queue_rejections,h.cancelled_waits+h.cancelled_active));
            if (shown!=session.completed && page=="Stats") DrawHistory(session);
            bool updated=lastCompleted>=0 && session.completed>lastCompleted;
            lastCompleted=session.completed;
            prefill.Push(live!=null && live.generated==0 ? live.prefill_tps??0 : updated ? last.prefill_tps??0 : 0);
            prefill.ToolTip=live==null?"Most recent prefill throughput":"Live prefill average";
            decode.ToolTip=live==null?"Most recent decode throughput":"Live decode average";
            decode.Push(live!=null ? live.decode_tps??0 : updated ? last.decode_tps??0 : 0);
            if (sample==null) return;
            Set("Prefill",Rate(sample.prefill_tps)); Set("Decode",Rate(sample.decode_tps));
            Set("TTFT",TimeToFirst(last)); Set("TTFTDetail",L.T("上次完成","Last completed"));
            Set("Reuse",Percent(sample.cached,sample.prompt)); Set("ReuseDetail",sample.cached.ToString("N0")+L.T(" 已快取"," cached"));
            long usedTokens=sample.prompt+sample.generated;
            Set("ContextUse",Percent(usedTokens,data.context)); Set("ContextUseDetail",String.Format("{0:N0} / {1:N0}",usedTokens,data.context));
            Set("Mtp",Percent(session.accepted,session.proposed)); Set("MtpDetail",session.proposed==0?L.T("未有建議","No proposals"):String.Format("{0:N0} / {1:N0}",session.accepted,session.proposed));
        }

        void DrawHistory(Session session)
        {
            shown=session.completed;
            var list=Ui<StackPanel>("History");
            list.Children.Clear();
            Action<string[],bool> add=(cells,header)=>{
                var row=new System.Windows.Controls.Primitives.UniformGrid { Columns=cells.Length, Margin=new Thickness(0,8,0,8) };
                foreach (string cell in cells) {
                    var label=new TextBlock {Text=cell, FontSize=12};
                    if (header) label.Style=(Style)window.FindResource("Muted");
                    row.Children.Add(label);
                }
                list.Children.Add(row);
            };
            add(!L.English ? new[]{"時間","模式","輸入","快取","輸出","首個 token","預填 t/s","解碼 t/s","MTP"} : new[]{"Local time","Mode","Prompt","Cached","Output","TTFT","Prefill t/s","Decode t/s","MTP"},true);
            foreach (var s in session.recent)
                add(new[]{DateTimeOffset.FromUnixTimeSeconds(s.time).LocalDateTime.ToString("HH:mm:ss"),
                    s.stream?"SSE":"JSON",s.prompt.ToString("N0"),s.cached.ToString("N0"),s.generated.ToString("N0"),
                    TimeToFirst(s),Rate(s.prefill_tps),Rate(s.decode_tps),Percent(s.accepted,s.proposed)},false);
        }
    }
}
