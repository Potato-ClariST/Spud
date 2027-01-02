using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Net;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Windows;
using System.Windows.Controls;
using Microsoft.Win32;

namespace SpudGui
{
    internal sealed partial class Shell
    {
        sealed class Instance
        {
            public int Pid;
            public long Born;
            public string Pipe, Model, Host, Id, Key, Lan, Tail, Executable;
        }

        Instance current;
        bool recoveryBlocked;
        string StatePath { get { return Path.Combine(home, "instance.dat"); } }
        string OptionsPath { get { return Path.Combine(home, "console.dat"); } }
        string BaseAddress
        {
            get {
                string host = current.Host;
                if (host=="0.0.0.0") host="127.0.0.1";
                if (host=="::") host="::1";
                return new UriBuilder("http",host,port).Uri.GetLeftPart(UriPartial.Authority);
            }
        }
        string Field(string id) { return Ui<TextBox>(id).Text.Trim(); }
        static readonly string[] fields = { "Model", "PagedPle", "Draft", "Projector", "DFlash", "Threads", "Experts", "Tile", "Vram",
            "Profile", "BindHost", "ApiPort", "ModelId", "QueueSize", "OutputCap" };

        // Both files contain credentials. Atomic replacement also keeps a crash
        // while saving settings from destroying the current server identity.
        void Protect(string path, object value)
        {
            var json = Encoding.UTF8.GetBytes(new JavaScriptSerializer().Serialize(value));
            try { SaveLocal(path, Convert.ToBase64String(ProtectedData.Protect(json,null,DataProtectionScope.CurrentUser))); }
            finally { Array.Clear(json,0,json.Length); }
        }

        T Restore<T>(string path)
        {
            var json = new JavaScriptSerializer();
            var bytes = ProtectedData.Unprotect(Convert.FromBase64String(json.Deserialize<string>(File.ReadAllText(path))), null, DataProtectionScope.CurrentUser);
            try { return json.Deserialize<T>(Encoding.UTF8.GetString(bytes)); }
            finally { Array.Clear(bytes,0,bytes.Length); }
        }

        string ApiSecret()
        {
            string secret = Ui<PasswordBox>("Secret").Password;
            if (secret.Any(c => c < 33 || c > 126)) throw new ArgumentException("Use printable ASCII without spaces for the API key.");
            return secret == "" ? SessionKey() : secret;
        }

        void SaveConsole()
        {
            var data = fields.ToDictionary(f => f, Field);
            data["Context"] = ContextTokens(Ui<ComboBox>("Context").Text) ?? "";
            foreach (string field in new[]{"Cache","Spec"}) data[field] = Ui<ComboBox>(field).SelectedIndex.ToString();
            data["StartupTune"] = (Ui<CheckBox>("StartupTune").IsChecked == true).ToString();
            data["Local"] = (Ui<CheckBox>("LocalAccess").IsChecked == true).ToString();
            data["Secret"] = Ui<PasswordBox>("Secret").Password;
            Protect(OptionsPath, data);
            SavePreferences();
        }

        void InitConsole()
        {
            try {
                if (File.Exists(OptionsPath)) {
                    var data = Restore<Dictionary<string,string>>(OptionsPath);
                    foreach (string field in fields) if (data.ContainsKey(field)) Ui<TextBox>(field).Text = data[field];
                    if (data["Context"] != "") {
                        Ui<ComboBox>("Context").SelectedIndex = -1;
                        Ui<ComboBox>("Context").Text = data["Context"];
                    }
                    foreach (string field in new[]{"Cache","Spec"}) Ui<ComboBox>(field).SelectedIndex = Int32.Parse(data[field]);
                    if (data.ContainsKey("StartupTune")) Ui<CheckBox>("StartupTune").IsChecked = Boolean.Parse(data["StartupTune"]);
                    Ui<CheckBox>("LocalAccess").IsChecked = Boolean.Parse(data["Local"]);
                    Ui<PasswordBox>("Secret").Password = data["Secret"];
                }
            } catch (Exception e) { Status(e.Message,true); }
            Ui<PasswordBox>("Secret").PasswordChanged+=delegate {
                if (Ui<PasswordBox>("Secret").Password.Length>0) Ui<CheckBox>("LocalAccess").IsChecked=false;
            };
            Button("Save").Click += delegate {
                try {
                    ConfigureApi(new List<string>());
                    ApiSecret();
                    SaveConsole();
                    Status(L.T("已儲存設定。","Settings saved."));
                } catch (Exception e) { Status(e.Message,true); }
            };
            foreach (string id in new[]{"Draft","Projector","DFlash"}) {
                string name = id;
                Button(id+"Browse").Click += delegate {
                    var dialog = new OpenFileDialog { Filter="GGUF|*.gguf", CheckFileExists=true };
                    if (dialog.ShowDialog(window)==true) Ui<TextBox>(name).Text = dialog.FileName;
                };
                Ui<TextBox>(name).TextChanged += delegate { Invalidate(); };
            }
            Ui<TextBox>("Profile").TextChanged += delegate { Invalidate(); };
            foreach (string name in new[]{"Cache","Spec"}) Ui<ComboBox>(name).SelectionChanged += delegate { Invalidate(); };
            Button("InspectProfile").Click += delegate {
                Run("InspectProfile", L.T("正在讀取調校結果…","Reading saved settings…"), async token => {
                    var args = Args("optimize");
                    args.Add("--show");
                    string json = await Tool("spud.exe",args.ToArray(),token);
                    var profile = new JavaScriptSerializer { MaxJsonLength=16*1024*1024 }.Deserialize<Dictionary<string,object>>(json);
                    var settings = (Dictionary<string,object>)profile["settings"];
                    string details = String.Join("    ·    ",settings.Where(p=>p.Value!=null && !(p.Value is System.Collections.IEnumerable && !(p.Value is string)))
                        .Select(p=>p.Key.Replace('_',' ')+"  "+p.Value));
                    Ui<TextBox>("ProfileResult").Text = profile["environment"]+"    ·    "+profile["profile_status"]+"    ·    "+profile["speculation"]+
                        Environment.NewLine+details+Environment.NewLine+profile["profile_path"];
                    Show("ProfileResult",true);
                    Ui<ScrollViewer>("HomePage").ScrollToEnd();
                    Status(L.T("已讀取設定檔。","Profile read."));
                });
            };
            try {
                if (File.Exists(StatePath)) {
                    var saved = Restore<Instance>(StatePath);
                    Process live = null;
                    try { live = Process.GetProcessById(saved.Pid); } catch (ArgumentException) { }
                    if (live != null && !live.HasExited && live.StartTime.ToUniversalTime().Ticks == saved.Born &&
                        String.Equals(live.MainModule.FileName, saved.Executable, StringComparison.OrdinalIgnoreCase) &&
                        String.Equals(Path.GetFileName(saved.Executable),"spud.exe",StringComparison.OrdinalIgnoreCase)) {
                        current = saved;
                        server = live;
                        key = saved.Key;
                        sharedLan = saved.Lan;
                        sharedTail = saved.Tail;
                        var lan = Ui<ComboBox>("LanAddress");
                        foreach (ComboBoxItem choice in lan.Items) {
                            if (sharedLan!=null && Equals(choice.Tag,sharedLan)) {
                                lan.SelectedItem=choice;
                                Ui<CheckBox>("LanAccess").IsChecked=true;
                            }
                        }
                        Ui<CheckBox>("TailAccess").IsChecked=sharedTail!=null && sharedTail==tailAddress;
                        Status(L.T("正在重新連線…","Reconnecting…"));
                    } else {
                        if (live != null) live.Dispose();
                        File.Delete(StatePath);
                    }
                }
            } catch (Exception e) {
                recoveryBlocked = true;
                Status("Cannot validate the existing server. Check " + StatePath + " before starting another server. " + e.Message,true);
            }
            InitMonitor();
        }

        void RuntimeArgs(List<string> args, string action)
        {
            var profile = Field("Profile");
            if (!Regex.IsMatch(profile, @"^[A-Za-z0-9_-]{1,48}$")) throw new ArgumentException("Enter a profile name using letters, digits, _ or -.");
            bool autoPlacement = args.Count == 3 || (args.Count == 5 && args[3] == "--ple");
            args.AddRange(new[]{"--environment",profile});
            int kv = Ui<ComboBox>("Cache").SelectedIndex, spec = Ui<ComboBox>("Spec").SelectedIndex;
            if (Field("DFlash")!="") {
                if (Field("Draft")!="" || Field("Projector")!="" || spec!=0 || kv>1)
                    throw new ArgumentException(L.T("DFlash-2 需要自動推測解碼及自動或 Q8 / Q8 快取。請先清除視覺投影和 Nano MTP。",
                        "Use Auto speculation and Auto or Q8 / Q8 cache for DFlash-2. Clear the vision projector and Nano MTP first."));
                string draft = LocalPath(Field("DFlash"));
                if (!IsGguf(draft) || !File.Exists(draft) || String.Equals(draft,ModelPath(),StringComparison.OrdinalIgnoreCase))
                    throw new ArgumentException(L.T("請選擇與主模型不同的 DFlash-2 GGUF 草稿檔。",
                        "Choose a separate, existing DFlash-2 GGUF draft model."));
                args.AddRange(new[]{"--dflash2",draft});
            }
            if (action=="serve" && autoPlacement && kv==0 && spec==0 && Field("Draft")=="" && Field("Projector")=="" &&
                Ui<CheckBox>("StartupTune").IsChecked==true)
                args.Add("--tune-on-start");
            if (kv>0) args.AddRange(new[]{"--kv-v", new[]{"","q8","q4","nvfp4"}[kv]});
            if (spec==1) args.Add("--no-mtp");
            if (spec==2) args.Add("--ngram");
            if (action=="optimize") {
                if (Field("Draft")!="" || Field("Projector")!="" || spec>2)
                    throw new ArgumentException("Use Auto speculation and remove optional GGUF companions for optimization.");
                return;
            }
            if (kv==3) args.AddRange(new[]{"--kv-k","nvfp4"});
            if (spec>2) args.AddRange(new[]{"--fused-decode","--device-routing",spec==3?"--mtp-1":"--mtp-2"});
            foreach (string name in new[]{"Projector","Draft"}) {
                if (Field(name)=="") continue;
                var path = LocalPath(Field(name));
                if (!IsGguf(path) || !File.Exists(path)) throw new FileNotFoundException("Choose an existing companion GGUF.");
                if (name=="Draft" && spec!=0) throw new ArgumentException("Use Auto speculation with a Nano MTP file.");
                args.AddRange(new[]{name=="Draft"?"--mtp":"--mmproj",path});
            }
        }

        Task Start(CancellationToken token)
        {
            if (server != null || recoveryBlocked) throw new InvalidOperationException("Check the existing server before starting.");
            token.ThrowIfCancellationRequested();
            var args = Args("serve");
            ConfigureApi(args);
            key = ApiSecret();
            SaveConsole();
            current = new Instance { Pipe=Guid.NewGuid().ToString("N"), Model=Path.GetFileName(ModelPath()),
                Key=key, Id=Field("ModelId"), Host=IPAddress.Parse(Field("BindHost")).ToString(),
                Executable=Exe("spud.exe"), Lan=sharedLan, Tail=sharedTail };
            using (var worker = new Worker(current.Executable,args.ToArray(),key,null)) {
                server = worker.LaunchServer(current.Pipe, p => {
                    current.Pid = p.Id;
                    current.Born = p.StartTime.ToUniversalTime().Ticks;
                    Protect(StatePath,current);
                });
            }
            Remember();
            Go("Dashboard");
            Status(args.Contains("--tune-on-start")
                ? L.T("正在驗證模型，缺少設定時會自動調校。可按停止取消。","Verifying model and tuning if needed. Choose Stop to cancel.")
                : L.T("正在驗證並載入模型…","Verifying and loading model…"));
            return Task.FromResult(0);
        }

        void ClearServer()
        {
            StartupProgress(null);
            if (server!=null) server.Dispose();
            port=0;
            server=null;
            current=null;
            key=sharedLan=sharedTail=null;
            inferenceActive=false;
            ResetMonitor();
            try { File.Delete(StatePath); } catch (IOException e) { Status(e.Message,true); }
            Refresh();
        }

        bool ConfirmStop()
        {
            return !inferenceActive || ConfirmCancellation(L.T("停止伺服器將中斷現有請求。繼續？",
                "Stopping the server interrupts active and queued requests. Continue?"));
        }

        static async Task StopProcess(Process server)
        {
            if (!server.HasExited) {
                server.Kill();
                if (!await Task.Run(() => server.WaitForExit(15000))) throw new TimeoutException("The server is still stopping.");
            }
        }

        async Task Stop(CancellationToken token)
        {
            if (server==null) return;
            token.ThrowIfCancellationRequested();
            await StopProcess(server);
            ClearServer();
            Invalidate();
            Status(L.T("已卸載模型。","Server stopped and model unloaded."));
        }

        async Task Restart(CancellationToken token)
        {
            await Stop(token);
            await Start(token);
        }
    }
}
