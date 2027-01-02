using System;
using System.IO;
using System.Linq;
using System.Net.NetworkInformation;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Media.Imaging;

namespace SpudGui
{
    internal sealed partial class Shell
    {
        internal void SimulateRequest(long age)
        {
            DisplayActivity(new Health { active=age<0 ? 0 : 1, active_stage="first_token",
                active_ms=age+300, progress_age_ms=age, queued=1 },null);
        }
        internal bool Released { get { return closed && !timer.IsEnabled && server == null; } }
        internal int ServerPid { get { return server.Id; } }
        internal void DropModels(params string[] files) { OpenFile(FirstModel(files)); }
        internal static bool CheckCatalog()
        {
            return catalog.All(o => IsGguf(o.File) && o.Source != TableSource) &&
                catalog[0].Quant == null && !catalog[0].Preview &&
                catalog.Count(o => o.Quant != null && o.Source == QwenSource &&
                    o.Links.Split('\n').Length == 2 && !o.Links.Contains("-00002-of-") &&
                    o.Links.EndsWith(o.Table + " " + PleHash) && o.Total == o.Bytes + 21845823488L) == 2;
        }
        internal static bool CheckResumedModel(string root)
        {
            var offer = catalog.First(o => o.Quant != null);
            var rest = offer.Links.Split(new[]{Environment.NewLine}, StringSplitOptions.None).Skip(1).ToArray();
            if (CompletedQwen(rest, Path.Combine(root, "missing")) != null) return false;
            return CompletedQwen(rest, root) == Path.Combine(root, offer.File) &&
                CompletedQwen(new[]{"https://example.invalid/" + offer.Table}, root) == null;
        }
        internal bool StartupTrial() { return Args("serve").Contains("--tune-on-start"); }
        internal string[] LaunchArgs(string action) { return Args(action).ToArray(); }
        internal void ShowStartupTrial(string path) { StartupProgress(ReadStartupTrial(path)); }
        internal static bool CheckInspectionSchema()
        {
            const string json = @"{""schema"":1,""compatibility"":{""convertible"":true,""native_hip"":{
              ""version"":1,""rdna4"":{""supported"":false,""reason"":""adapter reason""},""vision"":null}}}";
            var report = new System.Web.Script.Serialization.JavaScriptSerializer().Deserialize<PackReport>(json);
            return DescribePack(report).Contains("adapter reason");
        }
    }

    static class Smoke
    {
        static Shell shell;
        static Application app;
        static string root;
        static void Check(bool ok, string reason) { if (!ok) throw new Exception(reason); }
        static T Ui<T>(string id) where T : FrameworkElement { return shell.Ui<T>(id); }
        static string Label(string id) { return Ui<TextBlock>(id).Text; }
        static void Press(string id)
        {
            Check(Ui<Button>(id).IsEnabled,id+" is disabled");
            Ui<Button>(id).RaiseEvent(new RoutedEventArgs(Button.ClickEvent));
        }
        static void Capture(string name)
        {
            var body=(FrameworkElement)shell.window.Content;
            body.UpdateLayout();
            var image=new RenderTargetBitmap((int)body.ActualWidth,(int)body.ActualHeight,96,96,PixelFormats.Pbgra32);
            image.Render(body);
            var png=new PngBitmapEncoder();
            png.Frames.Add(BitmapFrame.Create(image));
            using (var output=File.Create(Path.Combine(root,name+".png"))) png.Save(output);
        }

        static Shell Create(string bin)
        {
            var shell=new Shell(bin,Path.Combine(root,"Spud","Desktop"));
            shell.window.ShowActivated=false;
            shell.window.ShowInTaskbar=false;
            shell.window.WindowStartupLocation=WindowStartupLocation.Manual;
            shell.window.Left=-5000;
            return shell;
        }

        static void Open(string bin)
        {
            shell=Create(bin);
            shell.window.Show();
        }
        // A copy in the isolated test folder exercises the real worker pipes and cancellation.
        static int TuneWorker(string[] args)
        {
            if (!args.Contains("--suite") || Environment.GetEnvironmentVariable("SPUD_TUNE_PROGRESS") != "1") return 2;
            Console.Error.WriteLine(@"@tune {""stage"":""measure"",""step"":2,""total"":7,""round"":1,""runs"":3,""settings"":{""threads"":8,""gpu_experts"":3210,""prefill_chunk"":2048,""ple_queue_depth"":16,""prefill_loan"":true}}");
            for (int i=0;i<500 && !File.Exists("next-trial");i++) System.Threading.Thread.Sleep(20);
            Console.Error.WriteLine(@"@tune {""stage"":""direct"",""step"":3,""round"":2,""runs"":3,""speculation"":""ngram"",""settings"":{""gpu_mib"":12800,""prefill_chunk"":4096}}");
            System.Threading.Thread.Sleep(15000);
            return 3;
        }

        static async Task CheckTuning()
        {
            Press("HomeNav");
            var tools=Ui<Expander>("ModelTools");
            Check(!tools.IsExpanded && !Ui<Button>("Tune").IsVisible && !Ui<Border>("MemoryResult").IsVisible &&
                Ui<Button>("Start").IsVisible && Ui<Button>("Start").IsEnabled,"default model actions");
            Capture("models");
            tools.IsExpanded=true;
            shell.window.UpdateLayout();
            Check(new[]{"Plan","Verify","InspectProfile","Tune"}.All(id=>Ui<Button>(id).IsVisible),"optional model actions");
            string snapshot=Path.Combine(root,"startup.tune");
            using (var temp=new FileStream(snapshot,FileMode.CreateNew,FileAccess.Write,FileShare.ReadWrite|FileShare.Delete,
                                           4096,FileOptions.DeleteOnClose)) {
                var bytes=System.Text.Encoding.UTF8.GetBytes(@"{""stage"":""probe"",""step"":2,""gpu_experts"":3420}");
                temp.Write(bytes,0,bytes.Length);
                temp.Flush();
                shell.ShowStartupTrial(snapshot);
                Check(Label("TuneStage").Contains("Startup tuning") && Label("Status").Contains("3420"),"startup trial");
            }
            shell.ShowStartupTrial(snapshot);
            Check(!Ui<TextBlock>("TuneStage").IsVisible,"stale startup trial");
            Press("Tune");
            Press("DashboardNav");
            Press("QuickModel");
            Check(!Ui<TextBox>("Model").IsEnabled && !Ui<Button>("Start").IsEnabled &&
                Ui<ScrollViewer>("HomePage").IsEnabled && Ui<Button>("Cancel").IsEnabled,"read-only model navigation");
            for (int i=0;i<250 && !Label("Status").Contains("3210");i++) await Task.Delay(20);
            Check(Label("TuneStage").Contains("Round 1/3") && Label("TuneStage").Contains("2/7") &&
                Label("Status").Contains("3210 GPU experts") && Label("Status").Contains("2048 prefill rows"),Label("Status"));
            string firstHeading=Label("TuneStage");
            for (int i=0;i<120 && firstHeading==Label("TuneStage");i++) await Task.Delay(20);
            Check(firstHeading!=Label("TuneStage") && Label("Status").Contains("3210"),"elapsed time during long trial");
            Capture("tuning");
            Press("JobsNav");
            var row=(Border)Ui<StackPanel>("JobRows").Children[0];
            Check(((TextBlock)row.Tag).Text.Contains("3210"),"live task settings");
            File.WriteAllText(Path.Combine(root,"next-trial"),"");
            for (int i=0;i<250 && !((TextBlock)row.Tag).Text.Contains("N-gram");i++) await Task.Delay(20);
            Check(((TextBlock)row.Tag).Text.Contains("12800 MiB"),"next trial in task list");
            Press("GeneralNav");
            Press("HomeNav");
            Check(Label("TuneStage").Contains("Round 2/3") && Label("Status").Contains("4096") &&
                !Ui<Button>("Tune").IsEnabled && Ui<ScrollViewer>("HomePage").IsVisible,"return to Models");
            Press("Cancel");
            for (int i=0;i<250 && !Ui<Button>("Start").IsEnabled;i++) await Task.Delay(20);
            Check(!Ui<TextBlock>("TuneStage").IsVisible && Label("Status").Contains("Cancelled") &&
                Ui<Button>("Tune").IsEnabled,"cancel tuning");
            Console.WriteLine("Model actions, live tuning, navigation and cancellation passed.");
        }

        static int UpdatesWorker()
        {
            string file = Path.Combine("Spud", "Desktop", "updates.json");
            string mode = File.Exists(file) ? File.ReadAllText(file) : "\"stable\"";
            if (File.Exists("offline")) return 1;
            if (mode == "\"beta\"")
                Console.WriteLine(@"{""channel"":""beta"",""update"":{""tag"":""v2.0.0-beta.3"",""prerelease"":true}}");
            else if (mode == "\"stable\"")
                Console.WriteLine(@"{""channel"":""stable"",""update"":{""tag"":""v1.2.0"",""prerelease"":false}}");
            else return 2;
            return 0;
        }

        static async Task WaitForCheck()
        {
            for (int i=0;i<250 && !Ui<Button>("CheckUpdates").IsEnabled;i++) await Task.Delay(20);
            Check(Ui<Button>("CheckUpdates").IsEnabled,"update check timed out");
        }

        static async Task CheckUpdates()
        {
            await WaitForCheck();
            var channel = Ui<ComboBox>("UpdateChannel");
            Check(channel.SelectedIndex == 0 && Ui<Button>("OpenRelease").IsVisible &&
                Label("ReleaseLabel").Contains("v1.2.0"), "stable release on launch");
            Press("GeneralNav");
            Ui<ScrollViewer>("GeneralPage").ScrollToBottom();
            shell.window.UpdateLayout();
            Check(channel.IsVisible && channel.IsEnabled && Ui<Button>("CheckUpdates").IsVisible &&
                channel.Items.Cast<ComboBoxItem>().Select(item => (string)item.Content)
                    .SequenceEqual(new[] { "Stable only", "Stable and Beta", "Off" }), "English update controls");
            channel.SelectedIndex = 1;
            await WaitForCheck();
            Check(Label("ReleaseLabel").Contains("v2.0.0-beta.3"),"beta update");
            Ui<ComboBox>("LanguageChoice").SelectedIndex = 0;
            Check(Label("ReleaseLabel").Contains("預發佈版"),"localized release");
            Check(channel.Items.Cast<ComboBoxItem>().Select(item => (string)item.Content)
                .SequenceEqual(new[] { "只限正式版", "正式版及 Beta", "關閉" }) &&
                Equals(Ui<Button>("CheckUpdates").Content, "立即檢查"), "Chinese update controls");
            Ui<ComboBox>("LanguageChoice").SelectedIndex = 1;
            string settings = Path.Combine(root, "Spud", "Desktop", "updates.json");
            File.WriteAllText(settings, "\"stable\"");
            Press("CheckUpdates");
            await WaitForCheck();
            Check(channel.SelectedIndex == 0 && Label("ReleaseLabel").Contains("v1.2.0"), "CLI changed to stable");
            File.WriteAllText(settings, "\"off\"");
            Press("CheckUpdates");
            Check(channel.SelectedIndex == 2 && !Ui<Button>("OpenRelease").IsVisible &&
                !Ui<Button>("CheckUpdates").IsEnabled, "CLI opt-out clears stale release");
            File.WriteAllText(settings, "\"beta\"");
            channel.IsDropDownOpen = true;
            channel.IsDropDownOpen = false;
            Check(channel.SelectedIndex == 1 && Ui<Button>("CheckUpdates").IsEnabled &&
                !Ui<Button>("OpenRelease").IsVisible, "CLI opt-in without an automatic check");
            File.WriteAllText(Path.Combine(root, "offline"), "");
            Press("CheckUpdates");
            await WaitForCheck();
            Check(!Ui<Button>("OpenRelease").IsVisible && Label("UpdateStatus").Contains("Could not"),
                "failed check clears old banner");
            channel.SelectedIndex = 0;
            channel.SelectedIndex = 2;
            await Task.Delay(100);
            Check(!Ui<Button>("CheckUpdates").IsEnabled && Label("UpdateStatus").Contains("off") &&
                !Ui<Button>("OpenRelease").IsVisible, "cancel on opt-out");
            Press("DashboardNav");
            Console.WriteLine("Startup release, beta channel, localization, offline and opt-out passed.");
        }

        static async Task Offline()
        {
            Environment.SetEnvironmentVariable("SPUD_NO_UPDATE_CHECK", null);
            File.Copy(typeof(Smoke).Assembly.Location,Path.Combine(root,"spud.exe"));
            Open(root);
            await CheckUpdates();
            Check(Shell.CheckInspectionSchema(),"versioned GGUF capabilities");
            Check(RenderOptions.ProcessRenderMode==System.Windows.Interop.RenderMode.SoftwareOnly,"renderer");
            Check(shell.window.FindName("ChatPage")==null && Label("Heading")=="Dashboard","dashboard");
            Check(Shell.CheckCatalog(), "external GGUF downloads and converted Qwen4 tables");
            Press("QuickLoad");
            Check(Label("Heading")=="Downloads", "first run download shortcut");
            string gguf=Path.Combine(root,"test model.GGUF");
            string pages=Path.Combine(root,"engram.spudple");
            string pack=Path.Combine(root,"paired.spud");
            foreach (var file in new[]{gguf,pages,pack}) File.WriteAllBytes(file,new byte[0]);
            string qwen = Path.Combine(root,"Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf");
            string table = Path.Combine(root,"UD-IQ4_XS-Q8.spudple");
            foreach (var file in new[]{qwen,table}) File.WriteAllBytes(file,new byte[0]);
            Check(Shell.CheckResumedModel(root), "resume on the table selects the complete GGUF set");
            shell.DropModels(qwen);
            Check(Ui<TextBox>("PagedPle").Text == table && shell.LaunchArgs("serve").Contains(table),
                "external GGUF finds the converted n-gram table");
            shell.DropModels(pages,pack,gguf);
            Check(Label("Heading")=="Models" && Ui<TextBox>("Model").Text==gguf &&
                !shell.LaunchArgs("serve").Contains("--ple") && shell.StartupTrial(), "GGUF opens directly on Auto");
            string dflash = Path.Combine(root,"My DFlash draft.gguf");
            File.WriteAllBytes(dflash,new byte[0]);
            Check(Ui<Button>("DFlashBrowse").IsEnabled, "draft picker available");
            Ui<TextBox>("DFlash").Text=dflash;
            foreach (var action in new[]{"serve","plan","optimize"}) {
                var args=shell.LaunchArgs(action);
                int index=Array.IndexOf(args,"--dflash2");
                Check(index>0 && args[index+1]==dflash && !args.Contains("--mtp") && !args.Contains("--mmproj"),"draft forwarded to "+action);
            }
            foreach (string conflict in new[]{"Draft","Projector","DFlash"}) {
                Ui<TextBox>(conflict).Text=gguf;
                try { shell.LaunchArgs("serve"); throw new Exception("accepted incompatible draft and "+conflict); }
                catch (ArgumentException) { }
                Ui<TextBox>(conflict).Text=conflict=="DFlash" ? dflash : "";
            }
            shell.DropModels(pack);
            Check(Ui<TextBox>("DFlash").Text=="" && !shell.LaunchArgs("serve").Contains("--dflash2"),"clear draft on model switch");
            shell.DropModels(gguf);
            Ui<TextBox>("PagedPle").Text=pages;
            foreach (var action in new[]{"serve","plan","optimize"}) {
                var launch=shell.LaunchArgs(action);
                int ple=Array.IndexOf(launch,"--ple");
                Check(ple>0 && launch[ple+1]==pages && launch.Contains(gguf) && !launch.Contains("--ngram"),
                    "GGUF companion is separate from prompt lookup");
            }
            Check(shell.StartupTrial(),"startup tuning with explicit PLE");
            shell.DropModels(pages,pack);
            Check(Ui<TextBox>("Model").Text==pack && Ui<TextBox>("PagedPle").Text=="" &&
                !shell.LaunchArgs("serve").Contains("--ple"), "Spud v2 retains automatic companion handling");
            Press("DashboardNav");
            shell.SimulateRequest(4000);
            Check(Label("RequestStage").Contains("Generating first token") && Label("RequestStage").Contains("1 queued"),
                  "current request phase and queue");
            shell.SimulateRequest(120000);
            Check(Label("Service")=="Unresponsive" && Label("RequestStage").Contains("Restart"),"stalled worker");
            shell.SimulateRequest(-1);
            Check(Ui<TextBlock>("RequestStage").Visibility==Visibility.Collapsed && Label("Service")=="Running","idle after recovery");
            string converted=Path.Combine(root,"converted.spud");
            shell.FinishConversion(converted);
            await Task.Delay(250);
            Check(Label("Status").Contains("Converted and verified") && Ui<TextBox>("Model").Text==converted,
                  "conversion result on first layout");
            File.WriteAllBytes(converted, new byte[0]);
            await CheckTuning();
            Check(shell.StartupTrial(),"startup tuning in Auto");
            foreach (string action in new[]{"serve","plan"})
            for (int kv=0;kv<=3;kv++)
            for (int spec=0;spec<=4;spec++) {
                Ui<ComboBox>("Cache").SelectedIndex=kv;
                Ui<ComboBox>("Spec").SelectedIndex=spec;
                var args=shell.LaunchArgs(action);
                Check(!args.Any(a=>a.StartsWith("--cpu-") || a=="--allow-cpu-reference"),"GPU-only desktop");
                Check(args.Contains("--kv-v")==(kv!=0) && args.Contains("--no-mtp")==(spec==1),"precision and draft");
                if (spec>2) Check(args.Contains("--fused-decode") && args.Contains("--device-routing") &&
                    args.Contains(spec==3?"--mtp-1":"--mtp-2"),"MTP prerequisites");
            }
            Ui<ComboBox>("Cache").SelectedIndex=Ui<ComboBox>("Spec").SelectedIndex=0;
            Ui<TextBox>("Threads").Text="4";
            Check(!shell.StartupTrial(),"manual settings suppress startup tuning");
            Ui<TextBox>("Threads").Clear();
            Ui<CheckBox>("StartupTune").IsChecked=false;
            Check(!shell.StartupTrial(),"startup tuning disabled");
            Ui<TextBox>("Model").Clear();
            foreach (string id in new[]{"Home","Import","Downloads","Jobs","Stats","General","Dashboard"}) {
                Press(id+"Nav");
                shell.window.UpdateLayout();
                Check(Ui<ScrollViewer>(id+"Page").IsVisible,id);
            }
            var weights = new Shell.Placement { vram=7, mapped=3, pageable=2, ple=8, vision=2,
                inactive=1, gpu_extra=3, file_extra=6 };
            shell.DisplayPlacement(weights, 10, new ulong[]{12,32,1});
            Check(Label("VramWeight")=="7 B" && Label("RamWeight")=="5 B" && Label("DiskWeight")=="11 B","weight ownership");
            Check(Label("WeightTotal").Contains("23 B") && Label("WeightTotal").Contains("29 B"),"files vs payload");
            Check(Label("RamExtra").Contains("5 B") && Label("VramExtra").Contains("3 B") && Label("DiskDetail").Contains("6 B"),"overhead");
            shell.DisplayPlacement(new Shell.Placement {pageable=1024}, 128, null);
            Check(Label("RamShare")=="100%" && Label("RamExtra").Contains("below"),"CPU and paged RAM");
            shell.DisplayPlacement(null,0,null);
            Check(!Ui<Border>("PlacementCard").IsVisible,"no stale placement");
            Check(Shell.ContextTokens("96K")=="98304","context");
            Check(Shell.PrivateSubnet(new byte[]{192,168,1,9},new byte[]{255,255,255,0})=="192.168.1.9/24","scope");
            Check(Shell.PrivateSubnet(new byte[]{8,8,8,8},new byte[]{255,255,255,0})==null,"scope");
            Press("GeneralNav");
            Ui<TextBox>("QueueSize").Text="9";
            Press("Save");
            Check(Label("Status").Contains("queue"),"queue range");
            Ui<TextBox>("QueueSize").Text="4";
            Ui<PasswordBox>("Secret").Password="local-test-value";
            Press("Save");
            Check(Label("Status")=="Settings saved.",Label("Status"));
            await Task.Delay(1200);
            shell.window.Close();
            Open(root);
            Check(Ui<ComboBox>("UpdateChannel").SelectedIndex == 2, "persist update opt-out");
            Check(Ui<CheckBox>("StartupTune").IsChecked==false,"persist startup tuning");
            Check(Ui<TextBox>("QueueSize").Text=="4" && Ui<PasswordBox>("Secret").Password=="local-test-value","protected settings");
            Check(!File.ReadAllText(Path.Combine(root,"Spud","Desktop","console.dat")).Contains("local-test-value"),"plaintext");
            Ui<ComboBox>("Theme").SelectedIndex=1;
            const string subnet = "192.168.1.9/24";
            Check(Shell.LanLabel(NetworkInterfaceType.Ethernet, "乙太網路", subnet) == "Ethernet   " + subnet &&
                Shell.LanLabel(NetworkInterfaceType.Wireless80211, "無線網路", subnet) == "Wi-Fi   " + subnet,
                "English LAN labels");
            var networks = Ui<ComboBox>("LanAddress");
            var selected = networks.SelectedItem as ComboBoxItem;
            if (selected != null) Console.WriteLine("English LAN dropdown: " + selected.Content);
            Ui<ComboBox>("LanguageChoice").SelectedIndex=0;
            Check(Shell.LanLabel(NetworkInterfaceType.Ethernet, "乙太網路", subnet) == "乙太網路   " + subnet,
                "Original adapter name in Chinese");
            if (selected != null) {
                var adapter = (NetworkInterface)selected.DataContext;
                Check(networks.SelectedItem == selected && Equals(selected.Content, adapter.Name + "   " + selected.Tag),
                    "Language change lost the LAN selection or left a stale label");
            }
            Check(Label("Heading")=="總覽","language");
            Ui<ComboBox>("LanguageChoice").SelectedIndex=1;
            if (selected != null)
                Check(networks.SelectedItem == selected && Equals(selected.Content, networks.SelectionBoxItem) &&
                    (selected.Content.ToString() == "Ethernet   " + selected.Tag || selected.Content.ToString() == "Wi-Fi   " + selected.Tag),
                    "English LAN selection after language change");
            Ui<ComboBox>("Theme").SelectedIndex=2;
            await Task.Delay(1400);
            Capture("offline");
            shell.window.Close();
            Console.WriteLine("Navigation, settings, DPAPI, scope, context, language and theme passed.");
        }

        static async Task Live(string[] args)
        {
            using (var tray = new Shell.Tray(app, () => Create(args[1]), false)) {
                tray.Open(null);
                shell = tray.Window;
                await Commands(args, tray);
            }
        }

        static async Task Commands(string[] args, Shell.Tray tray)
        {
            int pid = 0;
            foreach (string command in args.Skip(2)) {
                if (command=="start" || command=="configure") {
                    Press("HomeNav");
                    Ui<TextBox>("Model").Text=Environment.GetEnvironmentVariable("SPUD_TEST_MODEL");
                    Ui<TextBox>("Projector").Text=Environment.GetEnvironmentVariable("SPUD_TEST_PROJECTOR")??"";
                    Ui<TextBox>("Draft").Text=Environment.GetEnvironmentVariable("SPUD_TEST_DRAFT")??"";
                    Ui<TextBox>("DFlash").Text=Environment.GetEnvironmentVariable("SPUD_TEST_DFLASH2")??"";
                    Ui<TextBox>("ApiPort").Text="0";
                    Ui<TextBox>("Profile").Text="console-test";
                    Ui<ComboBox>("Context").Text="8192";
                    Ui<CheckBox>("LocalAccess").IsChecked=Environment.GetEnvironmentVariable("SPUD_TEST_SECRET")==null;
                    Ui<PasswordBox>("Secret").Password=Environment.GetEnvironmentVariable("SPUD_TEST_SECRET")??"";
                    Press(command=="configure"?"Save":"Start");
                } else if (command=="ready") {
                    for (int i=0;i<1200 && !Ui<Button>("Browser").IsEnabled;i++) {
                        if (Label("Service")=="Stopped") throw new Exception(Label("Status"));
                        await Task.Delay(200);
                    }
                    Check(Ui<Button>("Browser").IsEnabled,Label("Status"));
                    Check(Ui<Border>("PlacementCard").IsVisible && Label("WeightTotal").Contains("Weights"),
                          "ready server did not report weight placement");
                    Console.WriteLine(Label("Endpoint")+" "+Label("Runtime"));
                    foreach (string metric in new[]{"WeightTotal","VramWeight","RamWeight","DiskWeight","VramExtra",
                             "VramDetail","RamExtra","RamDetail","DiskExtra","DiskDetail","ProcessMemory"})
                        Console.WriteLine(metric+"  "+Label(metric));
                    File.WriteAllText(Path.Combine(root,"endpoint.txt"),Label("Endpoint"));
                } else if (command=="stop" || command=="restart") {
                    Press(command=="stop"?"Unload":"Restart");
                    for (int i=0;i<180 && !Ui<Button>("Unload").IsEnabled;i++) await Task.Delay(100);
                    Check(Ui<Button>("Unload").IsEnabled,"shutdown timeout");
                    if (command=="stop") {
                        Check(Label("Service")=="Stopped",Label("Status"));
                        Check(!Ui<Border>("PlacementCard").IsVisible,"old weights after unload");
                        Check(!File.Exists(Path.Combine(root,"Spud","Desktop","instance.dat")),"stale identity");
                    }
                } else if (command=="tray") {
                    pid = shell.ServerPid;
                    shell.window.Close();
                    Check(shell.Released && tray.Window == null && app.Windows.Count == 0, "tray retained the window");
                    Console.WriteLine("Console closed to tray, worker PID " + pid);
                    File.WriteAllText(Path.Combine(root,"tray.txt"),pid.ToString());
                } else if (command=="reopen") {
                    tray.Open(null);
                    shell = tray.Window;
                    Check(shell.ServerPid == pid && shell.window.IsVisible, "reconnect replaced worker");
                    tray.Open(null);
                    Check(shell == tray.Window && app.Windows.Count == 1, "duplicate console");
                } else if (command=="tray-stop") {
                    using (var process=System.Diagnostics.Process.GetProcessById(pid)) {
                        tray.Confirm = () => false;
                        await tray.StopAndExit();
                        Check(!process.HasExited, "cancelled tray stop interrupted worker");
                        tray.Confirm = () => true;
                        await tray.StopAndExit();
                        Check(process.HasExited && !File.Exists(Path.Combine(root,"Spud","Desktop","instance.dat")),
                              "tray did not stop server and clear identity");
                        Console.WriteLine("Tray reconnect, cancel and stop passed.");
                        return;
                    }
                } else if (command=="placement") {
                    Press("DashboardNav");
                    await Task.Delay(1200);
                    Capture("Placement");
                    Check(Ui<Border>("PlacementCard").IsVisible && Label("WeightTotal").Contains("Weights"),"no placement");
                } else if (command=="wait") {
                    for (int i=0;i<3000 && !File.Exists(Path.Combine(root,"capture"));i++) await Task.Delay(100);
                } else if (command=="screens") {
                    foreach (string id in new[]{"Dashboard","Stats","General","Home"}) {
                        Press(id+"Nav");
                        await Task.Delay(1250);
                        Capture(id);
                        if (id=="Dashboard") Console.WriteLine("GPU {0}, completed {1}, MTP {2}, cache {3}",
                            Label("GpuLoad"),Label("CompletedCount"),Label("MtpDetail"),Label("ReuseDetail"));
                    }
                } else if (command=="zh") {
                    Ui<ComboBox>("LanguageChoice").SelectedIndex=0;
                    Press("DashboardNav");
                    await Task.Delay(1400);
                    Capture("Dashboard-zh");
                    Ui<ComboBox>("LanguageChoice").SelectedIndex=1;
                } else if (command=="inspect" || command=="convert") {
                    Press("ImportNav");
                    var sources=Ui<StackPanel>("Sources").Children.OfType<DockPanel>()
                        .Select(row => row.Children.OfType<TextBox>().Single()).ToArray();
                    sources[0].Text=Environment.GetEnvironmentVariable("SPUD_TEST_MODEL");
                    sources[1].Text=Environment.GetEnvironmentVariable("SPUD_TEST_PLE")??"";
                    string path=Path.Combine(root,Guid.NewGuid().ToString("N")+".spud");
                    if (command=="convert")
                        Ui<StackPanel>("Dest").Children.OfType<DockPanel>().Single().Children.OfType<TextBox>().Single().Text=path;
                    Press(command=="inspect"?"Inspect":"ConvertPack");
                    for (int i=0;i<9000 && Ui<ProgressBar>("Busy").Visibility==Visibility.Visible;i++) await Task.Delay(200);
                    Console.WriteLine(Label("Status"));
                    if (command=="inspect") {
                        Check(Label("Status").Contains("output needs at least"),"inspect");
                        Capture("Import");
                    } else {
                        Check(Label("Status").Contains("Converted and verified") && File.Exists(path),"pack conversion");
                        Check(Ui<TextBox>("Model").Text==path,"converted model selection");
                        // Only remove this test's new, uniquely named output pair.
                        File.Delete(path);
                        File.Delete(Path.ChangeExtension(path,".spudple"));
                    }
                } else if (command=="verify" || command=="profile" || command=="tune") {
                    Press("HomeNav");
                    Ui<Expander>("ModelTools").IsExpanded=true;
                    Press(command=="verify"?"Verify":command=="profile"?"InspectProfile":"Tune");
                    for (int i=0;i<4500 && !Ui<Button>("Start").IsEnabled;i++) await Task.Delay(200);
                    Console.WriteLine(Label("Status"));
                    if (command=="profile") Check(Ui<TextBox>("ProfileResult").Text.Contains("applied"),"profile status");
                    else Check(Label("Status").Contains(command=="verify"?"fingerprint":"Settings saved"),"tool");
                } else if (command=="plan") {
                    Press("HomeNav"); Ui<Expander>("ModelTools").IsExpanded=true; Press("Plan");
                    for (int i=0;i<600 && !Ui<Button>("Start").IsEnabled;i++) await Task.Delay(200);
                    Console.WriteLine(Label("Status"));
                    Check(Label("Status").Contains("passed"),"plan");
                    Ui<ScrollViewer>("HomePage").ScrollToTop();
                    await Task.Delay(150);
                    Capture("Model");
                }
            }
            if (tray.Window != null) shell.window.Close();
        }

        [STAThread]
        public static int Main(string[] args)
        {
            if (args.Length>0 && args[0]=="optimize") return TuneWorker(args);
            if (args.Length>0 && args[0]=="updates") return UpdatesWorker();
            RenderOptions.ProcessRenderMode=System.Windows.Interop.RenderMode.SoftwareOnly;
            app=new Application {ShutdownMode=ShutdownMode.OnExplicitShutdown};
            root=args.Length==0?Path.Combine(AppDomain.CurrentDomain.BaseDirectory,Guid.NewGuid().ToString("N")):args[0];
            Directory.CreateDirectory(root);
            app.Startup+=async delegate {
                try {
                    if (args.Length==0) await Offline();
                    else {
                        Environment.SetEnvironmentVariable("SPUD_NO_UPDATE_CHECK", "1");
                        await Live(args);
                    }
                    app.Shutdown(0);
                    return;
                } catch(Exception e) {
                    Console.Error.WriteLine(e);
                }
                if (shell!=null) await shell.DrainJobs();
                app.Shutdown(1);
            };
            return app.Run();
        }
    }
}
