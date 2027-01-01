using System;
using System.IO;
using System.Linq;
using System.Windows;
using System.Windows.Controls;

namespace SpudGui
{
    internal sealed partial class Shell
    {
        sealed class Offer
        {
            public string Title, Source, Revision, License, File, Hash, Quant, Example;
            public bool Recommended, Preview;
            public long Bytes;
            public string Table { get { return Quant + "-Q8.spudple"; } }
            public string Second { get { return File.Replace("-00001-of-", "-00002-of-"); } }
            public string Links {
                get {
                    string root = "https://huggingface.co/" + Source + "/resolve/" + Revision + "/";
                    if (Quant == null) return root + File + " " + Hash;
                    root += Quant + "/";
                    return String.Join(Environment.NewLine, root + File + " " + Hash,
                        root + Second + " " + SecondHash,
                        "https://huggingface.co/" + TableSource + "/resolve/" + TableRevision + "/" + Table + " " + PleHash);
                }
            }
            public long Total { get { return Bytes + (Quant == null ? 0 : 11520258240L + 21845823488L); } }
        }

        const string QwenSource = "unsloth/Qwen4-35B-A3B-GGUF";
        const string QwenRevision = "3260a77d6f04ad2a5b227b1915b6a1d148140fad";
        const string SecondHash = "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4";
        const string TableSource = "Potato-ClariST/Qwen4-35B-A3B-Spud";
        const string TableRevision = "25a7ec5f4e843ad96edb534fb0654d5f6ba4fefb";
        const string PleHash = "cfe8606d9e7874d232df398d2bd87fafbaca86546e1f87b4c962e0e6393f6b9b";
        static readonly Offer[] catalog = {
            new Offer { Title="Muse Glimmer 1.5 30B   ·   IQ3_XXS · GGUF", Source="AtomicChat/Muse-Glimmer-1.5-30B-GGUF",
                Revision="1ad9b8e7827f524ccdcf7db6ebb1155c8909b210", File="Muse-Glimmer-1.5-30B-IQ3_XXS.gguf",
                License="Apache-2.0", Example="1.78 / 12.76", Bytes=11142406176L,
                Hash="53393fa7715f5e9b02cc9a0e6fddbb0d2ee751bfe32563ebb28d2c0796e1f7ff" },
            new Offer { Title="NemoChonk Nano 95B A7B   ·   GSQ-RCO IQ2_S · GGUF", Preview=true, Source="ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF",
                Revision="e91443894077fb5c48c426c242fe05e277bf9137", File="NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf",
                License="Mistral · other", Example="30.96 / 13.03", Bytes=34051706464L,
                Hash="b069ce9b8cccaf8d7fd03c632e9558d175b5d6b530da5990813cab950755816d" },
            new Offer { Title="Qwen4 35B A3B   ·   UD-IQ4_XS · GGUF + Engram", Recommended=true,
                Source=QwenSource, Revision=QwenRevision, Quant="UD-IQ4_XS",
                File="Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", License="Apache-2.0", Example="13.15 / 13.03", Bytes=20516282464L,
                Hash="9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832" },
            new Offer { Title="Qwen4 35B A3B   ·   UD-Q4_K_XL · GGUF + Engram",
                Source=QwenSource, Revision=QwenRevision, Quant="UD-Q4_K_XL",
                File="Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", License="Apache-2.0", Example="17.14 / 13.03", Bytes=24719106144L,
                Hash="df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6" }
        };

        // The converted table has a different filename from the upstream GGUF.
        static string CatalogTable(string path)
        {
            var name = Path.GetFileName(path);
            var offer = catalog.FirstOrDefault(o => o.Quant != null &&
                (String.Equals(o.File, name, StringComparison.OrdinalIgnoreCase) ||
                 String.Equals(o.Second, name, StringComparison.OrdinalIgnoreCase)));
            if (offer == null || File.Exists(Path.ChangeExtension(path, ".spudple"))) return "";
            string file = Path.Combine(Path.GetDirectoryName(path), offer.Table);
            return File.Exists(file) ? file : "";
        }

        // Pausing a batch removes completed lines. Reconnect the remaining
        // catalogue URLs to part 1 only when all three siblings are present.
        static string CompletedQwen(string[] lines, string directory)
        {
            if (lines.Length == 0) return null;
            var pending = Environment.NewLine + String.Join(Environment.NewLine, lines);
            foreach (var o in catalog.Where(o => o.Quant != null)) {
                if ((Environment.NewLine + o.Links).EndsWith(pending, StringComparison.Ordinal) &&
                    new[]{o.File, o.Second, o.Table}.All(f => File.Exists(Path.Combine(directory, f))))
                    return Path.Combine(directory, o.File);
            }
            return null;
        }

        StackPanel discovery;
        Button pause;
        ModelDownload activeDownload;
        void Discover(StackPanel parent, TextBox links)
        {
            discovery = parent;
            var choice = new ComboBox { ItemsSource = catalog.Select(o=>o.Title).ToArray(), SelectedIndex=0 };
            System.Windows.Automation.AutomationProperties.SetName(choice,"Model / 模型");
            var detail = new TextBlock { Style=(Style)window.FindResource("Muted"), TextWrapping=TextWrapping.Wrap, Margin=new Thickness(0,10,0,10) };
            var select = new Button { HorizontalAlignment=HorizontalAlignment.Left };
            var source = new Button { Margin=new Thickness(8,0,0,0) };
            parent.Children.Add(choice);
            parent.Children.Add(detail);
            var actions = new WrapPanel();
            actions.Children.Add(select);
            actions.Children.Add(source);
            parent.Children.Add(actions);
            Action draw = delegate {
                var o = catalog[choice.SelectedIndex];
                string level = o.Recommended ? L.T("推薦","Recommended") :
                    o.Preview ? L.T("預覽","Preview") : L.T("支援","Supported");
                detail.Text = level + "   ·   " + (o.Quant == null ? L.T("文字對話","Text chat") : L.T("文字對話及編程","Text chat and coding")) +
                    "   ·   " + Plan.GiB(o.Total) + L.T(" GiB 下載及磁碟空間"," GiB download and disk") +
                    "\n" + L.T("參考規劃","Example plan") + "   ·   RX 9070 XT / 64 GiB   ·   256K   ·   RAM / VRAM   " + o.Example + " GiB" +
                    (o.Quant == null ? "" : "\n" + L.T("兩個 GGUF 分片，另加已轉換的 n-gram 表。來源為 ", "Two GGUF parts plus the converted n-gram table from ") + TableSource) +
                    "\n" + L.T("其他量化版本可能可用，但未經測試。","Other quantizations may work but are untested.") +
                    "\n" + o.Source + "  @ " + o.Revision.Substring(0,8) + "   ·   " + o.License;
                select.Content = L.T("加入下載清單","Prepare download");
                source.Content = L.T("來源及授權","Source and license");
            };
            choice.SelectionChanged += delegate { draw(); };
            Localize(draw);
            source.Click += delegate {
                var offer = catalog[choice.SelectedIndex];
                try { System.Windows.Clipboard.SetText("https://huggingface.co/" + offer.Source + "/blob/" + offer.Revision + "/README.md"); }
                catch (System.Runtime.InteropServices.ExternalException) { Status(L.T("剪貼簿忙碌，請再試。","Clipboard busy. Try again."),true); return; }
                Status(L.T("已複製模型說明網址。請在瀏覽器查看授權。","Model card URL copied. Review its terms in your browser."));
            };
            select.Click += delegate {
                if (!String.IsNullOrWhiteSpace(links.Text) && !catalog.Any(o=>o.Links == links.Text)) {
                    Status(L.T("請先完成或清空現有清單。","Finish or clear the existing list first."),true);
                    return;
                }
                links.Text = catalog[choice.SelectedIndex].Links;
                Ui<ScrollViewer>("DownloadsPage").ScrollToBottom();
                Status(L.T("請選擇資料夾，確認容量後按「開始下載」。","Choose a folder and review the size before starting."));
            };
        }
    }
}
