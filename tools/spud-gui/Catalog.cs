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
            public string Title, Source, Revision, License, File, Hash, Side, Example, Mode;
            public bool Recommended, Preview;
            public long Bytes;
            public string Links {
                get {
                    string root = "https://huggingface.co/" + Source + "/resolve/" + Revision + "/";
                    return root + File + " " + Hash + (Side == null ? "" :
                        Environment.NewLine + root + File + "ple " + Side);
                }
            }
            public long Total { get { return Bytes + (Side == null ? 0 : 21845823488L); } }
        }

        const string Packs = "Potato-ClariST/Qwen4-35B-A3B-Spud";
        const string PackRevision = "25a7ec5f4e843ad96edb534fb0654d5f6ba4fefb";
        const string PleHash = "cfe8606d9e7874d232df398d2bd87fafbaca86546e1f87b4c962e0e6393f6b9b";
        static readonly Offer[] catalog = {
            new Offer { Title="Muse Glimmer 1.5 30B   ·   IQ3_XXS · GGUF", Source="AtomicChat/Muse-Glimmer-1.5-30B-GGUF",
                Revision="1ad9b8e7827f524ccdcf7db6ebb1155c8909b210", File="Muse-Glimmer-1.5-30B-IQ3_XXS.gguf",
                License="Apache-2.0", Mode="GGUF", Example="1.78 / 12.76", Bytes=11142406176L,
                Hash="53393fa7715f5e9b02cc9a0e6fddbb0d2ee751bfe32563ebb28d2c0796e1f7ff" },
            new Offer { Title="NemoChonk Nano 95B A7B   ·   GSQ-RCO IQ2_S · GGUF", Preview=true, Source="ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF",
                Revision="e91443894077fb5c48c426c242fe05e277bf9137", File="NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf",
                License="Mistral · other", Mode="GGUF", Example="30.96 / 13.03", Bytes=34051706464L,
                Hash="b069ce9b8cccaf8d7fd03c632e9558d175b5d6b530da5990813cab950755816d" },
            new Offer { Title="Qwen4 35B A3B   ·   UD-IQ4_XS + Q8_0 PLE · Spud v2", Recommended=true, Source=Packs, Revision=PackRevision,
                File="UD-IQ4_XS-Q8.spud", License="Apache-2.0", Mode="Spud v2 · MTP-2", Example="13.15 / 13.03", Bytes=20514129785L,
                Hash="8d604a111be12d3ce03e2a8a669e8f0805ce8a837a2e12af2a45088c98892f34", Side=PleHash },
            new Offer { Title="Qwen4 35B A3B   ·   UD-Q4_K_XL + Q8_0 PLE · Spud v2", Source=Packs, Revision=PackRevision,
                File="UD-Q4_K_XL-Q8.spud", License="Apache-2.0", Mode="Spud v2 · MTP-2", Example="17.14 / 13.03", Bytes=24716953313L,
                Hash="3172fb59a0f29486abfd2db9256f6ff0951e56dd390a83f690bf5c218084e6b8", Side=PleHash }
        };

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
                detail.Text = level + "   ·   " + o.Mode + "   ·   " + (o.Side == null ? L.T("文字對話","Text chat") : L.T("文字對話及編程","Text chat and coding")) +
                    "   ·   " + Plan.GiB(o.Total) + L.T(" GiB 下載及磁碟空間"," GiB download and disk") +
                    "\n" + L.T("參考規劃","Example plan") + "   ·   RX 9070 XT / 64 GiB   ·   256K   ·   RAM / VRAM   " + o.Example + " GiB" +
                    "\n" + L.T("建議使用自動設定，下載後即可載入。","Start with Auto after the download finishes.") +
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
