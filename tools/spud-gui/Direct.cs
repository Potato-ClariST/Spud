using System;
using System.Collections.Generic;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Automation;
using Microsoft.Win32;

namespace SpudGui
{
    internal sealed partial class Shell
    {
        static bool IsGguf(string path)
        {
            return path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase);
        }

        void InitDirectModel()
        {
            var hint = Ui<TextBlock>("FileInfo");
            var parent = (StackPanel)hint.Parent;
            var row = new DockPanel { Visibility = Visibility.Collapsed, Margin = new Thickness(0,10,0,0) };
            var browse = new Button { Margin = new Thickness(10,0,0,0) };
            browse.SetResourceReference(ContentControl.ContentProperty, "UI.Browse");
            DockPanel.SetDock(browse, Dock.Right);
            var build = new Button { Margin = new Thickness(8,0,0,0) };
            window.RegisterName("BuildPle", build);
            Localize(delegate { build.Content = L.T("建立附檔","Build PLE"); });
            DockPanel.SetDock(build, Dock.Right);
            row.Children.Add(build);
            row.Children.Add(browse);
            row.Children.Add(new TextBlock {
                Text = "Qwen4 .spudple", VerticalAlignment = VerticalAlignment.Center,
                Margin = new Thickness(0,0,12,0)
            });
            var box = new TextBox();
            AutomationProperties.SetName(box, "Qwen4 .spudple");
            row.Children.Add(box);
            parent.Children.Insert(parent.Children.IndexOf(hint), row);
            window.RegisterName("DirectOptions", row);
            window.RegisterName("PagedPle", box);
            box.TextChanged += delegate { Invalidate(); };
            build.Click += delegate {
                if (!CanConfigure) return;
                var source = new OpenFileDialog { CheckFileExists=true, Filter="Q8_0 PLE|*.gguf_file;*.gguf",
                    Title=L.T("選擇原始 Qwen4 Q8_0 Engram 檔案","Choose the raw Qwen4 Q8_0 Engram file") };
                if (source.ShowDialog(window) != true) return;
                var dest = new SaveFileDialog { Filter="Qwen4|*.spudple", DefaultExt=".spudple",
                    FileName=Path.GetFileNameWithoutExtension(Ui<TextBox>("Model").Text) + ".spudple" };
                if (dest.ShowDialog(window) != true) return;
                if (MessageBox.Show(window,
                    L.T("要建立 Spud v2 分頁附檔嗎？約需 20.35 GiB 可用空間。請保留 .spudple 和 .spudple.json。主模型 GGUF 將保持原樣。",
                        "Build the Spud v2 companion? This needs about 20.35 GiB of free space. Keep both the .spudple and .spudple.json files. Your main GGUF stays unchanged.") +
                    Environment.NewLine + dest.FileName, "Spud", MessageBoxButton.YesNo, MessageBoxImage.Question,
                    MessageBoxResult.No) != MessageBoxResult.Yes) return;
                Run("BuildPle", L.T("正在建立和驗證分頁附檔…","Building and verifying PLE pages…"), async token => {
                    string path = LocalPath(dest.FileName);
                    await Tool("spud-pack.exe", new[] { "build-ple","--ple",LocalPath(source.FileName),"--output",path }, token);
                    box.Text = path;
                    Status(L.T("附檔已就緒，可以啟動伺服器。","Companion ready. You can now start the server."));
                });
            };
            browse.Click += delegate {
                var picker = new OpenFileDialog {
                    CheckFileExists = true, Filter = "Q8_0 PLE|*.spudple"
                };
                if (picker.ShowDialog(window) != true) return;
                try { box.Text = LocalPath(picker.FileName); }
                catch (Exception e) { Status(e.Message, true); }
            };
        }

        List<string> ModelArgs(string action)
        {
            var model = ModelPath();
            var args = new List<string> { action, "--model", model };
            string ple = Ui<TextBox>("PagedPle").Text.Trim();
            if (IsGguf(model) && ple.Length > 0) {
                ple = LocalPath(ple);
                if (!ple.EndsWith(".spudple", StringComparison.OrdinalIgnoreCase) || !File.Exists(ple))
                    throw new FileNotFoundException(L.T("請選擇本機 .spudple 附檔。", "Select a local .spudple companion."));
                args.AddRange(new[] { "--ple", ple });
            }
            return args;
        }
    }
}
