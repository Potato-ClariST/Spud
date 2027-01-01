using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Net.NetworkInformation;
using System.Net.Sockets;
using System.Windows;
using System.Windows.Controls;

namespace SpudGui
{
    internal sealed partial class Shell
    {
        string tailAddress, sharedLan, sharedTail;

        internal static string PrivateSubnet(byte[] address, byte[] mask)
        {
            if (address.Length != 4 || mask.Length != 4) return null;
            int min = address[0] == 10 ? 8 :
                address[0] == 172 && (address[1] & 240) == 16 ? 12 :
                address[0] == 192 && address[1] == 168 ? 16 : 33;
            int prefix = 0;
            bool end = false;
            foreach (byte b in mask) {
                for (int bit = 128; bit > 0; bit >>= 1) {
                    if ((b & bit) == 0) end = true;
                    else if (end) return null;
                    else prefix++;
                }
            }
            return prefix < min ? null : new System.Net.IPAddress(address) + "/" + prefix;
        }

        internal static string LanLabel(NetworkInterfaceType type, string name, string subnet)
        {
            // Windows localizes the adapter name independently of the app language.
            string kind = type == NetworkInterfaceType.Wireless80211 ? "Wi-Fi" : "Ethernet";
            return L.T(name, kind) + "   " + subnet;
        }

        void RefreshLanLabels()
        {
            foreach (ComboBoxItem choice in Ui<ComboBox>("LanAddress").Items) {
                var net = (NetworkInterface)choice.DataContext;
                choice.Content = LanLabel(net.NetworkInterfaceType, net.Name, (string)choice.Tag);
            }
        }

        void FindNetworks()
        {
            var list = Ui<ComboBox>("LanAddress");
            var prior = list.SelectedItem as ComboBoxItem;
            var oldTail = tailAddress;
            tailAddress = null;
            list.Items.Clear();
            try {
                foreach (var net in NetworkInterface.GetAllNetworkInterfaces()) {
                    if (net.OperationalStatus != OperationalStatus.Up) continue;
                    var props = net.GetIPProperties();
                    bool tail = net.Description.StartsWith("Tailscale", StringComparison.OrdinalIgnoreCase)
                             || String.Equals(net.Name, "Tailscale", StringComparison.OrdinalIgnoreCase);
                    bool lan = (net.NetworkInterfaceType == NetworkInterfaceType.Ethernet ||
                                net.NetworkInterfaceType == NetworkInterfaceType.Wireless80211) &&
                        props.GatewayAddresses.Any(g => g.Address.AddressFamily == AddressFamily.InterNetwork);
                    if (!tail && !lan) continue;
                    foreach (var item in props.UnicastAddresses) {
                        if (item.Address.AddressFamily != AddressFamily.InterNetwork) continue;
                        byte[] ip = item.Address.GetAddressBytes();
                        if (tail) {
                            if (ip[0] == 100 && (ip[1] & 192) == 64) tailAddress = item.Address.ToString();
                            continue;
                        }
                        string subnet = PrivateSubnet(ip, item.IPv4Mask.GetAddressBytes());
                        if (subnet == null) continue;
                        var choice = new ComboBoxItem { DataContext = net, Tag = subnet, Uid = net.Id };
                        list.Items.Add(choice);
                        if (prior != null && prior.Uid == net.Id && Equals(prior.Tag, subnet)) list.SelectedItem = choice;
                    }
                }
            } catch (NetworkInformationException) { list.Items.Clear(); tailAddress = null; }
            RefreshLanLabels();
            var local = Ui<CheckBox>("LanAccess");
            if (list.SelectedIndex < 0) {
                local.IsChecked = false;
                if (list.Items.Count > 0) list.SelectedIndex = 0;
            }
            local.IsEnabled = list.IsEnabled = list.Items.Count > 0;
            var vpn = Ui<CheckBox>("TailAccess");
            if (tailAddress != oldTail || tailAddress == null) vpn.IsChecked = false;
            vpn.IsEnabled = tailAddress != null;
        }

        void InitApi()
        {
            Localize(RefreshLanLabels);
            FindNetworks();
            Button("CopyApiUrl").Click += delegate { CopyApi(false); };
            Button("CopyApiKey").Click += delegate { CopyApi(true); };
            Button("CopyEndpoint").Click += delegate { CopyApi(false); };
            Button("Browser").Click += delegate {
                try { System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo(BaseAddress + "/") { UseShellExecute = true }); }
                catch (Exception e) { Status(e.Message,true); }
            };
        }

        bool ReadPort(out int value)
        {
            return Int32.TryParse(Ui<TextBox>("ApiPort").Text, NumberStyles.None, CultureInfo.InvariantCulture, out value)
                && value <= 65535;
        }

        internal void ConfigureApi(List<string> args)
        {
            int requested;
            if (!ReadPort(out requested))
                throw new ArgumentException(L.T("請在一般設定輸入 0 至 65535 的連接埠。", "Enter a port from 0 to 65535 in General."));
            bool lan = Ui<CheckBox>("LanAccess").IsChecked == true;
            bool tail = Ui<CheckBox>("TailAccess").IsChecked == true;
            if (lan || tail) {
                FindNetworks();
                if ((lan && Ui<CheckBox>("LanAccess").IsChecked != true) ||
                    (tail && Ui<CheckBox>("TailAccess").IsChecked != true))
                    throw new InvalidOperationException(L.T("網絡已變更。請在一般設定重新選擇分享範圍。",
                        "The network changed. Review sharing in General."));
            }
            System.Net.IPAddress host;
            string id = Field("ModelId");
            int size, limit;
            if (!System.Net.IPAddress.TryParse(Field("BindHost"),out host) || Field("BindHost").Contains("%"))
                throw new ArgumentException("Enter a local IP address.");
            if (!System.Net.IPAddress.IsLoopback(host) && (lan || tail))
                throw new ArgumentException("Use a loopback host for trusted sharing.");
            if (id == "" || id.Contains("/") || id.StartsWith("-") || id.Any(Char.IsControl))
                throw new ArgumentException("Enter a model ID without slashes or control characters.");
            if (!Int32.TryParse(Field("QueueSize"),out size) || size<0 || size>8)
                throw new ArgumentException("Choose a queue size from 0 to 8.");
            if (Field("OutputCap")!="") {
                if (!Int32.TryParse(Field("OutputCap"),out limit) || limit<=0 || size==0)
                    throw new ArgumentException("A waiting token cap requires a positive queue size and token count.");
                args.AddRange(new[]{"--queue-output-tokens",limit.ToString()});
            }
            args.AddRange(new[]{"--queue-size",size.ToString(),"--model-id",id});
            args.AddRange(new[] { "--host", host.ToString(), "--port", requested.ToString(CultureInfo.InvariantCulture) });
            if (Ui<CheckBox>("LocalAccess").IsChecked == true) args.Add("--trust-loopback");
            sharedLan = lan ? (string)((ComboBoxItem)Ui<ComboBox>("LanAddress").SelectedItem).Tag : null;
            sharedTail = tail ? tailAddress : null;
            if (lan || tail) args.Add("--bind-trusted");
            if (lan) args.AddRange(new[] { "--trust-lan", sharedLan });
            if (tail) args.AddRange(new[] { "--trust-tailscale", sharedTail });
        }

        void CopyApi(bool secret)
        {
            if (port == 0 || server == null) return;
            try {
                Clipboard.SetText(secret ? key : BaseAddress + "/v1");
                Status(secret ? L.T("已複製 API 金鑰。", "Copied API key.")
                              : L.T("已複製本機 API 網址。", "Copied the local API URL."));
            } catch (System.Runtime.InteropServices.ExternalException) {
                Status(L.T("剪貼簿忙碌，請再試。", "Clipboard busy. Try again."), true);
            }
        }

        void RefreshApi()
        {
            bool ready = port > 0, idle = server == null && operation == null;
            Ui<TextBox>("ApiPort").IsEnabled = Ui<StackPanel>("AccessScopes").IsEnabled = idle;
            Ui<TextBlock>("ApiPortLabel").Text = L.T("OpenAI 連接埠（0 自動選擇）", "OpenAI port (0 for automatic)");
            var local = Ui<CheckBox>("LocalAccess");
            local.Content = L.T("本機免金鑰", "This PC without an API key");
            Ui<CheckBox>("LanAccess").Content = L.T("區域網絡", "Local network");
            Ui<CheckBox>("TailAccess").Content = "Tailscale   " + (tailAddress ?? L.T("未連線", "Disconnected"));
            Ui<TextBlock>("ApiAccess").Text = server!=null ?
                L.T("停止伺服器後才可更改。關閉視窗不會停止分享。","Stop the server to edit. Closing this window keeps sharing active.") : L.T(
                "勾選的網絡可免金鑰使用模型。只在信任的網絡分享。重開程式後須重新勾選區域網絡和 Tailscale。",
                "Checked networks can use the model without a key. Share only on trusted networks. Reconfirm sharing for each new session.");
            Ui<FrameworkElement>("NetworkFields").IsEnabled = idle;
            Ui<PasswordBox>("Secret").IsEnabled = Button("Save").IsEnabled = idle;
            Button("Browser").IsEnabled = Button("CopyEndpoint").IsEnabled = ready;
            Ui<TextBox>("ApiUrl").Text = ready ? BaseAddress + "/v1" :
                L.T("載入模型後顯示 API 網址", "Load a model to see its API URL");
            Ui<TextBlock>("Endpoint").Text = Ui<TextBox>("ApiUrl").Text;
            Show("LanUrl", ready && sharedLan != null);
            Show("TailUrl", ready && sharedTail != null);
            Ui<TextBox>("LanUrl").Text = ready && sharedLan != null ? "http://" + sharedLan.Split('/')[0] + ":" + port + "/v1" : "";
            Ui<TextBox>("TailUrl").Text = ready && sharedTail != null ? "http://" + sharedTail + ":" + port + "/v1" : "";
            Button("CopyApiUrl").Content = L.T("複製本機網址", "Copy local URL");
            Button("CopyApiUrl").IsEnabled = ready;
            Button("CopyApiKey").Content = L.T("複製金鑰", "Copy key");
            Show("CopyApiKey", ready);
            Ui<TextBlock>("ApiModel").Text = ready ? current.Id : "";
        }
    }
}
