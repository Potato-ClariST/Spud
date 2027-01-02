using System;
using System.Collections.Generic;
using System.IO;
using System.Web.Script.Serialization;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using Microsoft.Win32;

namespace SpudGui
{
    internal sealed partial class Shell
    {
        readonly List<Action> translators = new List<Action>();
        string PreferencesFile { get { return Path.Combine(home, "appearance.txt"); } }

        void Localize(Action apply)
        {
            translators.Add(apply);
            apply();
        }

        void InitAppearance()
        {
            var language = Ui<ComboBox>("LanguageChoice");
            var theme = Ui<ComboBox>("Theme");

            string[] saved = null;
            try {
                if (File.Exists(PreferencesFile) && new FileInfo(PreferencesFile).Length <= 1024)
                    saved = new JavaScriptSerializer().Deserialize<string[]>(File.ReadAllText(PreferencesFile));
            } catch (Exception) { /* An old or incomplete preference file is optional. */ }
            if (saved == null || saved.Length < 2) saved = new[] { "en", "dark" };
            language.SelectedIndex = saved[0] == "zh-HK" ? 0 : 1;
            theme.SelectedIndex = saved[1] == "dark" ? 2 : saved[1] == "light" ? 1 : 0;
            legacyStorage = saved.Length > 2 ? saved[2] : "save";
            ushort portSetting;
            if (saved.Length >= 4 && UInt16.TryParse(saved[3], out portSetting))
                Ui<TextBox>("ApiPort").Text = portSetting.ToString();
            Ui<CheckBox>("LocalAccess").IsChecked = saved.Length < 5 || saved[4] != "key";
            L.English = language.SelectedIndex == 1;
            ApplyPalette();
            ApplyLanguage();
            theme.SelectionChanged += delegate { ApplyPalette(); SavePreferences(); };

            language.SelectionChanged += delegate {
                L.English = language.SelectedIndex == 1;
                ApplyLanguage();
                foreach (var display in translators) display();
                RefreshLanguage();
                SavePreferences();
            };
            window.Activated += delegate { if (theme.SelectedIndex == 0) ApplyPalette(); };
            SystemEvents.UserPreferenceChanged += SystemAppearanceChanged;
            window.Closed += delegate { SystemEvents.UserPreferenceChanged -= SystemAppearanceChanged; };
            window.SourceInitialized += delegate { ApplyTitleBar(); };
        }

        string legacyStorage;
        void SavePreferences()
        {
            try {
                int mode = Ui<ComboBox>("Theme").SelectedIndex;
                SaveLocal(PreferencesFile, new[] {
                    L.English ? "en" : "zh-HK", mode == 2 ? "dark" : mode == 1 ? "light" : "system",
                    legacyStorage,
                    Ui<TextBox>("ApiPort").Text, Ui<CheckBox>("LocalAccess").IsChecked == true ? "local" : "key"
                });
            } catch (Exception e) { Status(e.Message, true); }
        }

        void SystemAppearanceChanged(object sender, UserPreferenceChangedEventArgs e)
        {
            window.Dispatcher.BeginInvoke(new Action(delegate {
                if (!closed && Ui<ComboBox>("Theme").SelectedIndex == 0) ApplyPalette();
            }));
        }

        bool dark;
        static bool SystemDark()
        {
            try {
                return Equals(Registry.GetValue(@"HKEY_CURRENT_USER\Software\Microsoft\Windows\CurrentVersion\Themes\Personalize",
                    "AppsUseLightTheme", 1), 0);
            } catch (System.Security.SecurityException) { return false; }
              catch (UnauthorizedAccessException) { return false; }
              catch (IOException) { return false; }
        }

        [System.Runtime.InteropServices.DllImport("dwmapi.dll")]
        static extern int DwmSetWindowAttribute(IntPtr hwnd, int attribute, ref int value, int size);

        void ApplyTitleBar()
        {
            IntPtr hwnd = new System.Windows.Interop.WindowInteropHelper(window).Handle;
            if (hwnd == IntPtr.Zero) return;
            int value = dark ? 1 : 0;
            // Older Windows versions can reject the attribute and keep the native frame.
            DwmSetWindowAttribute(hwnd, 20, ref value, sizeof(int));
        }

        void Swatch(string name, string light, string night)
        {
            var brush = ColorOf(dark ? night : light);
            brush.Freeze();
            window.Resources[name] = brush;
        }

        void ApplyPalette()
        {
            int mode = Ui<ComboBox>("Theme").SelectedIndex;
            bool next = mode == 2 || (mode == 0 && SystemDark());
            if (dark == next && window.Resources.Contains("Paper")) return;
            dark = next;
            Swatch("Paper", "#F4F6F8", "#101216");
            Swatch("Panel", "#FFFFFF", "#191C22");
            Swatch("Field", "#F2F5F7", "#101317");
            Swatch("Rail", "#FAFBFC", "#14161B");
            Swatch("Ink", "#192632", "#F3F5FA");
            Swatch("Subtle", "#536273", "#A4AFBF");
            Swatch("Accent", "#007559", "#5DDEB1");
            Swatch("Blue", "#365AC2", "#83AAFF");
            Swatch("PrimaryBrush", "#16674F", "#5DDEB1");
            Swatch("OnPrimary", "#FFFFFF", "#0B3025");
            Swatch("Soft", "#E9EFF2", "#252A33");
            Swatch("Active", "#D9F2E9", "#1C3A33");
            Swatch("Line", "#DBE2EA", "#2C313A");
            Swatch("Outline", "#C6CFD9", "#3A414D");
            Swatch("Warning", "#B53434", "#FF948A");
            Swatch("Gold", "#C68822", "#F4CB85");
            prefill.InvalidateVisual();
            decode.InvalidateVisual();
            ApplyTitleBar();
        }

        void TextResource(string key, string zh, string en)
        {
            window.Resources["UI." + key] = L.T(zh, en);
        }

        void ApplyLanguage()
        {
            window.Language = System.Windows.Markup.XmlLanguage.GetLanguage(L.English ? "en-US" : "zh-HK");
            window.FontFamily = new FontFamily(L.English ? "Segoe UI, Microsoft JhengHei UI" : "Microsoft JhengHei UI, Segoe UI");
            TextResource("ServerGroup", "服務", "SERVER");
            TextResource("LibraryGroup", "模型庫", "LIBRARY");
            TextResource("PreferencesGroup", "偏好設定", "PREFERENCES");
            TextResource("Browser", "瀏覽器對話  ↗", "Open browser Chat  ↗");
            TextResource("OpenModel", "開啟模型", "Open model");
            TextResource("GetModel", "下載模型", "Get a model");
            TextResource("ModelSettings", "模型設定", "Model settings");
            TextResource("StartServer", "啟動伺服器", "Start server");
            TextResource("Restart", "重新啟動", "Restart");
            TextResource("Stop", "停止", "Stop");
            TextResource("StopHint", "停止伺服器並卸載模型", "Stop server and unload the model");
            TextResource("ServerLabel", "推理伺服器", "INFERENCE SERVER");
            TextResource("CopyEndpoint", "複製網址", "Copy endpoint");
            TextResource("Prefill", "預填", "Prefill");
            TextResource("Decode", "解碼", "Decode");
            TextResource("FirstToken", "首個 token", "First token");
            TextResource("PromptCache", "提示快取", "Prompt cache");
            TextResource("ContextUsed", "已用上下文", "Context used");
            TextResource("MtpAccepted", "MTP 接納率", "MTP accepted");
            TextResource("Hardware", "硬件", "Hardware");
            TextResource("InferenceVram", "推理顯存", "Inference VRAM");
            TextResource("ModelPlacement", "模型權重分佈", "Model Placement");
            Ui<Border>("PlacementCard").ToolTip=L.T(
                "按載入時的主要存放位置計算權重。SSD 只計按需讀取或未載入的權重。\n引擎開銷包括 KV 快取及暫存。DXGI 差額可能包括驅動程式開銷，兩者不可相加。\n其他工作集為推理程序工作集減主機權重配置，分頁或鎖頁會影響估算。檔案開銷包括索引及對齊。",
                "Weights are counted once by primary location at load. SSD includes on-demand and unloaded weights only.\nEngine overhead includes KV and scratch space. The DXGI difference can include driver costs. Do not add the two.\nOther working set subtracts host weights from process RAM. Paging and pinning affect this estimate. File overhead includes indexes and alignment.");
            TextResource("Session", "工作階段", "Session");
            TextResource("Active", "處理中", "Active");
            TextResource("Queued", "排隊中", "Queued");
            TextResource("Completed", "已完成", "Completed");
            TextResource("Recent", "最近請求  →", "Recent requests  →");
            TextResource("Totals", "工作階段統計", "Session totals");
            TextResource("Requests", "最近請求", "Recent requests");
            TextResource("History", "最近完成的 32 次生成 · 所有 API 用戶端", "Last 32 completed generations · All API clients");
            TextResource("Api", "相容 OpenAI 的 API", "OpenAI-compatible API");
            TextResource("Bind", "監聽位址（IP）", "Bind host (IP)");
            TextResource("Id", "模型 ID", "Model ID");
            TextResource("Size", "等候數目上限（0–8）", "Queue size (0–8)");
            TextResource("Limit", "等候請求輸出 token 上限（選填）", "Queued output token limit (optional)");
            TextResource("ApiKey", "API 金鑰（留空會在啟動時產生新金鑰）", "API key (blank generates a new key at startup)");
            TextResource("Save", "儲存設定", "Save settings");
            TextResource("Locked", "如要更改模型或調校，請先在總覽停止伺服器。", "Stop the server on Dashboard to change models or run optimization.");
            TextResource("KV", "KV 快取", "KV cache");
            TextResource("Speculation", "推測解碼", "Speculation");
            TextResource("StartupTune", "需要時自動調校", "Tune automatically when needed");
            TextResource("Profile", "調校設定檔", "Optimization profile");
            TextResource("Companions", "草稿模型與 GGUF 附檔", "Draft model and GGUF companions");
            TextResource("DFlashLabel", "DFlash-2 草稿模型", "DFlash-2 draft model");
            TextResource("DFlashHint", "選擇相容的 GGUF 草稿模型來加速文字生成（Nano SWIM-S 為預覽版）。留空使用原本設定。不能同時使用視覺投影或 Nano MTP。", "Choose a matching GGUF draft for text generation (Nano SWIM-S is in preview). Leave blank for normal operation. Incompatible with vision and Nano MTP.");
            TextResource("Vision", "視覺投影", "Vision projector");
            TextResource("ProfileInfo", "查看調校結果", "View saved settings");
            TextResource("Off", "關閉", "Off");
            TextResource("Cancel", "取消工作", "Cancel");
            TextResource("Language", "語言", "Language");
            TextResource("Appearance", "外觀", "Appearance");
            TextResource("Updates", "啟動時檢查更新", "Check for updates at startup");
            TextResource("UpdateHint", "控制台和 CLI 共用設定。只查詢 GitHub，不會自動安裝。", "Shared with the CLI. Checks GitHub without installing updates.");
            TextResource("Stable", "只限正式版", "Stable only");
            TextResource("Beta", "正式版及 Beta", "Stable and Beta");
            TextResource("CheckUpdates", "立即檢查", "Check now");
            TextResource("Usesystemsetting", "跟隨系統", "Use system setting");
            TextResource("Light", "淺色", "Light");
            TextResource("Dark", "深色", "Dark");
            TextResource("Localmodel", "本機模型", "Local model");
            TextResource("Browse", "選擇檔案", "Browse");
            TextResource("Modelpath", "模型路徑", "Model path");
            TextResource("Choosetypeordropaspudfile", "選擇或拖放 .gguf 或 .spud 檔案", "Choose or drop a .gguf or .spud file");
            TextResource("Verify", "驗證模型檔案", "Verify model files");
            TextResource("Checkmemory", "估算記憶體用量", "Estimate memory");
            TextResource("Context", "上下文", "Context");
            TextResource("Contextlength", "上下文容量", "Context length");
            TextResource("ContextHint", "輸入 token 數（例如 70000 或 96K），留空由引擎決定。", "Enter tokens (e.g. 70000 or 96K). Leave blank for automatic sizing.");
            TextResource("Auto", "自動", "Auto");
            var context = Ui<ComboBox>("Context");
            if (context.SelectedIndex == 0) context.Text = L.T("自動", "Auto");
            TextResource("Advancedsettings", "進階配置", "Advanced settings");
            TextResource("CPUthreads", "CPU 執行緒", "CPU threads");
            TextResource("GPUexperts", "GPU 專家數", "GPU experts");
            TextResource("Prefillrows", "預填批次列數", "Prefill rows");
            TextResource("VRAMlimitMiB", "顯存上限 MiB", "VRAM limit (MiB)");
            TextResource("Resettoauto", "還原自動", "Reset to auto");
            TextResource("Leavefieldsblankforautomaticv", "留空使用自動值。手動填入的設定會優先套用。", "Leave fields blank for automatic values. Manual settings take priority.");
            TextResource("Memorybudget", "記憶體預算", "Memory budget");
            TextResource("VRAM", "顯存   VRAM", "VRAM");
            TextResource("SystemRAM", "系統 RAM", "System RAM");
            TextResource("LoadServer", "載入並啟動", "Load and start");
            TextResource("Autotune", "自動調校效能", "Auto-tune");
            TextResource("ModelTools", "手動檢查及調校（選用）", "Manual checks and tuning (optional)");
            TextResource("PlanHint", "預覽所需的 RAM 及 VRAM，毋須載入模型。", "Preview RAM and VRAM requirements without loading the model.");
            TextResource("VerifyHint", "如懷疑下載不完整或檔案損壞，可重新讀取模型及附檔。", "Check the model and its companion files if a download seems incomplete or damaged.");
            TextResource("TuneHint", "測試多組設定並儲存表現最佳的一組。需時數分鐘。", "Benchmark different settings and save the best result. This can take several minutes.");
            TextResource("StartupHint", "全自動模式下，如沒有相符的設定檔，Spud 會在啟動時測試不同配置，可能需時數分鐘。", "With all settings on Auto, Spud tests settings only if no saved profile matches. This can take several minutes.");
            TextResource("InspectProfileHint", "查看此模型在這部電腦上已儲存的調校結果。", "See the settings saved for this model on this PC.");
            TextResource("Spudchecksfilesandmemorybefor", "選擇模型後即可啟動。Spud 會自動檢查檔案及記憶體。", "Choose a model and start. Spud checks the files and available memory automatically.");
            TextResource("Sourcefiles", "來源檔案", "Source files");
            TextResource("SelectanymainGGUFshardSpudfin", "選擇任一主模型分片，其餘分片由轉換器自動尋找。視模型內容提供所需的附檔。", "Select any main GGUF shard. Spud finds the others. Include any required companion files below.");
            TextResource("Destination", "輸出位置", "Destination");
            TextResource("CreatesspudandspudplefilesBot", "會建立新的 .spud 和 .spudple。轉換器完成校驗後才發佈檔案。", "Creates .spud and .spudple files. Both are verified before installation.");
            TextResource("Convertandverify", "轉換並驗證", "Convert and verify");
            TextResource("Inspectfiles", "檢查來源", "Inspect files");
        }
    }
}
