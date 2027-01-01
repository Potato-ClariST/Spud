using System;
using System.Collections.Generic;
using System.Windows;
using System.Windows.Controls;

namespace SpudGui
{
    internal sealed partial class Shell
    {
        // The loader counts persistent weights once, including mapped host
        // buffers. Windows counters are sampled separately from these totals.
#pragma warning disable 0649
        internal sealed class Placement
        {
            public long vram, mapped, pageable, ple, vision, inactive;
            public long? gpu_extra, file_extra;
        }
#pragma warning restore 0649

        static string Size(long? bytes)
        {
            if (!bytes.HasValue || bytes.Value < 0) return "—";
            long n = bytes.Value;
            if (n == 0) return "0 B";
            if (n < 1024) return n+" B";
            if (n < 1048576) return (n/1024.0).ToString("N1")+" KiB";
            if (n < 1073741824) return (n/1048576.0).ToString("N1")+" MiB";
            return Plan.GiB(n)+" GiB";
        }

        void WeightSegment(int index, string id, long bytes, long total)
        {
            var col = Ui<Grid>("PlacementBar").ColumnDefinitions[index];
            var width = new GridLength((double)bytes/total, GridUnitType.Star);
            if (col.Width != width) col.Width = width;
            Set(id+"Weight",Size(bytes));
            Set(id+"Share",Percent(bytes,total));
        }

        internal void DisplayPlacement(Placement p, long working, ulong[] dxgi)
        {
            if (p == null) { Show("PlacementCard",false); return; }
            long host = p.mapped + p.pageable;
            long disk = p.ple + p.vision + p.inactive;
            long total = p.vram + host + disk;
            if (total <= 0) { Show("PlacementCard",false); return; }

            WeightSegment(0,"Vram",p.vram,total);
            WeightSegment(1,"Ram",host,total);
            WeightSegment(2,"Disk",disk,total);
            Set("WeightTotal",L.T("權重  ","Weights  ")+Size(total)+"    ·    "+L.T("檔案  ","Files  ")+Size(total+p.file_extra));
            Set("VramExtra",L.T("引擎額外配置  ","Engine overhead  ")+Size(p.gpu_extra));
            long? other = dxgi == null ? null : (long?)dxgi[0] - p.vram;
            Set("VramDetail",L.T("DXGI 用量減權重  ","DXGI usage − weights  ")+Size(other));
            Set("RamExtra",working >= host && working > 0
                ? L.T("其他工作集約  ","Other working set ≈ ")+Size(working-host)
                : L.T("工作集不足以估算開銷","Working set below allocation"));
            Set("RamDetail",L.T("映射  ","Mapped  ")+Size(p.mapped)+"  ·  "+L.T("可分頁  ","Pageable  ")+Size(p.pageable));

            var parts = new List<string>();
            if (p.ple > 0) parts.Add(L.T("SSD 分頁 PLE  ","SSD-backed PLE  ")+Size(p.ple));
            if (p.vision > 0) parts.Add(L.T("視覺  ","Vision  ")+Size(p.vision));
            if (p.inactive > 0) parts.Add(L.T("未載入  ","Unloaded  ")+Size(p.inactive));
            Set("DiskExtra",parts.Count==0 ? L.T("全部權重已載入","All weights loaded") : String.Join("  ·  ",parts));
            Set("DiskDetail",L.T("檔案額外開銷  ","File overhead  ")+Size(p.file_extra));
            Show("PlacementCard",true);
        }
    }
}
