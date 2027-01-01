using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;

namespace SpudGui
{
    // PDH's English counter names work on localized Windows installations.
    // Sum processes per physical engine, then take the busiest engine.
    internal sealed class Hardware : IDisposable
    {
        [StructLayout(LayoutKind.Sequential)]
        struct Memory {
            internal uint Size, Load;
            internal ulong Total, Free, Page, PageFree, Virtual, VirtualFree, Extended;
        }
        [DllImport("kernel32.dll")] static extern bool GlobalMemoryStatusEx(ref Memory memory);
        [DllImport("kernel32.dll")] static extern bool GetSystemTimes(out long idle, out long kernel, out long user);
        [DllImport("pdh.dll")] static extern uint PdhOpenQueryW(IntPtr source, IntPtr data, out IntPtr query);
        [DllImport("pdh.dll")] static extern uint PdhCloseQuery(IntPtr query);
        [DllImport("pdh.dll", CharSet=CharSet.Unicode)] static extern uint PdhAddEnglishCounterW(IntPtr query, string path, IntPtr user, out IntPtr counter);
        [DllImport("pdh.dll")] static extern uint PdhCollectQueryData(IntPtr query);
        [DllImport("pdh.dll")] static extern uint PdhGetFormattedCounterArrayW(IntPtr counter, uint format, ref uint bytes, out uint count, IntPtr buffer);
        IntPtr query, counter, buffer;
        uint allocated;
        long lastIdle, lastTotal;
        bool primed;
        public double? Cpu, Gpu;
        public long Total, Used;

        public Hardware()
        {
            if (PdhOpenQueryW(IntPtr.Zero,IntPtr.Zero,out query)==0 &&
                PdhAddEnglishCounterW(query,@"\GPU Engine(*)\Utilization Percentage",IntPtr.Zero,out counter)!=0)
                Dispose();
        }
        public void Dispose()
        {
            if (query!=IntPtr.Zero) PdhCloseQuery(query);
            Marshal.FreeHGlobal(buffer);
            query=buffer=IntPtr.Zero;
        }
        public void Sample(ulong luid)
        {
            var m=new Memory {Size=(uint)Marshal.SizeOf(typeof(Memory))};
            if (GlobalMemoryStatusEx(ref m)) { Total=(long)m.Total; Used=Total-(long)m.Free; }
            long idle,kernel,user;
            if (GetSystemTimes(out idle,out kernel,out user)) {
                long total=kernel+user;
                if (lastTotal>0 && total>lastTotal)
                    Cpu=Math.Max(0,Math.Min(100,100.0*(1-(double)(idle-lastIdle)/(total-lastTotal))));
                lastIdle=idle; lastTotal=total;
            }
            Gpu=null;
            if (query==IntPtr.Zero || PdhCollectQueryData(query)!=0) return;
            if (!primed) { primed=true; return; }
            uint size=allocated,count;
            const uint format=0x200;
            uint status=PdhGetFormattedCounterArrayW(counter,format,ref size,out count,buffer);
            if (status==0x800007D2 && size>0 && size<16777216) {
                Marshal.FreeHGlobal(buffer);
                buffer=IntPtr.Zero;
                buffer=Marshal.AllocHGlobal((int)size);
                allocated=size;
                status=PdhGetFormattedCounterArrayW(counter,format,ref size,out count,buffer);
            }
            if (status!=0 || count>allocated/24) return;
            var engines=new Dictionary<string,double>();
            string filter=String.Format("luid_0x{0:x8}_0x{1:x8}_",luid>>32,(uint)luid);
            for (int i=0;i<count;i++) {
                // x64 PDH_FMT_COUNTERVALUE_ITEM_W contains name, status and aligned double.
                IntPtr item=IntPtr.Add(buffer,24*i);
                if ((uint)Marshal.ReadInt32(item,8)>1) continue;
                string name=Marshal.PtrToStringUni(Marshal.ReadIntPtr(item));
                int start=name.IndexOf("luid_",StringComparison.OrdinalIgnoreCase);
                if (start<0 || (luid!=0 && name.IndexOf(filter,StringComparison.OrdinalIgnoreCase)<0)) continue;
                string engine=name.Substring(start);
                double value;
                engines.TryGetValue(engine,out value);
                value+=BitConverter.Int64BitsToDouble(Marshal.ReadInt64(item,16));
                engines[engine]=value;
                Gpu=Math.Min(100,Math.Max(Gpu??0,value));
            }
        }
    }
}
