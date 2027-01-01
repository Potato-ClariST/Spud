using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.IO;
using System.IO.Pipes;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.Win32.SafeHandles;

namespace SpudGui
{
    // One launch, one private job. Only the worker inherits the three pipe ends.
    internal sealed class Worker : IDisposable
    {
        const int OutputLimit = 16 * 1024 * 1024;
        readonly object gate = new object();
        readonly string executable;
        readonly string[] arguments;
        readonly string apiKey, desktopKey;
        readonly Action<string> onErrorLine;
        SafeFileHandle activeJob;
        bool started, disposed;
        volatile bool cancelled;

        public string Output { get; private set; }

        public Worker(string executable, string[] arguments, string apiKey, Action<string> onErrorLine, string desktopKey = null)
        {
            if (String.IsNullOrEmpty(executable) || !Path.IsPathRooted(executable))
                throw new ArgumentException("An absolute executable path is required.");
            if (apiKey != null && apiKey.IndexOf('\0') >= 0)
                throw new ArgumentException("Invalid API key.");
            this.executable = Path.GetFullPath(executable);
            this.arguments = (string[])arguments.Clone();
            if (desktopKey != null && (apiKey == null || desktopKey == apiKey || desktopKey.IndexOf('\0') >= 0))
                throw new ArgumentException("Invalid desktop key.");
            this.apiKey = apiKey;
            this.desktopKey = desktopKey;
            this.onErrorLine = onErrorLine;
            Output = String.Empty;
        }

        public async Task<int> RunAsync(CancellationToken token)
        {
            lock (gate)
            {
                if (disposed) throw new ObjectDisposedException("Worker");
                if (started) throw new InvalidOperationException("Worker already started.");
                started = true;
            }
            using (token.Register(Cancel))
            {
                int code = await Task.Factory.StartNew<int>(Execute, CancellationToken.None,
                    TaskCreationOptions.LongRunning, TaskScheduler.Default).ConfigureAwait(false);
                token.ThrowIfCancellationRequested();
                if (cancelled) throw new OperationCanceledException();
                return code;
            }
        }

        public void Cancel()
        {
            lock (gate)
            {
                cancelled = true;
                if (activeJob != null) activeJob.Dispose();
            }
        }

        public void Dispose()
        {
            lock (gate) disposed = true;
            Cancel();
        }

        int Execute()
        {
            if (cancelled) throw new OperationCanceledException();
            using (var job = CreateJobObjectW(IntPtr.Zero, null))
            using (var output = new AnonymousPipeServerStream(PipeDirection.In, HandleInheritability.Inheritable))
            using (var error = new AnonymousPipeServerStream(PipeDirection.In, HandleInheritability.Inheritable))
            {
                if (job.IsInvalid) throw new Win32Exception();
                var limits = new JobLimits { Flags = 0x2000 }; // JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                Check(SetInformationJobObject(job, 9, ref limits, Marshal.SizeOf(limits)));
                using (var process = Launch(job, output, error))
                {
                    lock (gate)
                    {
                        activeJob = job;
                        if (cancelled) job.Dispose();
                    }
                    Task stdout = Drain(job, delegate { Capture(output); });
                    Task stderr = Drain(job, delegate { Log(error); });
                    int code;
                    try
                    {
                        Check(WaitForSingleObject(process, UInt32.MaxValue) == 0);
                        Check(GetExitCodeProcess(process, out code));
                    }
                    finally
                    {
                        // A descendant can hold a writer open after its parent exits.
                        lock (gate) activeJob = null;
                        job.Dispose();
                    }
                    Task.WhenAll(stdout, stderr).GetAwaiter().GetResult();
                    return code;
                }
            }
        }

        static Task Drain(SafeFileHandle job, Action read)
        {
            return Task.Factory.StartNew(delegate
            {
                try { read(); }
                catch
                {
                    // A failed consumer must not leave a worker blocked on a full pipe.
                    job.Dispose();
                    throw;
                }
            }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
        }

        void Capture(Stream stream)
        {
            var chunk = new byte[32768];
            using (var bytes = new MemoryStream())
            {
                bool overflow = false;
                int n;
                while ((n = stream.Read(chunk, 0, chunk.Length)) != 0)
                {
                    overflow |= bytes.Length + n > OutputLimit;
                    if (!overflow) bytes.Write(chunk, 0, n);
                }
                if (overflow) throw new InvalidDataException("Worker stdout exceeded 16 MiB.");
                Output = Encoding.UTF8.GetString(bytes.GetBuffer(), 0, (int)bytes.Length);
            }
        }

        void Log(Stream stream)
        {
            using (var reader = new StreamReader(stream, Encoding.UTF8))
            {
                string line;
                while ((line = reader.ReadLine()) != null)
                    if (onErrorLine != null) onErrorLine(line);
            }
        }

        // Windows CRT escaping doubles backslashes before a closing quote,
        // and adds one more escape before an embedded literal quote.
        static void AppendArgument(StringBuilder command, string value)
        {
            if (value == null || value.IndexOf('\0') >= 0)
                throw new ArgumentException("Invalid worker argument.");
            if (command.Length != 0) command.Append(' ');
            command.Append('"');
            int slashes = 0;
            foreach (char c in value)
            {
                if (c == '\\') { slashes++; continue; }
                command.Append('\\', c == '"' ? slashes * 2 + 1 : slashes).Append(c);
                slashes = 0;
            }
            command.Append('\\', slashes * 2).Append('"');
        }

#if !SPUD_PORTABLE
        static string SdkUnder(string venv)
        {
            return String.IsNullOrEmpty(venv) ? null :
                Path.Combine(venv, "Lib", "site-packages", "_rocm_sdk_devel");
        }

#endif

        byte[] ChildEnvironment(string pipe = null)
        {
            var vars = new SortedDictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            // Copy the Windows and runtime settings needed by the worker.
            // Never forward the launcher's credentials, tracing or replay flags.
            foreach (string name in new[] {
                "SystemRoot", "SystemDrive", "WINDIR", "ComSpec", "TEMP", "TMP", "PATH", "PATHEXT",
                "USERPROFILE", "LOCALAPPDATA", "APPDATA", "ProgramData", "ProgramFiles", "ProgramFiles(x86)",
                "ProgramW6432", "CommonProgramFiles", "OS", "COMPUTERNAME", "PROCESSOR_IDENTIFIER",
                "PROCESSOR_ARCHITECTURE", "NUMBER_OF_PROCESSORS", "VIRTUAL_ENV", "ROCM_PATH", "HIP_PATH",
                "HIP_DEVICE_LIB_PATH", "SPUD_HIP_DEVICE", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL",
                "GPU_RESOURCE_CACHE_SIZE", "HIP_LAUNCH_BLOCKING" })
            {
                string value = Environment.GetEnvironmentVariable(name);
                if (!String.IsNullOrEmpty(value)) vars[name] = value;
            }
            if (pipe != null) vars["SPUD_CONSOLE_PIPE"] = pipe;
            if (arguments.Length > 0 && arguments[0] == "optimize" && Array.IndexOf(arguments, "--suite") >= 0)
                vars["SPUD_TUNE_PROGRESS"] = "1";
            if (apiKey != null) vars["SPUD_API_KEY"] = apiKey;
            if (desktopKey != null) vars["SPUD_DESKTOP_KEY"] = desktopKey;
#if SPUD_PORTABLE
            foreach (string key in new[] { "VIRTUAL_ENV", "ROCM_PATH", "HIP_PATH", "HIP_DEVICE_LIB_PATH" })
                vars.Remove(key);
            vars["PATH"] = Environment.SystemDirectory;
#else
            string home = Environment.GetEnvironmentVariable("USERPROFILE");
            string gui = AppDomain.CurrentDomain.BaseDirectory;
            string prefix = gui;
            foreach (string root in new[] { gui, Path.Combine(gui, "rocm"),
                Environment.GetEnvironmentVariable("ROCM_PATH"),
                SdkUnder(Environment.GetEnvironmentVariable("VIRTUAL_ENV")),
                SdkUnder(String.IsNullOrEmpty(home) ? null : Path.Combine(home, ".venv-rocm")) })
            {
                if (String.IsNullOrEmpty(root) || !File.Exists(Path.Combine(root, "bin", "amdhip64_7.dll")))
                    continue;
                string sdk = Path.GetFullPath(root);
                vars["ROCM_PATH"] = vars["HIP_PATH"] = sdk;
                prefix += ";" + Path.Combine(sdk, "bin");
                break;
            }
            string path;
            vars["PATH"] = vars.TryGetValue("PATH", out path) ? prefix + ";" + path : prefix;
#endif
            var block = new StringBuilder();
            foreach (var pair in vars)
                block.Append(pair.Key).Append('=').Append(pair.Value).Append('\0');
            return Encoding.Unicode.GetBytes(block.Append('\0').ToString());
        }

        // A server owns no GUI handles or stdio pipes. Publish its identity
        // before it can bind a port or start loading model weights.
        internal System.Diagnostics.Process LaunchServer(string pipe, Action<System.Diagnostics.Process> publish)
        {
            var command = new StringBuilder();
            AppendArgument(command, executable);
            foreach (string arg in arguments) AppendArgument(command, arg);
            var start = new StartupInfo { Size = Marshal.SizeOf(typeof(StartupInfo)) - IntPtr.Size };
            byte[] environment = ChildEnvironment(pipe);
            ProcessInfo child;
            try {
                const uint flags = 0x08000000 | 0x400 | 4; // No window, Unicode, suspended
                Check(CreateProcessW(executable, command, IntPtr.Zero, IntPtr.Zero, false, flags,
                    environment, Path.GetDirectoryName(executable), ref start, out child));
            } finally { Array.Clear(environment, 0, environment.Length); }
            System.Diagnostics.Process process = null;
            try {
                process = System.Diagnostics.Process.GetProcessById((int)child.ProcessId);
                publish(process);
                Check(ResumeThread(child.Thread) != UInt32.MaxValue);
                return process;
            } catch {
                TerminateProcess(child.Process, 1);
                if (process != null) process.Dispose();
                throw;
            } finally { CloseHandle(child.Thread); CloseHandle(child.Process); }
        }

        [DllImport("kernel32.dll", SetLastError = true)]
        static extern uint ResumeThread(IntPtr thread);
        [DllImport("kernel32.dll")]
        static extern bool TerminateProcess(IntPtr process, uint code);

        SafeFileHandle Launch(SafeFileHandle job, AnonymousPipeServerStream output,
                              AnonymousPipeServerStream error)
        {
            var command = new StringBuilder();
            AppendArgument(command, executable);
            foreach (string arg in arguments) AppendArgument(command, arg);
            byte[] environment = ChildEnvironment();
            // Close the parent's stdin writer immediately so a read sees EOF.
            using (var input = new AnonymousPipeServerStream(PipeDirection.Out, HandleInheritability.Inheritable))
            using (var stdin = input.ClientSafePipeHandle)
            using (var stdout = output.ClientSafePipeHandle)
            using (var stderr = error.ClientSafePipeHandle)
            {
                var start = new StartupInfo {
                    Size = Marshal.SizeOf(typeof(StartupInfo)),
                    Flags = 0x101, // STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW, SW_HIDE
                    Input = stdin.DangerousGetHandle(), Output = stdout.DangerousGetHandle(),
                    Error = stderr.DangerousGetHandle()
                };
                IntPtr size = IntPtr.Zero;
                InitializeProcThreadAttributeList(IntPtr.Zero, 2, 0, ref size);
                if (size == IntPtr.Zero) throw new Win32Exception();
                IntPtr handles = IntPtr.Zero;
                bool initialized = false;
                try
                {
                    start.Attributes = Marshal.AllocHGlobal(size);
                    Check(InitializeProcThreadAttributeList(start.Attributes, 2, 0, ref size));
                    initialized = true;
                    handles = Marshal.AllocHGlobal(4 * IntPtr.Size);
                    Marshal.Copy(new[] { start.Input, start.Output, start.Error, job.DangerousGetHandle() },
                                 0, handles, 4);
                    // HANDLE_LIST limits inheritance. JOB_LIST attaches the process
                    // atomically, so even an abrupt GUI exit cannot orphan a worker.
                    Check(UpdateProcThreadAttribute(start.Attributes, 0, new IntPtr(0x20002), handles,
                        new IntPtr(3 * IntPtr.Size), IntPtr.Zero, IntPtr.Zero));
                    Check(UpdateProcThreadAttribute(start.Attributes, 0, new IntPtr(0x2000D),
                        IntPtr.Add(handles, 3 * IntPtr.Size), new IntPtr(IntPtr.Size), IntPtr.Zero, IntPtr.Zero));
                    if (cancelled) throw new OperationCanceledException();
                    ProcessInfo process;
                    const uint flags = 0x08000000 | 0x00080000 | 0x00000400; // No window, extended startup, Unicode
                    Check(CreateProcessW(executable, command, IntPtr.Zero, IntPtr.Zero, true, flags,
                        environment, Path.GetDirectoryName(executable), ref start, out process));
                    CloseHandle(process.Thread);
                    return new SafeFileHandle(process.Process, true);
                }
                finally
                {
                    if (initialized) DeleteProcThreadAttributeList(start.Attributes);
                    Marshal.FreeHGlobal(start.Attributes);
                    Marshal.FreeHGlobal(handles);
                    Array.Clear(environment, 0, environment.Length);
                }
            }
        }

        static void Check(bool ok)
        {
            if (!ok) throw new Win32Exception();
        }

        [StructLayout(LayoutKind.Sequential)]
        struct StartupInfo
        {
            public int Size;
            public IntPtr Reserved, Desktop, Title;
            public uint X, Y, Width, Height, Columns, Rows, Fill, Flags;
            public ushort Show, ReservedSize;
            public IntPtr ReservedBytes, Input, Output, Error, Attributes;
        }

        [StructLayout(LayoutKind.Sequential)]
        struct ProcessInfo
        {
            public IntPtr Process, Thread;
            public uint ProcessId, ThreadId;
        }

        [StructLayout(LayoutKind.Sequential)]
        struct JobLimits
        {
            public long ProcessTime, JobTime;
            public uint Flags;
            public UIntPtr MinWorkingSet, MaxWorkingSet;
            public uint ActiveProcesses;
            public UIntPtr Affinity;
            public uint Priority, Scheduling;
            public ulong ReadOps, WriteOps, OtherOps, ReadBytes, WriteBytes, OtherBytes;
            public UIntPtr ProcessMemory, JobMemory, PeakProcessMemory, PeakJobMemory;
        }

        [DllImport("kernel32.dll", SetLastError = true, ExactSpelling = true, CharSet = CharSet.Unicode)]
        static extern SafeFileHandle CreateJobObjectW(IntPtr attributes, string name);
        [DllImport("kernel32.dll", SetLastError = true)]
        static extern bool SetInformationJobObject(SafeFileHandle job, int kind, ref JobLimits limits, int size);
        [DllImport("kernel32.dll", SetLastError = true)]
        static extern bool InitializeProcThreadAttributeList(IntPtr list, int count, int flags, ref IntPtr size);
        [DllImport("kernel32.dll", SetLastError = true)]
        static extern bool UpdateProcThreadAttribute(IntPtr list, int flags, IntPtr name,
            IntPtr value, IntPtr size, IntPtr previous, IntPtr returned);
        [DllImport("kernel32.dll")]
        static extern void DeleteProcThreadAttributeList(IntPtr list);
        [DllImport("kernel32.dll", SetLastError = true, ExactSpelling = true, CharSet = CharSet.Unicode)]
        static extern bool CreateProcessW(string file, StringBuilder command, IntPtr processAttributes,
            IntPtr threadAttributes, bool inherit, uint flags, [In] byte[] environment, string directory,
            ref StartupInfo start, out ProcessInfo process);
        [DllImport("kernel32.dll", SetLastError = true)]
        static extern uint WaitForSingleObject(SafeFileHandle handle, uint milliseconds);
        [DllImport("kernel32.dll", SetLastError = true)]
        static extern bool GetExitCodeProcess(SafeFileHandle process, out int code);
        [DllImport("kernel32.dll")]
        static extern bool CloseHandle(IntPtr handle);
    }
}
