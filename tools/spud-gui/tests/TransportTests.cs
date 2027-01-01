// Compiled with the desktop transport and plan classes. The same test executable
// doubles as a child and grandchild, so no shell or model binary is required.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Web.Script.Serialization;

namespace SpudGui
{
    internal static class TransportTests
    {
        static readonly string Self = typeof(TransportTests).Assembly.Location;
        static readonly string Key = Guid.NewGuid().ToString("N");
        static readonly Encoding Utf8 = new UTF8Encoding(false, true);
        static readonly string[] Args = { "C:\\模型 路徑\\", "a\\\"b", "", "末尾 \\\\", "& (test) %HOME% |" };
        const int TimeoutMs = 8000;

        static void Check(bool condition, string message)
        {
            if (!condition) throw new InvalidOperationException(message);
        }

        static string Report(bool fits, bool matches)
        {
            const long GiB = 1L << 30;
            return new JavaScriptSerializer().Serialize(new {
                schema = 1, units = "bytes", fits, ctx = 65536, kv_k = "q8", kv_v = "q8",
                threads = 8, speculation = "mtp-2",
                budget = new { gpu_available = 5 * GiB, host_available = 9 * GiB, host_headroom = 2 * GiB },
                placement = new {
                    gpu_required = 5 * GiB, host_required = 9 * GiB + (fits ? 0 : 1),
                    gpu_experts = 2200, reserve = new { prefill_tile = 2048 }
                },
                memory_audit = new { matches },
                diagnostics = new { effective = new { experts_source = "planner" } },
                alternatives = new object[] { new { prefill_chunk = 512 }, new { ctx = 32768 } }
            });
        }

        static void Planning()
        {
            Check(Plan.Failure(1, "Cannot load amdhip64_7.dll").Contains("AMD Radeon") &&
                Plan.Failure(1, "This build requires AMD driver HIP 71726434").Contains("AMD Radeon"),
                "Missing portable driver guidance");
            Plan plan = Plan.Parse(Report(true, true), 0);
            Check(plan.Fits && plan.Host == 9L << 30 && plan.GpuAvailable == 5L << 30 &&
                plan.Details.Contains(2048.ToString("N0")), "Placement and tile at exact capacity");
            plan = Plan.Parse(Report(false, true), 1);
            Check(!plan.Fits && plan.Message.Contains("1 MiB") &&
                plan.Details.Contains(32768.ToString("N0")), "Capacity rejection and suggested context");
            foreach (string bad in new[] { Report(true, false), Report(false, true) })
            {
                try { Plan.Parse(bad, 0); }
                catch (InvalidDataException) { continue; }
                throw new InvalidOperationException("Accepted inconsistent exit status or memory audit");
            }
        }

        static async Task Within(Task task)
        {
            Check(await Task.WhenAny(task, Task.Delay(TimeoutMs)) == task, "Test timed out");
            await task;
        }

        static async Task ExpectCancelled(Task task)
        {
            try { await Within(task); }
            catch (OperationCanceledException) { return; }
            throw new InvalidOperationException("Expected cancellation");
        }

        static int Child(string[] args)
        {
            Console.SetOut(new StreamWriter(Console.OpenStandardOutput(), Utf8) { AutoFlush = true });
            Console.SetError(new StreamWriter(Console.OpenStandardError(), Utf8) { AutoFlush = true });
            if (args[0] == "echo")
            {
                Check(args.Skip(1).SequenceEqual(Args), "Windows argv round trip");
                Check(Environment.GetEnvironmentVariable("SPUD_API_KEY") == null, "Inherited credential");
                Check(Environment.GetEnvironmentVariable("SPUD_TRACE_DIR") == null, "Inherited tracing");
#if SPUD_PORTABLE
                Check(Environment.GetEnvironmentVariable("PATH") == Environment.SystemDirectory &&
                    Environment.GetEnvironmentVariable("ROCM_PATH") == null &&
                    Environment.GetEnvironmentVariable("HIP_PATH") == null &&
                    Environment.GetEnvironmentVariable("VIRTUAL_ENV") == null,
                    "Portable worker inherited SDK search paths");
#endif
                Console.Error.WriteLine(new string('a', 131072));
                Console.Error.WriteLine("輸出結束");
                Console.Write(new string('b', 131072) + "完整");
                return 27;
            }
            if (args[0] == "tree")
            {
                Check(Environment.GetEnvironmentVariable("SPUD_API_KEY") == "test-child-only", "Missing key override");
                using (var nested = Process.Start(new ProcessStartInfo(Self, "sleep")
                    { UseShellExecute = false, CreateNoWindow = true }))
                {
                    Console.Error.WriteLine(Process.GetCurrentProcess().Id + "," + nested.Id);
                    nested.WaitForExit(15000);
                }
            }
            else Thread.Sleep(15000); // bounded even on a broken job assignment
            return 0;
        }

        static async Task Processes()
        {
            string previous = Environment.GetEnvironmentVariable("SPUD_API_KEY");
            string trace = Environment.GetEnvironmentVariable("SPUD_TRACE_DIR");
            Environment.SetEnvironmentVariable("SPUD_API_KEY", "inherited");
            Environment.SetEnvironmentVariable("SPUD_TRACE_DIR", "fixture");
            try
            {
                var errors = new List<string>();
                string[] argv = new[] { "echo" }.Concat(Args).ToArray();
                using (var worker = new Worker(Self, argv, null, errors.Add))
                {
                    Task<int> run = worker.RunAsync(CancellationToken.None);
                    await Within(run);
                    Check(run.Result == 27, "Child exit code");
                    Check(worker.Output == new string('b', 131072) + "完整", "Lost stdout");
                    Check(errors.SequenceEqual(new[] { new string('a', 131072), "輸出結束" }), "Lost stderr");
                }

                var ids = new TaskCompletionSource<string>();
                using (var cancel = new CancellationTokenSource())
                using (var worker = new Worker(Self, new[] { "tree" }, "test-child-only", line => ids.TrySetResult(line)))
                {
                    Task<int> run = worker.RunAsync(cancel.Token);
                    await Within(Task.WhenAny(ids.Task, run));
                    await Task.Yield();
                    Check(ids.Task.IsCompleted, "Child exited before reporting process tree");
                    string[] pair = ids.Task.Result.Split(',');
                    using (var child = Process.GetProcessById(int.Parse(pair[0])))
                    using (var grandchild = Process.GetProcessById(int.Parse(pair[1])))
                    {
                        // Acquire process handles before cancellation, even on a fast exit.
                        Check(!child.HasExited && !grandchild.HasExited, "Process tree ended early");
                        cancel.Cancel();
                        await ExpectCancelled(run);
                        Check(child.WaitForExit(3000) && grandchild.WaitForExit(3000), "Leaked worker tree");
                    }
                }
            }
            finally
            {
                Environment.SetEnvironmentVariable("SPUD_API_KEY", previous);
                Environment.SetEnvironmentVariable("SPUD_TRACE_DIR", trace);
            }
        }

        static async Task Run()
        {
            Planning();
            Console.WriteLine("Plan capacity, alternatives and audit checks passed.");
            await Processes();
            Console.WriteLine("Worker argv, environment, output and process tree cancellation passed.");
        }

        static int Main(string[] args)
        {
            try
            {
                if (args.Length != 0) return Child(args);
                Run().GetAwaiter().GetResult();
                return 0;
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine(ex.ToString().Replace(Key, "[key]"));
                return 1;
            }
        }
    }
}
