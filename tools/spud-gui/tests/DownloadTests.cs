using System;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Threading;

namespace SpudGui
{
    internal static class DownloadTests
    {
        const string Prefix = "https://example.invalid/";

        static void Check(bool condition, string name)
        {
            if (!condition) throw new InvalidDataException("Check failed: " + name);
        }

        static void Reject<T>(Action action) where T : Exception
        {
            try { action(); }
            catch (T) { return; }
            throw new Exception("Expected " + typeof(T).Name);
        }

        sealed class Fragments : MemoryStream
        {
            public Fragments(byte[] bytes) : base(bytes) { }
            public override int Read(byte[] buffer, int offset, int count)
            {
                return base.Read(buffer, offset, Math.Min(count, 3));
            }
        }

        static void Parse(string dir)
        {
            string url = "https://huggingface.co/user/model/blob/abc/subdir/text%20main.gguf?download=true";
            Check(ModelDownload.DownloadUri(url).AbsoluteUri == url.Replace("/blob/", "/resolve/"), "Hub revision");
            var items = ModelDownload.Prepare(new[] {
                url, Prefix + "分片-00001-of-00002.gguf?signature=test",
                Prefix + "分片-00002-of-00002.gguf", Prefix + "embedding.gguf_file",
                Prefix + "pack.spud", Prefix + "pack.spudple" }, dir);
            Check(items.Count == 6 && items[0].Name == "text main.gguf" &&
                  items[1].Name == "分片-00001-of-00002.gguf", "filename and query");
            foreach (string bad in new[] {
                "http://example.invalid/a.gguf", "file:///c:/a.gguf", "https://u:p@example.invalid/a.gguf",
                "https://127.1.1.1/a.gguf", "https://[::1]/a.gguf", "https://[::ffff:10.0.0.1]/a.gguf",
                "https://100.64.0.1/a.gguf", "https://169.254.1.1/a.gguf", "https://172.31.1.1/a.gguf",
                "https://[fe80::1]/a.gguf", "https://example.invalid:444/a.gguf",
                Prefix + ".a.gguf", Prefix + "%20x.gguf",
                Prefix + "NUL.gguf", Prefix + "x%3Astream.gguf", Prefix + "download.exe",
                Prefix + "a.gguf#token", Prefix + "a.gguf 1234", Prefix + "a.gguf%00.spud"
            }) Reject<InvalidDataException>(() => new ModelDownload(bad));
            Reject<InvalidDataException>(() => ModelDownload.Prepare(new[] {
                Prefix + "FILE.gguf", Prefix + "other/file.gguf" }, dir));
        }

        static void Publish(string dir)
        {
            var payload = Encoding.ASCII.GetBytes("SPUDPACKstreamed-fixture");
            string digest;
            using (var hash = SHA256.Create())
                digest = BitConverter.ToString(hash.ComputeHash(payload)).Replace("-", "").ToLowerInvariant();
            string url = Prefix + "test.spud";
            var item = new ModelDownload(url + "  " + digest);
            var a = new Uri(url);
            var b = new Uri("https://untrusted.invalid/test");
            Reject<InvalidDataException>(() => item.RedirectTarget(a,b,null,CancellationToken.None).GetAwaiter().GetResult());
            var hops = new System.Collections.Generic.List<string>();
            Func<string,string,CancellationToken,System.Threading.Tasks.Task<bool>> ask = (from,to,token) => {
                hops.Add(from + ">" + to); return System.Threading.Tasks.Task.FromResult(true);
            };
            item.RedirectTarget(a,b,ask,CancellationToken.None).GetAwaiter().GetResult();
            item.RedirectTarget(b,a,ask,CancellationToken.None).GetAwaiter().GetResult();
            Check(hops.SequenceEqual(new[]{"example.invalid>untrusted.invalid","untrusted.invalid>example.invalid"}),"per-hop confirmation");
            Reject<InvalidDataException>(() => ModelDownload.RequireSpace(10,9));
            Reject<InvalidDataException>(() => ModelDownload.CheckLength((128L << 30) + 1));
            ModelDownload.CheckLength(128L << 30);
            string dest = Path.Combine(dir, item.Name);
            long result = 0;
            Action<long,long> report = (n, length) => result = n;
            item.Save(new Fragments(payload), payload.Length, dest, CancellationToken.None, report);
            Check(result == payload.Length && File.ReadAllBytes(dest).SequenceEqual(payload), "fragmented payload and SHA");
            Reject<InvalidDataException>(() => ModelDownload.Prepare(new[] { url }, dir));
            Reject<IOException>(() => new ModelDownload(url).Save(new Fragments(Encoding.ASCII.GetBytes("SPUDPACKnew")),
                -1, dest, CancellationToken.None, report));
            Check(File.ReadAllBytes(dest).SequenceEqual(payload), "late file collision");
            File.Delete(dest);
            Check(ModelDownload.RangeLength("bytes 10-19/20",10,10) == 20,"valid resume range");
            Reject<InvalidDataException>(() => ModelDownload.RangeLength("bytes 9-19/20",10,11));
            Reject<InvalidDataException>(() => ModelDownload.RangeLength("bytes 10-18/20",10,9));
            item.Pause = true;
            Reject<InvalidDataException>(() => item.Save(new Fragments(payload.Take(10).ToArray()), payload.Length,
                dest,CancellationToken.None,report,null,null,0,true));
            var retry = new ModelDownload(url + " " + digest);
            Check(retry.Offset(dest) == 10 && !File.Exists(dest), "only resumable partial exists");
            retry.Save(new Fragments(payload.Skip(10).ToArray()),payload.Length,dest,CancellationToken.None,report,null,null,10,true);
            Check(retry.Offset(dest)==0 && File.ReadAllBytes(dest).SequenceEqual(payload),"rehash and publish resumed download");
            File.Delete(dest);
            using (var cancel = new CancellationTokenSource()) {
                Reject<OperationCanceledException>(() => item.Save(new Fragments(payload), -1, dest,
                    cancel.Token, (n, total) => cancel.Cancel()));
            }
            Reject<InvalidDataException>(() => new ModelDownload(url + " " + new String('0',64)).Save(
                new Fragments(payload), -1, dest, CancellationToken.None, report));
            Reject<InvalidDataException>(() => item.Save(new Fragments(payload), payload.Length + 1,
                dest, CancellationToken.None, report));
            Reject<InvalidDataException>(() => new ModelDownload(Prefix + "test.gguf").Save(
                new Fragments(payload), -1, dest, CancellationToken.None, report));
            Check(!Directory.EnumerateFileSystemEntries(dir).Any(), "unpublished files cleaned up");
        }

        static void Handoff(string dir)
        {
            var main = ModelDownload.Prepare(new[] { Prefix + "model.spud" }, dir);
            var side = ModelDownload.Prepare(new[] { Prefix + "model.spudple" }, dir);
            var sources = ModelDownload.Prepare(new[] { Prefix + "model.gguf", Prefix + "mmproj.gguf" }, dir);
            string pack = Path.Combine(dir, "model.spud");
            string ple = Path.Combine(dir, "model.spudple");
            File.WriteAllText(pack, "fixture");
            Check(ModelDownload.NextModel(main, dir) == null, "missing companion");
            File.WriteAllText(ple, "fixture");
            Check(ModelDownload.NextModel(main, dir) == pack && ModelDownload.NextModel(side, dir) == pack,
                  "completed pair from either download");
            Check(ModelDownload.NextModel(sources, dir) == Path.Combine(dir, "model.gguf"), "first GGUF");
            main.AddRange(sources);
            Check(ModelDownload.NextModel(main, dir) == Path.Combine(dir, "model.gguf"), "GGUF before complete v2 pack");
            File.Delete(pack);
            File.Delete(ple);
        }

        static int Main()
        {
            string dir = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "下載 " + Guid.NewGuid().ToString("N"));
            try {
                Directory.CreateDirectory(dir);
                Parse(dir);
                Publish(dir);
                Handoff(dir);
                Directory.Delete(dir);
                Console.WriteLine("Offline URL, queue, SHA-256, streaming, cancellation and publication checks passed.");
                return 0;
            } catch (Exception error) {
                Console.Error.WriteLine(error);
                return 1;
            }
        }
    }
}
