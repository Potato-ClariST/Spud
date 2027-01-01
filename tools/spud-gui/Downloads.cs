using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Net;
using System.Security.Cryptography;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;

namespace SpudGui
{
    // Never copy request URLs or redirect targets to diagnostics or saved settings.
    internal sealed class ModelDownload
    {
        // Only this process can resume its own unpublished random file.
        // Never reopen an arbitrary user-supplied .partial for writing.
        static readonly System.Collections.Concurrent.ConcurrentDictionary<string,string> parts =
            new System.Collections.Concurrent.ConcurrentDictionary<string,string>(StringComparer.OrdinalIgnoreCase);
        string PartKey(string dest) { return dest + "|" + expected; }
        public volatile bool Pause;
        public bool CanResume { get { return !DataFile && expected != null; } }
        public long Offset(string dest)
        {
            string file;
            if (!CanResume || !parts.TryGetValue(PartKey(dest),out file) || !File.Exists(file)) return 0;
            var f = new FileInfo(file);
            if ((f.Attributes & FileAttributes.ReparsePoint) != 0) throw new InvalidDataException(L.T("請更換下載資料夾。","Choose another download folder."));
            return f.Length;
        }

        internal static long RangeLength(string header, long start, long remaining)
        {
            var m = Regex.Match(header ?? "", @"\Abytes (\d+)-(\d+)/(\d+)\z");
            long first,last,total;
            if (!m.Success || !Int64.TryParse(m.Groups[1].Value,out first) || !Int64.TryParse(m.Groups[2].Value,out last) ||
                !Int64.TryParse(m.Groups[3].Value,out total) || first != start || first < 1 || last < first ||
                total-1 != last || (remaining >= 0 && remaining != total-first))
                throw new InvalidDataException(L.T("續傳範圍不符，請重試或更換資料夾。","Invalid resume range. Retry or choose another folder."));
            CheckLength(total);
            return total;
        }
        readonly Uri source;
        readonly string expected;
        public readonly string Name;
        public readonly bool DataFile;

        static void CheckAddress(IPAddress address)
        {
            if (address.IsIPv4MappedToIPv6) address = address.MapToIPv4();
            var b = address.GetAddressBytes();
            bool blocked = IPAddress.IsLoopback(address) || (b.Length == 4
                ? b[0] == 0 || b[0] == 10 || b[0] == 127 || b[0] >= 224 ||
                  (b[0] == 100 && b[1] >= 64 && b[1] <= 127) ||
                  (b[0] == 169 && b[1] == 254) || (b[0] == 172 && b[1] >= 16 && b[1] <= 31) ||
                  (b[0] == 192 && b[1] == 168)
                : (b[0] & 0xe0) != 0x20 || address.IsIPv6Teredo || (b[0] == 0x20 && b[1] == 0x02));
            if (blocked) throw new InvalidDataException(L.T("只接受公開網絡下載位址。", "Use a public download address."));
        }

        static Uri Check(Uri uri)
        {
            if (uri == null || !uri.IsAbsoluteUri || uri.Scheme != Uri.UriSchemeHttps ||
                uri.Port != 443 || String.IsNullOrEmpty(uri.Host) || uri.UserInfo.Length != 0 || uri.Fragment.Length != 0)
                throw new InvalidDataException(L.T("請使用不含帳戶資料的 HTTPS 檔案連結。", "Use an HTTPS file link without account credentials."));
            IPAddress address;
            if (IPAddress.TryParse(uri.DnsSafeHost, out address)) CheckAddress(address);
            return uri;
        }

        public ModelDownload(string line, bool allowData = false)
        {
            var parts = Regex.Split(line.Trim(), @"\s+");
            if (parts.Length > 2 || (parts.Length == 2 && !Regex.IsMatch(parts[1], @"\A[0-9a-fA-F]{64}\z")))
                throw new InvalidDataException(L.T("請每行輸入一個網址，可在空格後加入 64 位十六進制 SHA-256。", "Enter one URL per line. Optionally add a space and a 64-digit hexadecimal SHA-256 checksum."));
            expected = parts.Length == 2 ? parts[1] : null;
            source = DownloadUri(parts[0]);
            Name = Uri.UnescapeDataString(source.Segments.Last());
            DataFile = allowData && Regex.IsMatch(Name,
                @"\A[^. ].*\.(txt|md|json|jsonl|csv|tsv|pdf|png|jpe?g|webp)\z", RegexOptions.IgnoreCase);
            if (Name.Length == 0 || Name[0] == '.' || Char.IsWhiteSpace(Name[0]) ||
                Name.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0 ||
                Regex.IsMatch(Name, @"\p{Cf}") ||
                Regex.IsMatch(Name, @"^(?:CON|NUL|AUX|PRN|COM[0-9¹²³]|LPT[0-9¹²³]) *\.", RegexOptions.IgnoreCase) ||
                (!DataFile && !Regex.IsMatch(Name, @"\A.+\.(gguf|gguf_file|spud|spudple)\z", RegexOptions.IgnoreCase)))
                throw new InvalidDataException(allowData
                    ? L.T("請使用支援的資料檔或模型檔直連。", "Use a direct link to a supported data or model file.")
                    : L.T("請開啟個別檔案頁面，貼上以 .gguf、.gguf_file、.spud 或 .spudple 結尾的連結。", "Open an individual file page and paste a .gguf, .gguf_file, .spud or .spudple link."));
        }

        internal static Uri DownloadUri(string text)
        {
            Uri uri;
            Uri.TryCreate(text, UriKind.Absolute, out uri);
            Check(uri);
            if (uri.Host != "huggingface.co" || !uri.IsDefaultPort ||
                !Regex.IsMatch(uri.AbsolutePath, @"^/[^/]+/[^/]+/blob/[^/]+/")) return uri;
            // Convert a public file page to its download URL, preserving the revision.
            var path = Regex.Replace(uri.AbsolutePath, @"^(/[^/]+/[^/]+/)blob/", "$1resolve/");
            return new Uri("https://huggingface.co" + path + uri.Query);
        }

        internal static List<ModelDownload> Prepare(string[] lines, string directory, bool allowData = false)
        {
            if (lines.Length == 0) throw new InvalidDataException(L.T("請加入模型下載連結。", "Add a model download link."));
            var items = lines.Select(x => new ModelDownload(x, allowData)).ToList();
            var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            foreach (var item in items) {
                var dest = Path.Combine(directory, item.Name);
                if (!seen.Add(item.Name) || File.Exists(dest) || Directory.Exists(dest))
                    throw new InvalidDataException(String.Format(L.T("檔名重複或目的地已存在 {0}。請調整清單或更換資料夾。",
                        "{0} is listed twice or already exists. Edit the list or choose a different folder."), item.Name));
            }
            return items;
        }

        // Only offer a complete pack that was part of this batch. A previously
        // downloaded pack with the same base name as a new GGUF is unrelated.
        internal static string NextModel(List<ModelDownload> items, string directory)
        {
            string completePack = null;
            foreach (var item in items)
            {
                string file = Path.Combine(directory, item.Name);
                switch (Path.GetExtension(file).ToLowerInvariant())
                {
                    case ".spud":
                    case ".spudple":
                        var pack = Path.ChangeExtension(file, ".spud");
                        if (completePack == null && File.Exists(pack) && File.Exists(Path.ChangeExtension(pack, ".spudple"))) completePack = pack;
                        break;
                    case ".gguf":
                        return file;
                }
            }
            return completePack;
        }

        static bool Redirect(int status)
        {
            return status == 301 || status == 302 || status == 303 || status == 307 || status == 308;
        }

        internal static void CheckLength(long length)
        {
            if (length > (128L << 30))
                throw new InvalidDataException(L.T("單一下載上限為 128 GiB。", "Downloads are limited to 128 GiB per file."));
        }

        internal static void RequireSpace(long length, long available)
        {
            if (available < length)
                throw new InvalidDataException(L.T("目的地空間不足，請更換資料夾或釋放空間。", "Not enough disk space. Free space or choose another folder."));
        }

        internal async Task<Uri> RedirectTarget(Uri current, Uri location, Func<string,string,CancellationToken,Task<bool>> confirm, CancellationToken token)
        {
            token.ThrowIfCancellationRequested();
            var target = Check(location);
            if (!String.Equals(current.Authority, target.Authority, StringComparison.OrdinalIgnoreCase)
                && (confirm == null || !await confirm(current.Authority, target.Authority, token).ConfigureAwait(false)))
                throw new InvalidDataException(L.T("已拒絕跨站下載。", "Cross-host download declined."));
            token.ThrowIfCancellationRequested();
            return target;
        }

        public async Task FetchAsync(string destination, CancellationToken token, Action<long,long> report,
            Func<bool> inference, Func<string,string,CancellationToken,Task<bool>> confirm, Action<Action> publish)
        {
            var next = source;
            long offset = Offset(destination);
            string digest = expected;
            try
            {
                for (int hop = 0; hop <= 8; hop++)
                {
                    token.ThrowIfCancellationRequested();
                    // Keep parsing and redirect confirmation offline. Resolve only
                    // on the download worker and check the actual peer too.
                    foreach (var ip in Dns.GetHostAddresses(next.DnsSafeHost)) CheckAddress(ip);
                    var request = WebRequest.CreateHttp(next);
                    if (offset > 0) request.AddRange(offset);
                    request.Proxy = null;
                    request.ServicePoint.BindIPEndPointDelegate = (point, endpoint, retry) => {
                        CheckAddress(endpoint.Address);
                        return null;
                    };
                    request.AllowAutoRedirect = false;
                    request.Timeout = request.ReadWriteTimeout = 60000;
                    request.UserAgent = "Spud-GUI/" + typeof(ModelDownload).Assembly.GetName().Version.ToString(3);
                    request.KeepAlive = false;
                    using (token.Register(request.Abort))
                    using (var response = (HttpWebResponse)request.GetResponse())
                    {
                        if (digest == null && next.Host.Equals("huggingface.co", StringComparison.OrdinalIgnoreCase)) {
                            string linked = (response.Headers["X-Linked-Etag"] ?? "").Trim().Trim('"');
                            if (Regex.IsMatch(linked, @"\A[0-9a-fA-F]{64}\z")) digest = linked;
                        }
                        if (Redirect((int)response.StatusCode))
                        {
                            if (hop == 8) break;
                            Uri location;
                            Uri.TryCreate(next, response.Headers["Location"], out location);
                            response.Close();
                            next = await RedirectTarget(next, location, confirm, token).ConfigureAwait(false);
                            continue;
                        }
                        string contentType = response.ContentType ?? "";
                        bool partial = response.StatusCode == HttpStatusCode.PartialContent;
                        long size = partial ? RangeLength(response.Headers["Content-Range"],offset,response.ContentLength) : response.ContentLength;
                        if ((!partial && response.StatusCode != HttpStatusCode.OK) ||
                            contentType.StartsWith("text/html", StringComparison.OrdinalIgnoreCase) ||
                            (!DataFile && (contentType.StartsWith("text/", StringComparison.OrdinalIgnoreCase) ||
                            contentType.StartsWith("application/json", StringComparison.OrdinalIgnoreCase))))
                            throw new InvalidDataException(L.T("來源沒有傳回完整檔案。請檢查連結及存取權限。", "No complete file returned. Check the link and access permissions."));
                        using (var stream = response.GetResponseStream())
                        using (token.Register(stream.Close))
                            publish(() => Save(stream, size, destination, token, report, inference, digest, partial ? offset : 0, CanResume));
                        return;
                    }
                }
                throw new InvalidDataException(L.T("重新導向次數過多，請更新下載連結。", "Too many redirects. Update the download link."));
            }
            catch (WebException e)
            {
                using (var response = e.Response as HttpWebResponse)
                {
                    token.ThrowIfCancellationRequested();
                    string status = response == null ? e.Status.ToString() : "HTTP " + (int)response.StatusCode;
                    if (status == "HTTP 401" || status == "HTTP 403")
                        throw new IOException(status + L.T("　來源拒絕存取。請使用公開檔案或更新已過期的連結。",
                            " Access denied. Use a public file or refresh the expired link."));
                    throw new IOException(String.Format(L.T("無法下載 {0}（{1}）。請檢查網絡與連結。",
                        "Could not download {0} ({1}). Check the connection and link."), Name, status));
                }
            }
            catch (InvalidDataException) { token.ThrowIfCancellationRequested(); throw; }
            catch (Exception)
            {
                token.ThrowIfCancellationRequested();
                throw new IOException(L.T("下載失敗。請檢查網絡、目的地寫入權限、剩餘空間與同名檔案。", "Download failed. Check the connection, write permissions, free space and existing filenames."));
            }
        }

        [System.Runtime.InteropServices.DllImport("kernel32.dll", CharSet = System.Runtime.InteropServices.CharSet.Unicode, SetLastError = true)]
        static extern bool GetDiskFreeSpaceEx(string directory, out ulong available, out ulong total, out ulong free);
        internal static long Available(string directory)
        {
            ulong available, total, free;
            if (!GetDiskFreeSpaceEx(directory, out available, out total, out free))
                throw new IOException(L.T("無法讀取目的地可用空間。", "Cannot check available disk space."));
            return (long)Math.Min((ulong)Int64.MaxValue, available);
        }

        // Stream into a unique file on the same volume. File.Move refuses to
        // overwrite an existing destination, including one created mid-transfer.
        internal void Save(Stream input, long length, string destination, CancellationToken token,
                           Action<long,long> report, Func<bool> inference = null, string digest = null, long offset = 0, bool resumable = false)
        {
            CheckLength(length);
            string directory = Path.GetDirectoryName(destination);
            digest = expected ?? digest;
            string prior = null;
            bool resume = resumable && CanResume;
            if (resume) parts.TryGetValue(PartKey(destination),out prior);
            if (offset > 0 && (prior == null || Offset(destination) != offset || offset >= length))
                throw new InvalidDataException(L.T("暫存檔已變更，請重試。","Partial file changed. Retry."));
            if (length > 0) RequireSpace(length - offset, Available(directory));
            string temp = Path.Combine(Path.GetDirectoryName(destination), ".spud-download-" +
                                       Guid.NewGuid().ToString("N") + ".partial");
            if (offset > 0) temp = prior;
            var file = new FileStream(temp, offset > 0 ? FileMode.Open : FileMode.CreateNew, FileAccess.ReadWrite, FileShare.None);
            if (resume) {
                parts[PartKey(destination)] = temp;
                if (prior != null && prior != temp) {
                    try { File.Delete(prior); } catch (IOException) { } catch (UnauthorizedAccessException) { }
                }
            }
            bool published = false, keep = false;
            try
            {
                using (file)
                using (var hash = digest == null ? null : SHA256.Create())
                {
                    var buffer = new byte[1024 * 1024];
                    var clock = Stopwatch.StartNew();
                    string ext = Path.GetExtension(Name).ToLowerInvariant();
                    string magic = DataFile || ext == ".spudple" ? "" : ext == ".spud" ? "SPUDPACK" : "GGUF";
                    long total = 0, intervalBytes = 0;
                    var pace = Stopwatch.StartNew();
                    int n;
                    while (total < offset) {
                        token.ThrowIfCancellationRequested();
                        n = file.Read(buffer,0,(int)Math.Min(buffer.Length,offset-total));
                        if (n == 0) throw new InvalidDataException();
                        hash.TransformBlock(buffer,0,n,buffer,0);
                        total += n;
                    }
                    while ((n = input.Read(buffer, 0, buffer.Length)) > 0)
                    {
                        token.ThrowIfCancellationRequested();
                        CheckLength(total + n);
                        if (length > 0 && total + n > length) throw new InvalidDataException(L.T("下載超出預期大小。","Download exceeds the expected size."));
                        if (length < 0) RequireSpace(n, Available(directory));
                        for (int i = 0; i < n && total + i < magic.Length; i++)
                            if (buffer[i] != magic[(int)total + i])
                                throw new InvalidDataException(L.T("模型檔頭不符，已中止下載。", "The model file header did not match the expected format. Download stopped."));
                        if (hash != null) hash.TransformBlock(buffer, 0, n, buffer, 0);
                        file.Write(buffer, 0, n);
                        total += n;
                        // Yield between MiB chunks during inference. Account for
                        // read and write time so slow links incur no extra wait.
                        intervalBytes += n;
                        if (intervalBytes >= buffer.Length) {
                            if (inference != null && inference()) {
                                int wait = (int)(intervalBytes * 1000 / (32L << 20) - pace.ElapsedMilliseconds);
                                if (wait > 0 && token.WaitHandle.WaitOne(wait)) token.ThrowIfCancellationRequested();
                            }
                            intervalBytes = 0;
                            pace.Restart();
                        }
                        if (clock.ElapsedMilliseconds >= 200) { report(total, length); clock.Restart(); }
                    }
                    token.ThrowIfCancellationRequested();
                    if (total == 0 || total < magic.Length || (length >= 0 && total != length))
                        throw new InvalidDataException(L.T("檔案長度不符，請重新下載。", "The file size did not match. Download the file again."));
                    if (hash != null)
                    {
                        hash.TransformFinalBlock(new byte[0], 0, 0);
                        var actual = BitConverter.ToString(hash.Hash).Replace("-", "");
                        if (!String.Equals(actual, digest, StringComparison.OrdinalIgnoreCase))
                            throw new InvalidDataException(L.T("SHA-256 不符，已捨棄本次下載的檔案。", "The SHA-256 checksum did not match. The downloaded file was discarded."));
                    }
                    file.Flush(true);
                    report(total, length);
                }
                token.ThrowIfCancellationRequested();
                File.Move(temp, destination);
                published = true;
            }
            catch (Exception e)
            {
                keep = resume && (Pause || (!token.IsCancellationRequested && (e is IOException || e is WebException))) &&
                    File.Exists(temp) && new FileInfo(temp).Length > 0 && new FileInfo(temp).Length < length;
                throw;
            }
            finally
            {
                if (resume && !keep) parts.TryRemove(PartKey(destination),out prior);
                if (!published && !keep) {
                    try { File.Delete(temp); }
                    catch (IOException) { }
                    catch (UnauthorizedAccessException) { }
                }
            }
        }
    }
}
