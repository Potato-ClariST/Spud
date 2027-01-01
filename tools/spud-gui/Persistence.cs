using System;
using System.IO;
using System.Security.Cryptography;
using System.Web.Script.Serialization;

namespace SpudGui
{
    internal sealed partial class Shell
    {
        static string SessionKey()
        {
            byte[] bytes = new byte[32];
            using (var rng = RandomNumberGenerator.Create()) rng.GetBytes(bytes);
            return Convert.ToBase64String(bytes);
        }

        void SaveLocal(string path, object data)
        {
            Directory.CreateDirectory(home);
            var json = new JavaScriptSerializer { MaxJsonLength = 16 * 1024 * 1024 };
            string tmp = path + "." + Guid.NewGuid().ToString("N") + ".tmp";
            try {
                File.WriteAllText(tmp, json.Serialize(data));
                if (File.Exists(path)) File.Replace(tmp, path, null);
                else File.Move(tmp, path);
            } finally { if (File.Exists(tmp)) File.Delete(tmp); }
        }
    }
}
