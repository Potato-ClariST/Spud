"""Run the .cmd launchers against stand-ins for spud.exe and cargo.exe."""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CSC = Path(os.environ.get("SystemRoot", "")) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
# Success, a reported error, an access violation and a missing DLL.
CODES = [0, 1, 0xC0000005, 0xC0000135]
SOURCE = """
using System;
using System.IO;
class Fake {
    static int Main(string[] args) {
        string name = Path.GetFileNameWithoutExtension(Environment.GetCommandLineArgs()[0]);
        string key = name + (Array.IndexOf(args, "--help") >= 0 ? "_help" : "");
        File.AppendAllText(Environment.GetEnvironmentVariable("FAKE_LOG"), key + "\\n");
        return unchecked((int)uint.Parse(Environment.GetEnvironmentVariable("FAKE_" + key) ?? "0"));
    }
}
"""


@unittest.skipUnless(CSC.is_file(), "needs Windows and the .NET Framework compiler")
class Launchers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory(prefix="spud launchers ")
        cls.addClassCleanup(temp.cleanup)
        cls.dir = Path(temp.name)
        cls.release = cls.dir / "target/release"
        cls.release.mkdir(parents=True)
        source = cls.dir / "fake.cs"
        source.write_text(SOURCE)
        fake = cls.release / "spud.exe"
        subprocess.run([CSC, "/nologo", f"/out:{fake}", source], check=True, stdout=subprocess.DEVNULL)
        for copy in ("cargo.exe", "portable/spud.exe"):
            (cls.dir / copy).parent.mkdir(exist_ok=True)
            shutil.copy(fake, cls.dir / copy)
        shutil.copy(ROOT / "Spud.cmd", cls.dir)
        for name in ("Spud.cmd", "Check-GPU.cmd"):
            shutil.copy(ROOT / "scripts/portable" / name, cls.dir / "portable")

    def launch(self, script, **codes):
        log = self.dir / "calls.txt"
        log.write_text("")
        env = dict(os.environ, FAKE_LOG=str(log), PATH=f"{self.dir};{os.environ['PATH']}")
        env.update({f"FAKE_{name}": str(code) for name, code in codes.items()})
        done = subprocess.run(["cmd", "/d", "/c", script], cwd=(self.dir / script).parent, env=env,
                              stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
        return done.returncode, done.stdout, log.read_text().split()

    def check(self, script, message, calls):
        for code in CODES:
            with self.subTest(script=script, code=hex(code)):
                status, output, seen = self.launch(str(self.dir / script), spud=code)
                self.assertEqual(status == 0, code == 0)
                self.assertEqual(message in output, code != 0)
                self.assertEqual(seen, calls)

    def test_only_zero_is_success(self):
        self.check("Spud.cmd", "Check the error above", ["spud_help", "spud"])
        self.check("portable/Spud.cmd", "Check the error above", ["spud"])
        self.check("portable/Check-GPU.cmd", "Update the AMD graphics driver", ["spud"])

    def test_a_broken_engine_is_rebuilt(self):
        script = str(self.dir / "Spud.cmd")
        for code in CODES[1:]:
            with self.subTest(code=hex(code)):
                status, _, seen = self.launch(script, spud_help=code)
                self.assertEqual((status, seen), (0, ["spud_help", "cargo", "spud"]))
                status, output, seen = self.launch(script, spud_help=code, cargo=code)
                self.assertNotEqual(status, 0)
                self.assertIn("Check the error above", output)
                self.assertEqual(seen, ["spud_help", "cargo"])


if __name__ == "__main__":
    unittest.main()
