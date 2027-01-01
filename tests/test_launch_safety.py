from pathlib import Path
import unittest
import os
import shutil
import subprocess
import tempfile

class Launch(unittest.TestCase):
    def test_drag_drop(self):
        for p in ("Spud.cmd","scripts/portable/Spud.cmd"):
            cmd = Path(p).read_text()
            self.assertNotIn("%*",cmd)
            self.assertNotIn("spud 0.2.",cmd)
            self.assertIn('"%~1"',cmd)
    @unittest.skipUnless(os.name == "nt", "requires cmd.exe")
    def test_real_cmd_forwards_filenames(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            src = root / "Stub.cs"
            src.write_text('class Stub { static void Main(string[] args) { '
                           'System.IO.File.WriteAllLines("argv.txt", args); } }')
            compiler = Path(os.environ["WINDIR"]) / r"Microsoft.NET\Framework64\v4.0.30319\csc.exe"
            subprocess.run([compiler, "/nologo", "/out:spud.exe", src], cwd=root, check=True)
            (root / "target/release").mkdir(parents=True)
            shutil.copy(root / "spud.exe", root / "target/release")
            args = ["A & echo INJECTED>flag & b.spud", "model | log.spud", "a^b.spud",
                    "a %OS% !OS! (x).spud", "--ctx", "64K"]
            # Deliver each literal through the caller's environment. The outer
            # cmd parses its own %variables% before the batch file can run.
            env = dict(os.environ, **{f"DROP{i}": v for i,v in enumerate(args)})
            call = "Spud.cmd " + " ".join(f'"%DROP{i}%"' for i in range(len(args)))
            for cmd in ["Spud.cmd", "scripts/portable/Spud.cmd"]:
                shutil.copy(cmd, root / "Spud.cmd")
                subprocess.run("cmd.exe /d /v:off /c " + call, env=env, cwd=root,
                               stdin=subprocess.DEVNULL, check=True, timeout=10)
                self.assertFalse((root / "flag").exists())
                self.assertEqual((root / "argv.txt").read_text().splitlines(), ["chat"] + args)

    def test_validate_before_io(self):
        for file, start in (("Shell","string ModelPath()"),("Import","static void AddSource"),("Import","string NewPackPath()")):
            code = Path("tools/spud-gui/"+file+".cs").read_text(encoding="utf-8").split(start)[1]
            self.assertLess(code.index("LocalPath("), code.index(".Exists("))

    def test_unc_checks_precede_io(self):
        for file, start, operation in [
            ("Import","void SuggestPack()", "File.Exists"),
            ("Runtime","foreach (string name in new[]{\"Projector\",\"Draft\"})", "File.Exists"),
            ("DownloadPage","browse.Click +=", "Directory.Exists"),
            ("DownloadPage","string dir = target.Text.Trim()", "Directory.Exists"),
        ]:
            code=Path("tools/spud-gui/"+file+".cs").read_text(encoding="utf8").split(start,1)[1]
            self.assertLess(code.index("LocalPath("),code.index(operation))
        code=Path("tools/spud-gui/DownloadPage.cs").read_text(encoding="utf8")
        self.assertNotIn("Dispatcher.Invoke(",code)
        self.assertIn("Dispatcher.InvokeAsync(",code)

    def test_browse_and_redirect_prompt_order(self):
        text = Path("tools/spud-gui/Import.cs").read_text(encoding="utf8")
        browse = text.split("button.Click +=",1)[1].split("dialog.ShowDialog",1)[0]
        self.assertIn("LocalPath(ImportPath(box))",browse)
        self.assertNotIn("dialog.FileName = ImportPath(box)",browse)
        text = Path("tools/spud-gui/Downloads.cs").read_text(encoding="utf8")
        fetch = text.split("public async Task FetchAsync",1)[1]
        self.assertLess(fetch.index("hop == 8"),fetch.index("await RedirectTarget"))
        self.assertLess(fetch.index("response.Close()"),fetch.index("await RedirectTarget"))
