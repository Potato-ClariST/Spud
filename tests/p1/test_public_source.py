"""Offline review archive checks, no Git mutations or downloads."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from review_source import PUBLIC_GUIDES, FIXTURES, broken_links, check_file, public_files


class PublicSource(unittest.TestCase):
    def test_paths(self):
        for path in ("../main.rs", "docs/../main.rs", "tools/.env", "docs/file.patch", "docs/report.pdf", "docs/run.exe",
                     "models/test.txt", "docs/trace.spud", "docs/trace.spudple",
                     "target/report.txt", "tests/log.txt:other", "docs\\test.md",
                     "docs/run.png", "benchmark-results/test.csv", ".git/config"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                check_file(path, b"")
        for path in ("build/hip.rs", "Cargo.lock", "third_party/radiance/NOTICE",
                     "docs/results/qwen4-mtp-residency.csv"):
            check_file(path, b"test")

    def test_only_reviewed_application_icon(self):
        name = "tools/spud-gui/Spud.ico"
        data = (Path(__file__).resolve().parents[2] / name).read_bytes()
        check_file(name, data)
        for path, content in ((name, b""), (name, data + b"x"), ("tools/other.ico", data)):
            with self.subTest(path=path), self.assertRaises(ValueError):
                check_file(path, content)

    def test_sensitive_data(self):
        for data in (b"D:" + b"/AIWorkspace/project/file", b"ghp_" + b"X" * 36, b"https://" + b"user:pass@example.invalid",
                     b"C:" + b"\\Users\\someone\\report", b"unexpected\0binary"):
            with self.assertRaises(ValueError):
                check_file("docs/report.md", data)

    def test_release_selection(self):
        fixtures = {"docs/" + n for n in FIXTURES}
        files = dict.fromkeys(PUBLIC_GUIDES | fixtures, b"")
        files["docs/results/private.csv"] = b"local"
        files["docs/upstream-provenance.md"] = b"[trial](archive/old.md) [MIT](../LICENSE)"
        files["LICENSE"] = b"terms"
        public = public_files(files)
        self.assertNotIn("docs/results/private.csv", public)
        self.assertTrue(fixtures <= public.keys())
        self.assertEqual(public["docs/upstream-provenance.md"], b"trial [MIT](../LICENSE)")
        self.assertEqual(public_files(public), public)

    def test_local_links(self):
        files = {"docs/README.md": b"[ok](../build/hip.rs#test) [dir](../build/) "
                 b"[url](https://example.invalid) [bad](missing.md)", "build/hip.rs": b""}
        self.assertEqual(list(broken_links(files)), ["docs/README.md -> missing.md"])
