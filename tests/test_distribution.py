from pathlib import Path
import tomllib
import unittest


class Release(unittest.TestCase):
    def test_license_and_lock_index(self):
        root = tomllib.loads(Path("Cargo.toml").read_text())
        self.assertIn("Apache License", Path("LICENSE").read_text())
        for member in root["workspace"]["members"]:
            package = tomllib.loads((Path(member) / "Cargo.toml").read_text())["package"]
            license = package["license"]
            if license == {"workspace": True}:
                license = root["workspace"]["package"]["license"]
            self.assertEqual(license, "Apache-2.0")
        import subprocess,json
        locked = json.loads(subprocess.check_output(["cargo","metadata","--locked","--all-features",
            "--format-version","1","--filter-platform","x86_64-pc-windows-msvc"]))["packages"]
        self.assertTrue(all(p["name"] not in {"r-efi","wasi"} for p in locked))
        rows = Path("third_party/rust-dependencies.tsv").read_text().splitlines()[1:]
        self.assertCountEqual([(p["name"], p["version"]) for p in locked],
                              [tuple(row.split("\t")[:2]) for row in rows])
        self.assertTrue(all(row.split("\t")[2] for row in rows))

    def test_notice_and_links(self):
        notice = " ".join(Path("third_party/radiance/NOTICE").read_text().split())
        self.assertIn("Copyright 2026 Deadcode", notice)
        for unused in ["LFM Open License", "Qwen Community License", "OpenMDW"]:
            self.assertNotIn(unused, notice)
        provenance = Path("docs/upstream-provenance.md").read_text(encoding="utf8")
        self.assertNotIn("/seppia/blob/",provenance.lower())
        self.assertEqual(Path("THIRD_PARTY.md").read_text(encoding="utf8").count("weights/placement.rs"),2)

    def test_portable_imports_notices_and_links(self):
        script=Path("scripts/Build-SpudPortable.ps1").read_text(encoding="utf8")
        for check in ("--coff-imports","DelayImport","amdhip64_7.dll","THIRD_PARTY_LICENSES","COPYING",
                      "rust_notices.py --check","-split '#',2","https?://|#"):
            self.assertIn(check,script)
        self.assertIn("Copyright Qwen", Path("third_party/Qwen/NOTICE").read_text(encoding="utf8"))
        self.assertIn("Jesús Gulfo",Path("third_party/Basalt/NOTICE").read_text(encoding="utf8"))
