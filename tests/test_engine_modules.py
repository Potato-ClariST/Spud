"""Build boundaries for the engine, its workspace tools and device code."""
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUFFIXES = {".rs", ".cpp", ".hpp", ".hip"}
# These files are siblings of their hardware harness and compiled only via
# cfg(test). Keep the historical names used in device test filters.
HARNESSES = {
    "resident/gqa/checks.rs", "resident/gqa/gqa16.rs",
    "resident/gpu/transfer_tests.rs", "resident/cpu/bench.rs",
    "resident/weights/quant/replay.rs",
}


def production():
    for tree in ("build", "crates", "tools"):
        for path in (ROOT / tree).rglob("*"):
            if path.suffix not in SUFFIXES or not path.is_file():
                continue
            rel = path.relative_to(ROOT)
            if {"tests", "target", "bin", "obj"} & set(rel.parts) or path.name == "tests.rs":
                continue
            name = rel.as_posix().removeprefix("crates/spud/src/")
            if name in HARNESSES or name.startswith("resident/trace/"):
                continue
            yield rel.as_posix(), len(path.read_bytes().splitlines())


class EngineModules(unittest.TestCase):
    def test_production_files_are_bounded(self):
        sizes = dict(production())
        self.assertIn("crates/spud/src/resident/serve/registry.rs", sizes)
        self.assertEqual({k: v for k, v in sizes.items() if v > 500}, {})

    def test_bench_does_not_import_application_source(self):
        for path in (ROOT / "tools/spud-bench/src").rglob("*.rs"):
            self.assertNotIn("crates/spud/src/", path.read_text(encoding="utf-8"), path)


if __name__ == "__main__":
    unittest.main()
