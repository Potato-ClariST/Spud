"""Offline guard for native GGUF integration, independent of installed weights."""
from pathlib import Path
import csv
import re
from runpy import run_path
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
CHECK = run_path(str(ROOT / "tests/wmma/decode/quant_coverage.py"))
FORMATS = CHECK["FORMATS"]


def source(path):
    return (ROOT / "crates" / path).read_text(encoding="utf-8")


class QuantRouting(unittest.TestCase):
    def test_gguf_type_numbers(self):
        table = source("spud-gguf/src/gguf.rs").split("pub fn encoding(")[1].split("_ =>")[0]
        definitions = re.findall(r"(\d+)\s*=>\s*(\w+),", table)
        self.assertCountEqual([(int(k), name) for k, name in definitions],
                              [(v[0], name) for name, v in FORMATS.items()])

    def test_format_sets(self):
        for file, constant in [("spud-format/src/capabilities.rs", "MATRIX_ENCODINGS"),
                               ("spud/src/ops/tests/formats.rs", "FORMATS")]:
            body = re.search(rf"const {constant}: \[Encoding; 29\] =\s*\[(.*?)\];", source(file), re.S)[1]
            self.assertCountEqual(re.findall(r"\w+", body), FORMATS.keys(), file)
        hip = source("spud/kernels/shared/quant/formats.hpp")
        self.assertCountEqual(re.findall(r"\bX\(\w+,\s*X?(\w+),", hip), FORMATS.keys())

    def test_model_format_operation_evidence(self):
        evidence = ROOT / "docs/results/gfx1201-residency-policy/linked.csv"
        with evidence.open(encoding="utf-8", newline="") as file:
            rows = csv.reader(file)
            self.assertEqual(next(rows), CHECK["LINK"])
            CHECK["linked"](list(rows))

    def test_libtest_keeps_first_row_in_either_stream_order(self):
        with TemporaryDirectory() as folder:
            log = Path(folder) / "probe.log"
            for prefix in ["", "test resident::gpu::tests::coverage ... "]:
                log.write_text(prefix + "COVER Muse,F32\nCOVER Nano,F32\n", encoding="utf-8")
                self.assertEqual(CHECK["transcript"](log), "COVER Muse,F32\nCOVER Nano,F32\n")

    def test_shared_projection_grid(self):
        path = ROOT / "docs/results/gfx1201-residency-policy/projections.csv"
        with path.open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        for mode in ["hip", "trial"]:
            grid = [row for row in rows if row["mode"] == mode]
            CHECK["complete"](((r["format"], int(r["rows"]), r["half"]) for r in grid),
                              ((fmt, n, str(h)) for fmt in FORMATS for n, h in CHECK["CASES"]), mode)
            if mode == "trial":
                observed = [[r["format"], int(r["rows"]), r["half"] == "True",
                             r["direct_muse_nano"], r["qwen4"], r["relative_l2"]] for r in grid]
                CHECK["shared_projections"](observed)
                for fmt in ("F16", "F32", "BF16", "IQ2_XXS"):
                    row = next(r for r in observed if r[0] == fmt and r[2])
                    original = row[3]
                    row[3] = row[4] if fmt != "IQ2_XXS" else "private"
                    with self.assertRaises(ValueError):
                        CHECK["shared_projections"](observed)
                    row[3] = original

    def test_direct_operands_and_router_precision(self):
        path = ROOT / "docs/results/gfx1201-residency-policy/precision.csv"
        with path.open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        cases = list(CHECK["precision_cases"]())
        self.assertEqual(len(cases), 96)
        expected = [(*case, f"projection={i}") for case in cases for i in range(case[3].count("("))]
        expected += [(*case, "router weights") for case in cases if case[3] == "[(F32, 512)]"]
        CHECK["complete"](((r["k"], r["rows"], r["half"], r["matrices"], r["output"]) for r in rows),
                          expected, "projection precision and router")
        for r in rows:
            self.assertEqual((int(r["changed"]), float(r["max_abs"])), (0, 0), r)
            if r["output"] == "router weights":
                self.assertEqual(int(r["elements"]), 10 * int(r["rows"]), r)
                self.assertEqual(r["top10_id_mismatches"], "0", r)

    def test_missing_duplicated_or_divergent_projection_is_rejected(self):
        rows = [[*key, "kernel", "ppp", "Core", "0"] for key in CHECK["expected"]()]
        CHECK["linked"](rows)
        for wrong in [rows[:-1], rows + [rows[0]], [rows[1], *rows[1:]]]:
            with self.assertRaises(ValueError):
                CHECK["linked"](wrong)
        next(r for r in rows if r[:3] == ["Nano", "IQ2_XXS", "multi_row_dot"])[3] = "private"
        with self.assertRaises(ValueError):
            CHECK["linked"](rows)


if __name__ == "__main__":
    unittest.main()
