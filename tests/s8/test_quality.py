"""Run with python -B tests/s8/test_quality.py without a model or GPU."""
import json
import math
from pathlib import Path
import tempfile
import unittest

from quality import solved, summarize
from heldout import correct, report as heldout_report


class Tests(unittest.TestCase):
    def test_long_completion(self):
        self.assertTrue(correct(" 31 + 17*units\n# comment", 17, 31))
        self.assertFalse(correct(" units * 17", 17, 31))
        self.assertFalse(correct(" units * 23 + 19", 17, 31))
        self.assertFalse(correct(" eval('17*units+31')", 17, 31))

    def test_heldout_report(self):
        cases = {name: (0, range(257)) for name in ("attention", "lib", "quant")}
        cases["early"] = (32, range(8160))
        rows = [dict(name=k, tokens=len(ids), seconds=2., ttft=float(bool(gen)),
                     generated=[1]*gen, nll=0.) for k, (gen, ids) in cases.items()]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stock.jsonl"

            def check(data):
                path.write_text("\n".join(map(json.dumps, data)))
                return heldout_report(path, cases, lambda ids: " units * 17 + 31")

            self.assertEqual(check(rows)["rust_ppl"], 1.)
            self.assertTrue(check(rows)["early"])
            with self.assertRaises(ValueError):
                check(rows[:-1])
            rows[-1]["generated"] = [1, 248044, 2]
            with self.assertRaises(ValueError):
                check(rows)
            rows[-1]["generated"] = [248044]
            rows[0]["nll"] = math.inf
            with self.assertRaises(ValueError):
                check(rows)

    def test_coding_behavior(self):
        self.assertTrue(solved("square", " x*x\n\n# next function"))
        self.assertTrue(solved("square", " x ** 2"))
        self.assertTrue(solved("ceil_div", " (a + b - 1)//b"))
        self.assertFalse(solved("ceil_div", " a//b + 1"))
        self.assertFalse(solved("even", " 1 - x%2"))
        self.assertFalse(solved("square", " __import__('math').pow(x,2)"))
        self.assertFalse(solved("square", " x ** 1000000"))
        self.assertFalse(solved("square", " 1 / x"))

    def test_report(self):
        cases = {"code": (0, 3), "text": (0, 2), "square": (2, 16), "early": (2, 2222)}
        rows = [dict(name=name, tokens=n, seconds=2., ttft=float(bool(gen)), generated=[1]*gen, peak_working_set=4096,
                     nll=math.log(8) if name == "code" else 0.) for name, (gen, n) in cases.items()]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stock.jsonl"

            def run(data):
                path.write_text("\n".join(map(json.dumps, data)))
                return summarize(path, cases, lambda ids: " Marigold.", "stock")

            report = run(rows)
            self.assertAlmostEqual(report["aggregate"], 2.)
            self.assertFalse(report["coding"]["square"])
            self.assertTrue(report["retrieval"]["early"]["found"])
            rows[0]["prefill_nll"] = math.log(4)
            with self.assertRaises(ValueError):
                run(rows)
            rows[1]["prefill_nll"] = math.log(16)
            report = run(rows)
            self.assertAlmostEqual(report["prefill_aggregate"], 4.)
            self.assertAlmostEqual(report["prefill_perplexity"]["code"], 2.)
            self.assertAlmostEqual(report["aggregate"], 2.)
            rows[0]["prefill_nll"] = math.nan
            with self.assertRaises(ValueError):
                run(rows)
            rows[0]["prefill_nll"] = 0.
            with self.assertRaises(ValueError):
                run(rows[:-1])
            rows[0]["nll"] = math.nan
            with self.assertRaises(ValueError):
                run(rows)


if __name__ == "__main__":
    unittest.main()
