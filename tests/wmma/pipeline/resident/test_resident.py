"""CPU-only checks for the fixed-route replay. No HIP calls."""
from importlib.util import module_from_spec, spec_from_file_location
import io
from pathlib import Path
import unittest

import numpy as np

spec = spec_from_file_location("resident_bench", Path(__file__).with_name("bench.py"))
bench = module_from_spec(spec)
spec.loader.exec_module(bench)


class FakeDevice:
    """Use distinct FP16 bit patterns per arm and slab to catch mix-ups."""
    def call(self, name, dest, value, size):
        assert name == "hipMemset" and value == 255 and dest.nbytes == size.value
        dest.fill(np.nan)

    def download(self, dest, shape, dtype):
        assert dest.shape == shape and dest.dtype == dtype
        return dest

    def elapsed(self, jobs, repeat=1):
        for job in jobs:
            job()
        return {"host_us": float(len(jobs)), "event_us": 0.0}

    def check(self):
        pass


def example():
    outputs = [(np.empty((n, 512), np.float16), n) for n in (2, 3, 5)]
    fp, int8 = [], []
    expected = {}
    for arm, ops, offset in (("fp", fp, 1), ("int8", int8, -1)):
        for i, (dest, _) in enumerate(outputs):
            def run(y=dest, value=offset*(i+1)):
                y.fill(value)
            run.name = f"{arm}_{i}"
            run()
            ops.append(run)
        expected[arm] = bench.digest_bytes(np.vstack([v for v, _ in outputs]))

    def pack():
        pass
    pack.name = "pack"
    plan = bench.schedule(dict(fp=pack, int8=pack), dict(fp=fp, int8=int8))
    return plan, outputs, expected, [dict(group=g) for g in ("resident", "uploads", "uploads")]


class ResidentReplay(unittest.TestCase):
    def test_shared_and_mixed_layouts(self):
        plan = bench.schedule(dict(fp="f", int8="q"), dict(fp=list("ABC"), int8=list("XYZ")))
        self.assertEqual(plan["all"]["int8"], list("qXYZ"))
        self.assertEqual(plan["all"]["int8_repack"], list("qXqYqZ"))
        self.assertEqual(plan["all"]["resident_int8"], list("qXfBC"))
        self.assertEqual(plan["all"]["uploads_int8"], list("fAqYZ"))
        self.assertEqual(plan["uploads"]["int8_reuse"], list("YZ"))
        self.assertEqual(plan["resident"]["fp"], list("fA"))

    def test_oracle_and_mixed_output_check(self):
        plan, outputs, expected, rows = example()
        bench.validate(FakeDevice(), plan, outputs, expected, rows)
        self.assertTrue(all(row["fp_sha256"] != row["int8_sha256"] for row in rows))
        plan["all"]["resident_int8"][-1] = plan["all"]["int8"][-1]
        with self.assertRaisesRegex(ValueError, "changed output"):
            bench.validate(FakeDevice(), plan, outputs, expected, rows)
        expected["fp"] = "incorrect"
        with self.assertRaisesRegex(ValueError, "linked output changed"):
            bench.validate(FakeDevice(), plan, outputs, expected, rows)

    def test_missing_write(self):
        plan, outputs, expected, rows = example()
        plan["uploads"]["int8_reuse"] = plan["uploads"]["int8_reuse"][:-1]
        with self.assertRaisesRegex(ValueError, "invalid output"):
            bench.validate(FakeDevice(), plan, outputs, expected, rows)

    def test_balanced_blocks_no_sample_inflation(self):
        info = dict(t=5, fmt="test", layer=1, split="test", capture_sha256="", resident_pairs=2,
                    pairs=10, resident_share=0.2, uploads=2)
        plan, *_ = example()
        stream = io.StringIO()
        timings = bench.measure(FakeDevice(), plan, info, stream)
        self.assertEqual(len(timings), 18*6)
        self.assertEqual(len(stream.getvalue().splitlines()), 18*6)
        summary, paired, gain = bench.summarize(info, plan, timings)
        self.assertEqual(len(paired), len(summary)*6)
        for i, row in enumerate(summary):
            self.assertEqual(row["n"], 6)
            orders = [p["order"] for p in paired[6*i:6*i+6]]
            self.assertEqual(orders.count("AB"), 3)
            self.assertEqual(orders.count("BA"), 3)
            self.assertTrue(all(a != b for a, b in zip(orders, orders[1:])))
        self.assertEqual(gain["all_resident_int8_ratio"], 4/5)
        self.assertEqual(gain["int8_marginal_pack_pct"], 25)
        self.assertEqual(gain["int8_sharing_saved_us"], 2)


if __name__ == "__main__":
    unittest.main()
