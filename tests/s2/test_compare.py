"""Synthetic tests for the S2 comparator. No GPU, model or llama.cpp needed."""
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from compare import check, compare, index_fixture, predictions, read, score, validate_selection


class Tests(unittest.TestCase):
    def test_precision_policy(self):
        def comparison():
            return {"metrics": {name: {"max_l2": 0., "different": 0} for name in
                    ["l_last", "logits", "ple_rows", "ple_embd", "selected", "ffn_moe_topk"]}}

        pairs = {pair: comparison() for pair in
                 ["stock/scalar", "float/scalar", "scalar/hip", "scalar8/hip8"]}
        scores = {key: {"greedy": [42]} for key in
                  ["stock", "scalar", "float", "scalar8", "hip", "hip8"]}
        report = {"short": {"comparisons": pairs, "scores": scores},
                  "long": {"scores": {"stock": {"retrieval": True}}}}
        scores["stock"]["greedy"] = [21]
        stock = pairs["stock/scalar"]["metrics"]
        stock["logits"]["max_l2"] = 0.2
        stock["selected"]["different"] = 1
        stock["ffn_moe_topk"]["different"] = 1
        check(report)
        pairs["scalar8/hip8"]["metrics"]["logits"]["max_l2"] = 0.002
        with self.assertRaises(ValueError):
            check(report)
        pairs["scalar8/hip8"]["metrics"]["logits"]["max_l2"] = 0.
        stock["ple_rows"]["different"] = 1
        with self.assertRaises(ValueError):
            check(report)

    def test_teacher_forcing(self):
        values = np.array([10000., 9999., 9998.], dtype="<f4")
        self.assertAlmostEqual(score(values, 2), 2 + math.log(1 + math.exp(-1) + math.exp(-2)))
        trace = {(i, "logits", -1, 0): values for i in range(3)}
        results = predictions(trace, [0, 1, 2], range(3), True)
        self.assertEqual(results["count"], 2)
        self.assertAlmostEqual(results["sum_nll"], score(values, 1) + score(values, 2))
        self.assertAlmostEqual(results["perplexity"], math.exp(results["sum_nll"] / 2))

    def test_first_route_and_layer(self):
        a = {(1, "l_last", 0, 0): np.ones(4), (1, "l_last", 1, 0): np.ones(4),
             (1, "ffn_moe_logits", 1, 0): np.arange(10, dtype="f")}
        b = {key: x.copy() for key, x in a.items()}
        b[1, "l_last", 1, 0][0] += 1.
        b[1, "ffn_moe_logits", 1, 0][0] += 3.
        result = compare(a, b)
        self.assertEqual(result["first_layer_over_1e_3"], [1, 1, .5])
        self.assertEqual(result["first_route_change"][:2], [1, 1])
        self.assertEqual(result["metrics"]["l_last"]["max_abs"], 1.)

    def test_coverage_and_type(self):
        with tempfile.TemporaryDirectory() as base:
            path = Path(base) / "trace"
            values = np.zeros(248320, dtype="<f4")
            header = b"0 logits f 248320\n"
            valid = header + values.tobytes()
            path.write_bytes(valid)
            self.assertEqual(len(read(path, [0], True, False, logits_only=True)), 1)
            with self.assertRaises(ValueError):
                read(path, [0], True, False)
            values[1] = np.nan
            for data in [valid[:-1], valid * 2, header + values.tobytes(),
                         valid.replace(b" f ", b" i "), valid.replace(b"0 logits", b"1 logits")]:
                path.write_bytes(data)
                with self.assertRaises(ValueError):
                    read(path, [0], True, False, logits_only=True)

    def test_selection(self):
        for n in [1, 3, 4, 2051]:
            validate_selection(np.arange(n), n)
        for n in [2052, 2055]:
            ids = np.arange(4, n)
            validate_selection(ids, n)
            split = ids.copy()
            split[:2] -= 4  # correct remainders but spans two blocks
            for invalid in [ids[:-1], ids[::-1], ids + 1, ids - 1, split]:
                with self.assertRaises(ValueError):
                    validate_selection(invalid, n)

    def test_index_relu_before_sum(self):
        query = np.zeros(512, dtype="<f4")
        query[0], query[128] = 1., -2.
        keys = np.ones(128, dtype="<f4")
        scores = np.array([1 / math.sqrt(128)], dtype="<f4")
        selected = np.arange(4, dtype="<i4")
        trace = {(3, name, layer, 0): data for layer in range(3, 40, 4) for name, data in
                 zip(["indexer_q", "indexer_k", "indexer_score", "selected"], [query, keys, scores, selected])}
        with tempfile.TemporaryDirectory() as base:
            path = Path(base) / "index.bin"
            self.assertLess(index_fixture(trace, [3], path), 1e-6)
            scores[0] = 0.
            with self.assertRaises(ValueError):
                index_fixture(trace, [3], path)


if __name__ == "__main__":
    unittest.main()
