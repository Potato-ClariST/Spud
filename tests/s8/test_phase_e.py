"""Offline checks for the paired quality reports."""
import json
import math
from pathlib import Path
import tempfile
import unittest

import retrieval_controls as retrieval
import rust_controls as rust
from phase_e_verify import require_passed


class Verification(unittest.TestCase):
    def test_one_mode_must_pass_both_panels_and_retrieval(self):
        result = dict(retrieval=dict(stock=dict(correct=True), spud=dict(correct=True),
                                     identical_ids=True, generated=[7] * 32, mode="wmma"),
                      layer_23=dict(spud=dict(changed_expert_sets=0, residual_max=0.0005)),
                      rust=dict(groups={name: dict(stock=dict(ppl=3.5), wmma=dict(ppl=3.49),
                                                   serial=dict(ppl=3.4))
                                        for name in ("original", "combined")}))
        require_passed(result)
        result["extra"] = dict(single_token=dict(spud=dict(aggregate=3.3), stock=dict(aggregate=3.4)),
                               expressions={name: dict(correct=True) for name in ("early", "late", "mid256")})
        require_passed(result)
        for row, key, value in [
            (result["extra"]["single_token"]["spud"], "aggregate", 3.5),
            (result["extra"]["expressions"]["mid256"], "correct", False),
            (result["retrieval"], "generated", [7, 248044]),
            (result["layer_23"]["spud"], "changed_expert_sets", 1),
            (result["layer_23"]["spud"], "residual_max", 0.01),
            (result["retrieval"], "identical_ids", False),
            (result["retrieval"]["spud"], "correct", False),
            (result["rust"]["groups"]["original"]["wmma"], "ppl", 3.51),
            (result["rust"]["groups"]["combined"]["wmma"], "ppl", 3.51),
        ]:
            original = row[key]
            row[key] = value
            with self.assertRaises(ValueError):
                require_passed(result)
            row[key] = original


class Retrieval(unittest.TestCase):
    def test_complete_trace_required(self):
        n = 131072
        queries = [dict(layer=l, pos=p, ranks=[5, 1, 2, 3, 4],
                        score_rel_l2=1e-7, fp64_same_pools=True)
                   for l in range(3, 40, 4) for p in range(n-23, n)]
        row = dict(case="mid128", mode="baseline", tokens=n, rule=n//2, blocks=5,
                   generated=[7896], top=7896, units_minus_rate=0.2, delta_logits=0,
                   last_row_layer_drift=[0] * 40, queries=queries)

        def grade():
            return retrieval.summary(row, "mid128", "baseline", lambda _: "units * 23 + 18")

        result = grade()
        self.assertEqual(result["pre_edit_rows_with_all_blocks"], 230)
        self.assertFalse(result["correct"])  # A leading 'units' is insufficient.
        row["last_row_layer_drift"][3] = 1e-9
        with self.assertRaises(ValueError):
            grade()
        row["last_row_layer_drift"][3] = 0
        queries[-1]["ranks"][0] = 512
        self.assertEqual(grade()["worst_final_rank"], 512)
        queries.pop()
        with self.assertRaises(ValueError):
            grade()


class Rust(unittest.TestCase):
    def test_loss_attribution_and_rejections(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            (folder / "rust.txt").write_bytes(rust.frozen())
            common = dict(tokens=257, ctx=262144, kv_k="q8", kv_v="q8",
                          gpu_experts=3270, tile=4096)
            stock = [dict(common, name=n, rows=[[1, 7]] * 256, prefill_nll=256)
                     for n in rust.PANEL]
            hip = [dict(r, mode=m, rows=[[3, 7], [0, 8]] + r["rows"][2:], prefill_nll=257)
                   for r in stock for m in rust.MODES]

            def run():
                for stem, rows in [("stock", stock), ("spud", hip)]:
                    (folder / (stem + "-rust.jsonl")).write_text("\n".join(map(json.dumps, rows)))
                return rust.report(folder)["groups"]["combined"]["wmma"]

            result = run()
            self.assertEqual(result["same_top1_delta_nll"], 32)
            self.assertEqual(result["changed_top1_delta_nll"], -16)
            self.assertAlmostEqual(result["relative_pct"], 100 * math.expm1(1/256))
            for key, value in [("ctx", 65536), ("kv_v", "q4"), ("prefill_nll", 256),
                               ("rows", [[float("nan"), 4]] * 256)]:
                original = hip[0][key]
                hip[0][key] = value
                with self.assertRaises(ValueError):
                    run()
                hip[0][key] = original
            hip.pop()
            with self.assertRaises(ValueError):
                run()


if __name__ == "__main__":
    unittest.main()
