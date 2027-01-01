"""No HIP, no inference, no benchmark output. Run with python -B test_guarded.py."""

import unittest

import numpy as np

import regression as trial
import stage


class Guarded(unittest.TestCase):
    def test_scoped_change(self):
        a, b = [(stage.SOURCE / n).read_text(encoding="utf8") for n in ("gqa.hpp", "ops.hpp")]
        guarded, ops = stage.guarded(a, b)
        self.assertEqual(guarded.count(" H safe_transpose("), 1)
        self.assertIn("safe_transpose(v[j][i],identity,ordinary)", guarded)
        self.assertIn("safe_transpose(b[i],identity,ordinary)", ops)
        self.assertIn("Q8::Fragment a=ready[g%V], b=ready[g%V+1];", guarded)
        with self.assertRaises(ValueError):
            stage.guarded(a.replace("H v[2][2]", "H replaced[2][2]"), b)

    def test_dense_shuffle_permutation(self):
        # One bitwise-distinct word per lane and element. Inputs are indexed
        # by position, outputs by channel. Every value must survive exactly.
        matrix = np.arange(256, dtype="<u2").reshape(16, 16) + 0x7c00
        wave = np.vstack((matrix[:, :8], matrix[:, 8:])).copy().view("<u4")
        for lane in range(32):
            c, hi = lane % 16, lane // 16
            peer = 16 * (c // 8) + 8 * hi
            for i in range(8):
                got = (int(wave[peer+i, (c & 7) // 2]) >> (16 * (c & 1))) & 0xffff
                self.assertEqual(got, matrix[8*hi+i, c])

    def test_live_pending_and_masked(self):
        probes, _ = trial.cases(["list256"], 512)
        for case in probes:
            if case.probe not in trial.SAMPLES:
                continue
            with self.subTest(probe=case.probe):
                q, live, pending, ids = trial.inputs(case, 120104)
                self.assertEqual(q.max(), 0)
                self.assertTrue(np.all(ids == ids[0]))
                valid = ids[0] != 0xffffffff
                source = np.concatenate((live, pending))[np.where(valid, ids[0], 0), 1, 0]
                codes = source[..., 2:].view("i1")
                scales = source[..., :2].view("<f2")
                # IEEE arithmetic emulation only. Hardware behavior is tested
                # against the actual P3 binary by regression.py.
                with np.errstate(over="ignore", invalid="ignore"):
                    x = (codes.astype("<f4") * scales).astype("<f2").astype("<f4")
                    x = x.reshape(case.listed, case.d)
                    ident = np.eye(16, dtype="<f4")
                    via_wmma = (x.reshape(-1, 16, 16) @ ident).reshape(x.shape)
                    def partial(values):
                        y = np.zeros((1, 1, case.d + 2), dtype="<f4")
                        y[..., 1] = valid.sum()
                        y[..., 2:] = (values * valid[:, None]).sum(axis=0)
                        return y
                    direct = partial(x)
                    contaminated = partial(via_wmma)
                trial.oracle(case, direct, ids)
                row = trial.compare(contaminated, direct)
                self.assertEqual(row["finite_diff"], 0)
                self.assertEqual(row["class_diff"], 15 if case.probe.startswith("overflow") else 0)
                if not row["ok"]:
                    with self.assertRaises(ValueError):
                        trial.oracle(case, contaminated, ids)

    def test_poison(self):
        case = trial.ops.Case("list256", 2048, 128, listed=256, probe="poison")
        _, live, _, ids = trial.inputs(case, 120104)
        self.assertTrue(np.isinf(live[0, 1, 0, 0, :2].view("<f2")[0]))
        self.assertTrue(np.all(ids[:, 0] == 0))
        y = np.zeros((1, 16, 258), dtype="<f4")
        y[..., 2:34] = np.nan
        trial.oracle(case, y, ids)
        y[..., 34] = np.nan
        with self.assertRaises(ValueError):
            trial.oracle(case, y, ids)


if __name__ == "__main__":
    unittest.main()
