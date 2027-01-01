"""CPU-only dispatch, addressing and oracle tests; never load a HIP runtime."""
from dataclasses import replace
from unittest.mock import patch
import unittest

import numpy as np

from bench_split import CONTROL, MERGE, bench, launchers
from cases import Case, EMPTY, FAULTS, cases, inputs, ops, oracle
from shared.guarded.stage import SOURCE, guarded


class SplitTests(unittest.TestCase):
    def test_every_tail(self):
        for count in [1, 15, 16, 17, 145, 2023, 2048]:
            for n in range(1, 65):
                for verify in (True, False):
                    case = Case(8192, n, listed=count, verify=verify)
                    seen = []
                    for part in range(case.splits):
                        first, stride = part*16, 16*case.splits
                        span = 16*((count-first+stride-1)//stride)
                        mapped = [first+(i & ~15)*case.splits+(i & 15) for i in range(span)]
                        actual = [i for i in mapped if i < count]
                        self.assertEqual(case.assigned(part), actual)
                        self.assertTrue(actual)
                        self.assertLess(len(mapped)-len(actual), 16)
                        seen.extend(actual)
                    self.assertEqual(sorted(seen), list(range(count)))
        self.assertEqual(Case(0, 64).grid, (2, 64))
        self.assertEqual(Case(0, 42).grid, (3, 42))
        self.assertEqual(Case(0, 5, verify=True).grid, (128, 5))
        self.assertEqual(Case(0, 5).grid, (25, 5))

    def test_outer_pending_and_mask(self):
        for case in (Case(0, 64, probe="mask"), Case(8192, 17, 8128, 2023, probe="mask"),
                     Case(2048, 7, 128, kv=2, probe="mask")):
            _, live, pending, ids = inputs(case, 120104)
            if case.offset:
                self.assertTrue(np.any((ids != EMPTY) & (ids >= case.first+case.rows)))
            self.assertEqual(pending.shape[0], case.offset + case.rows)
            # Independent oracle data from actual stored Q8 bytes. Use the
            # original logical order to aggregate each partial, even if empty.
            history = np.concatenate((live[:case.start],pending))
            v = history[:, 1, 0, 0]
            values = v[:, :2].copy().view("<f2").flatten() * v[:, 2].view("i1")
            data = np.zeros((case.rows, case.heads, case.splits, case.d+2), dtype="<f4")
            for part in range(case.splits):
                slot = np.arange(case.listed)//16 % case.splits == part
                selected = ids[:, slot]
                keep = selected != EMPTY
                live_ids = np.where(keep, selected, 0)
                count = keep.sum(axis=1)
                total = (keep * values[live_ids]).sum(axis=1, dtype="<f4")
                data[:, :, part, 0] = np.where(count == 0, -3.e38, 0)[:, None]
                data[:, :, part, 1] = count[:, None]
                data[:, :, part, 2:] = total[:, None, None]
            oracle(case, data, ids)
            summary = data.sum(axis=2, dtype="<f8")
            merged = (summary[..., 2:]/summary[..., 1:2]).astype("<f4")
            oracle(replace(case,stage="merged"), merged, ids)
            data[0, 0, -1, 1] += 1
            with self.assertRaises(ValueError):
                oracle(case, data, ids)

    def test_poison_classification(self):
        for fault in FAULTS:
            case = Case(2048, 17, listed=256, probe=fault)
            _, live, _, ids = inputs(case, 120104)
            with np.errstate(invalid="ignore", over="ignore"):
                v = live[0, 1, 0, 0]
                value = v[:2].view("<f2") * v[2:].view("i1")
                if ids[0, 0] == EMPTY:
                    value *= 0
            data = np.zeros((case.rows, case.heads, case.splits, case.d+2), dtype="<f4")
            data[:, :, 0, 2:34] = value
            oracle(case, data, ids)
            oracle(replace(case,stage="merged"), data[:, :, 0, 2:], ids)
            data[0, 0, 0, 40] = np.nan
            with self.assertRaises(ValueError):
                oracle(case, data, ids)

    def test_dispatch(self):
        # Keep RoutedDevice's real signature validation and stub just the FFI.
        candidate = "gqa_split_k4v4"
        gpu = object.__new__(bench.RoutedDevice)
        gpu.module, gpu.merge = bench.P(101), bench.P(102)
        gpu.buf = lambda size: bench.P(104)
        external, output = bench.P(103), bench.P(105)
        arrays = [bench.P(i+1) for i in range(4)]
        gpu.abi = {k:[bench.PTR]*5+[bench.VAL]*7 for k in (CONTROL, candidate)}
        gpu.abi[MERGE] = [bench.PTR]*3+[bench.VAL]*7
        rows = dict(control=dict(kernel=CONTROL), trial=dict(kernel=candidate))
        calls = []

        def capture(gpu, name, grid, threads, *args):
            module = gpu.module.value
            def run():
                calls.append((module, name, grid, threads, args))
            run.name, run.blocks_per_cu = name, 1
            return run

        with patch.object(ops.Device, "kernel", capture):
            for group in cases():
                for case in group:
                    arms = launchers(gpu, rows, external, case, arrays, output)
                    self.assertEqual(gpu.module.value, 101)
                    for label in arms:
                        calls.clear()
                        arms[label]()
                        module, name, grid, threads, args = calls[0]
                        self.assertEqual(module, 103 if label == "control" else 101)
                        self.assertEqual((name, grid, threads), (rows[label]["kernel"], case.grid, 32))
                        self.assertEqual(args[5:11], (case.first, case.listed, case.splits,
                                                      case.rows, case.heads, case.kv))
                        self.assertEqual(args[4].value, 104 if case.merged else output.value)
                        self.assertEqual(len(calls), 2 if case.merged else 1)
                        if case.merged:
                            m, op, dim, block, argv = calls[1]
                            self.assertEqual((m,op,dim,block), (102,MERGE,(case.rows*case.heads,1),256))
                            self.assertIsNone(argv[1].value)
                            self.assertEqual(argv[0].value, args[4].value)
                            self.assertEqual(argv[2:], (output,case.splits,256,258,2,0,0,0))

    def test_guard_staging(self):
        gqa, ops_header = guarded(*[(SOURCE / name).read_text(encoding="utf8")
                                    for name in ("gqa.hpp","ops.hpp")])
        self.assertEqual(gqa.count("H vt=safe_transpose("), 1)
        self.assertIn("struct Transformer", ops_header)
        self.assertNotIn(" H safe_transpose(", ops_header)


if __name__ == "__main__":
    unittest.main()
