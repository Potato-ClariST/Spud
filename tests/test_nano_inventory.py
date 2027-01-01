"""Offline checks for the Nano comparison. No model or server required."""
import contextlib
import copy
import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from nemochonk import compare_engines as pair
from nemochonk import inventory as bench


def row():
    return dict(request_sha256="request", channels_sha256="text", usage={}, finish="stop",
                worker=dict(tokens_sha256="0" * 64))


class InventoryTests(unittest.TestCase):
    def test_paired_decode_uses_intervals_and_separates_host_overhead(self):
        m = pair.metrics([7, 8], 4, 0.25, 0.3, [1., 1.05, 1.10, 1.25], 1.50, "tokens")
        self.assertEqual(m["prefill_tps"], 8)
        self.assertEqual(m["engine_decode_tps"], 10)
        self.assertEqual(m["client_decode_tps"], 12)
        self.assertEqual(m["early_steps"], 3)
        self.assertAlmostEqual(m["max_step_ms"], 150)
        self.assertAlmostEqual(m["p95_step_ms"], 150)
        self.assertEqual(pair.digest([1, 256]), hashlib.sha256(bytes([1,0,0,0,0,1,0,0])).hexdigest())

    def test_pair_rejects_dropped_progress_or_bad_clock(self):
        for stamps in [[1, 2], [1, 3, 2], [1, 2, 4], [1, 1, 1]]:
            with self.subTest(stamps=stamps), self.assertRaises(ValueError):
                pair.metrics([7], 3, 1, 1, stamps, 3, "tokens")

    def test_rejects_different_warmup_or_task(self):
        plain = {"warm": row(), "inventory": row()}
        bench.check_pair(plain, copy.deepcopy(plain))
        for which in plain:
            for field in ["request_sha256", "channels_sha256", "usage", "finish", "tokens_sha256"]:
                draft = copy.deepcopy(plain)
                item = draft[which]["worker"] if field == "tokens_sha256" else draft[which]
                item[field] = "1" * 64
                with self.subTest(which=which, field=field), self.assertRaises(ValueError):
                    bench.check_pair(plain, draft)

    def test_rejects_changed_placement(self):
        startup = dict(gpu_allocated=2**30, overhead=dict(tile=4096), weights=dict(vram=123), vram_experts=1)
        worker = dict(gpu_allocated=2**30, tile=4096, weights=dict(vram=123))
        bench.placement(startup, worker)
        for change in [dict(tile=8192), dict(gpu_allocated=0), dict(weights=dict(vram=120))]:
            with self.assertRaises(ValueError):
                bench.placement(startup, worker | change)
        over = dict(gpu_allocated=13824 * 2**20 + 1)
        with self.assertRaises(ValueError):
            bench.placement(startup | over, worker | over)

    def test_optional_reference_failure_keeps_iq2_checks_and_blocks_partial_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out, cli = root / "run", root / "spud"
            cli.write_bytes(b"test")
            calls = []

            def measure(args, cli_hash, name, model, depth):
                self.assertEqual(cli_hash, hashlib.sha256(b"test").hexdigest())
                calls.append((name, model, depth))
                if name.startswith("q4"):
                    raise ValueError("reference missing")
                return dict(warm=row(), inventory=row())

            argv = ["inventory.py", "--cli", str(cli), "--models", tmp, "--out", str(out), "--include-q4"]
            with (patch.object(bench, "measure", measure), patch.object(bench, "result", return_value={}),
                  patch.object(bench.sys, "argv", argv), patch.dict(bench.os.environ),
                  contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, "q4-mtp0")):
                bench.main()
            self.assertEqual([name for name, _, _ in calls], ["q4-mtp0", "q4-mtp1", "iq2-mtp0", "iq2-mtp1"])
            self.assertEqual(calls[-2:], [(f"iq2-mtp{n}", root / bench.NANO / bench.IQ2, n) for n in [0, 1]])
            self.assertFalse((out / "inventory.csv").exists())


if __name__ == "__main__":
    unittest.main()
