import unittest
from unittest.mock import patch

from profile_costs import phase_costs, prompt_totals


class ProfileCosts(unittest.TestCase):
    def setUp(self):
        self.event = dict(calls=1, bytes=48, host_us=13, submit_us=0, sync_us=0)
        self.kernel = dict(launches=1, submit_us=2, sync_us=7)
        self.group = dict(self.kernel, kernels={"mmq_q8": self.kernel})
        self.layer = {"stream.stage": dict(self.event), "stream.wait_ready": self.event,
                      "project": dict(self.kernel)}
        self.ring = dict(samples=1, uploaded_bytes=48, ring_bytes=128,
                         peak_held_bytes=48, peak_pending_copy_bytes=32)
        self.phase = dict(tokens=4, kernel_costs={"quantized_matmul": self.group},
                          operators={"1": self.layer}, staging=self.ring)

    def test_host_wait_does_not_count_as_kernel_time(self):
        report = phase_costs(self.phase, 128)
        self.assertEqual(report["kernel_costs"]["quantized_matmul"]["sync_us"], 7)
        self.assertEqual(report["staging"]["wait_ready_host_us"], 13)
        self.assertEqual(report["kernel_costs"]["quantized_matmul"]["operations"],
                         [dict(kernel="mmq_q8", launches=1, total_us=9, mean_us=9)])

    def test_tile_scratch_is_reused(self):
        tile = dict(packs=1, consumers=2, input_elements=4096, input_bytes=16384,
                    packed_bytes=4608, max_scratch_bytes=66 * 64 * 36)
        totals = {k: v if k == "max_scratch_bytes" else 2 * v for k, v in tile.items()}
        tile.update(rows=2, saved_packs=1, saved_input_bytes=16384, saved_packed_bytes=4608)
        phase = dict(tokens=4, q8_prompt=totals, q8_tiles=[tile, tile])
        self.assertEqual(prompt_totals(phase)["saved_packs"], 2)
        totals["max_scratch_bytes"] *= 2
        with self.assertRaises(ValueError):
            prompt_totals(phase)

    def test_bad_totals_and_missing_wait_fail(self):
        for obj, key, value in [(self.kernel, "sync_us", 5), (self.layer["project"], "sync_us", 20),
                                (self.ring, "peak_pending_copy_bytes", 49), (self.ring, "ring_bytes", 129),
                                (self.group, "launches", 2), (self.event, "bytes", 50),
                                (self.event, "host_us", float("nan"))]:
            with self.subTest(key=key), patch.dict(obj, {key: value}), self.assertRaises(ValueError):
                phase_costs(self.phase, 128)
        self.layer.pop("stream.wait_ready")
        with self.assertRaises(ValueError):
            phase_costs(self.phase, 128)
