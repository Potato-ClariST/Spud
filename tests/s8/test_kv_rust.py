import math
import unittest
from kv_rust import NAMES, checked, score


def fixture():
    return [dict(name=name, tokens=257, generated=[], nll=(i+1)*256, prefill_nll=256, ttft=0, seconds=1,
                 ctx=262144, gpu_experts=3270, prefill_tile=4096, cpu_activations="q8-k",
                 mapped_decode=True, promoted=1, gpu_bytes=11 << 30,
                 kernels=dict(kv_v="q4", rdna4=True, packed_kv=True, stream_experts=True, fp32_scan=False))
            for i, name in enumerate(NAMES)]


class RustPanel(unittest.TestCase):
    def test_grouped_scoring_checks_both_switches(self):
        rows = fixture()
        for r in rows:
            r["kernels"].update(kv_v="q8", gpu_prompt_groups=True)
        self.assertAlmostEqual(score("q8-groups", rows)["prefill_nll"]["aggregate"], math.e)
        for other in ("q8", "q8-groups-serial", "q8-softmax"):
            with self.assertRaises(ValueError):
                score(other, rows)
        for logged in ([False] * 4, [True, False, False, False]):
            for r, q8 in zip(rows, logged, strict=True):
                r["kernels"]["q8_prompt"] = q8
            with self.assertRaisesRegex(ValueError, "unexpected runtime"):
                score("q8-groups", rows)
        for r in rows:
            r["kernels"].update(gpu_prompt_softmax=True, q8_prompt=True)
        self.assertAlmostEqual(score("q8-softmax", rows)["nll"]["aggregate"], math.exp(2.5))

    def test_pool_log_losses_before_exponentiating(self):
        result = score("q4", fixture())
        self.assertAlmostEqual(result["nll"]["aggregate"], math.exp(2.5))
        self.assertAlmostEqual(result["prefill_nll"]["aggregate"], math.e)

    def test_detect_mode_and_fixture_drift(self):
        with self.assertRaises(ValueError):
            checked(b"changed")
        with self.assertRaises(ValueError):
            score("nvfp4", fixture())
        with self.assertRaises(ValueError):
            score("q4", fixture()[:-1])
        old = fixture()
        old[0].pop("prefill_nll")
        with self.assertRaisesRegex(ValueError, "rebuild"):
            score("stock", old)
        for change in (dict(gpu_experts=3271), dict(tokens=258), dict(prefill_nll=float("nan"))):
            rows = fixture()
            rows[1].update(change)
            with self.assertRaises(ValueError):
                score("q4", rows)
