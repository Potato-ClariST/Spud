"""Qwen4 fixture-specific checks for shared prompt operand accounting."""
import unittest

import long_replay as replay


def sample(rows, tiles, largest, prompt, cached=0, **extra):
    return dict(prompt=prompt, cached=cached, prefill_tile=128, **extra, q8_prompt=dict(
        sharing_enabled=True, packs=tiles * 50, consumers=tiles * 110, saved_packs=tiles * 60,
        input_elements=rows * 50 * 2048, input_bytes=rows * 50 * 2048 * 4,
        packed_bytes=rows * 50 * 64 * 36, saved_input_bytes=rows * 60 * 2048 * 4,
        saved_packed_bytes=rows * 60 * 64 * 36, pack_host_us=tiles * 10.0,
        max_scratch_bytes=(largest + 64) * 64 * 36 if tiles else 0))


class LongReplayTests(unittest.TestCase):
    def test_only_multirow_prefill_tiles_count(self):
        for row in [sample(128, 1, 128, 129), sample(128, 1, 128, 130),
                    sample(130, 2, 128, 131), sample(17, 1, 17, 18),
                    sample(0, 0, 0, 131, 130)]:
            replay.verify_packing(row)

    def test_fp16_tiles_leave_only_short_tails_to_the_q8_packs(self):
        for row in [sample(0, 0, 0, 129, prompt_kernels="fp16"), sample(0, 0, 0, 130, prompt_kernels="fp16"),
                    sample(127, 1, 127, 256, prompt_kernels="fp16"), sample(17, 1, 17, 18, prompt_kernels="fp16"),
                    sample(128, 1, 128, 129, prompt_kernels="q8")]:
            replay.verify_packing(row)
        for row in [sample(128, 1, 128, 129, prompt_kernels="fp16"), sample(0, 0, 0, 129, prompt_kernels="q8"),
                    sample(0, 0, 0, 129), sample(0, 0, 0, 256, prompt_kernels="fp16"),
                    sample(128, 1, 128, 129, prompt_kernels="fp32")]:
            with self.assertRaises(ValueError):
                replay.verify_packing(row)

    def test_consistent_byte_totals_can_still_hide_missing_packs(self):
        for row in [sample(127, 1, 127, 129), sample(0, 0, 0, 131),
                    sample(128, 1, 128, 131), sample(17, 1, 18, 18),
                    sample(128, 1, 128, 129, 128)]:
            with self.assertRaises(ValueError):
                replay.verify_packing(row)


if __name__ == "__main__":
    unittest.main()
