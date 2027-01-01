"""CPU-only geometry, reference dispatch and prefetch checks."""
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("projection_replay", Path(__file__).with_name("bench.py"))
projection = importlib.util.module_from_spec(spec)
spec.loader.exec_module(projection)


class ProjectionTest(unittest.TestCase):
    def test_controls(self):
        path = Path("probe.co")

        def picked(fmt, k, t):
            op = projection.plan(path, path, fmt, k, t, ["stream"])["fp"]
            return op.kernel, op.tile

        for t in (1, 128, 256, 257, 473, 512, 513, 768, 1024, 8192):
            self.assertEqual(picked("Q5_K", 2048, t), ("q5x_lap", (64, 512, 256)))
            for k in (512, 768, 2048, 3072, 4096):
                if 0 < t % 512 <= 256:
                    want = ("p16_q8_4", (64, 256, 128))
                elif not t % 512 and k >= 1024:
                    want = ("p16_q8_full", (64, 512, 256))
                else:
                    want = ("p16_q8", (64, 512, 256))
                self.assertEqual(picked("Q8_0", k, t), want)
        with self.assertRaises(ValueError):
            picked("IQ3_S", 2048, 128)

    def test_packed_windows(self):
        counts = list(range(1, 130)) + [
            160, 192, 224, 255, 256, 257, 473, 511, 512, 513, 544, 640, 768,
            769, 1025, 1308, 1544, 1606, 2051, 2060, 4096, 8191, 8192,
        ]
        for name, (_, pitch, threads) in projection.TILES.items():
            for count in counts:
                result = []
                for group in range(0, count, pitch):
                    width = 256 if name == "edge" and count-group <= 256 else pitch
                    span = width // (threads // 32)
                    for wave in range(threads // 32):
                        own = group + wave * span
                        if own >= count:
                            continue
                        start = max(0, min(own, count-span))
                        # Every packed token has two H8 lanes. Check the last
                        # H8 read as well as the first at a K16 boundary.
                        for t in range(span//16):
                            for c in range(16):
                                tok = start + 16*t + c if count >= span else min(16*t+c, count-1)
                                self.assertGreaterEqual(tok*16, 0)
                                self.assertLess(tok*16 + 8 + 7, count*16)
                        for slot in range(own-start, min(count, span)):
                            token = start + slot
                            self.assertTrue(own <= token < min(count, own+span))
                            result.append(token)
                self.assertEqual(result, list(range(count)), (name, count))

    def test_segments(self):
        for cols in (256, 512, 768, 2048, 3072, 4096):
            for segment in (128, 256):
                for ahead in (1, 2):
                    steps = segment//16
                    banks = [None]*(256//segment)
                    if len(banks) == 2:
                        banks[0] = 0
                    columns = []
                    for j in range(0, cols, segment):
                        current = (j//segment) % len(banks)
                        if len(banks) == 1:
                            banks[current] = j
                        self.assertEqual(banks[current], j)
                        queue = list(range(ahead))
                        for k in range(steps):
                            self.assertEqual(queue[k % ahead], k)
                            first = banks[current] + queue[k % ahead]*16
                            columns.extend(range(first, first+16))
                            if k+ahead < steps:
                                queue[k % ahead] = k+ahead
                        if len(banks) == 2 and j+segment < cols:
                            banks[1-current] = j+segment
                    self.assertEqual(columns, list(range(cols)))

    def test_storage(self):
        for key, (model, role, fmt, k, rows) in projection.CASES.items():
            tensor = role.format(layer=10)
            size = projection.storage(fmt, k, rows)
            asset = dict(size=size+128, data_start=128, tensors={tensor: (fmt, [k, rows], 0)})
            self.assertEqual(projection.matrix(asset, key, 10)["model"], model)
            asset["size"] -= 1
            with self.assertRaises(ValueError):
                projection.matrix(asset, key, 10)


if __name__ == "__main__":
    unittest.main()
