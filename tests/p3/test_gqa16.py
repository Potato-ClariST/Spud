"""Exercise a speculative ring against the independent immutable-prefix oracle."""
import math
import unittest

from gqa16 import WINDOW, attend, fixture


class Cache:
    def __init__(self, window):
        self.window = window
        self.length = 0
        self.slots = {}

    def slot(self, p):
        return p % self.window if self.window else p

    def append(self, batch, probes=(), check=None, accept=None):
        """Stress early writes. Save displaced rows until every reader finishes."""
        start = self.length
        undo, displaced = [], {}
        keep = 0
        try:
            for p, row in enumerate(batch, start):
                slot = self.slot(p)
                old = self.slots.get(slot)
                undo.append((slot, old))
                if old and old[0] < start:
                    displaced[old[0]] = old[1]
                self.slots[slot] = (p, row)

            for p in probes:
                if not start <= p < start + len(batch):
                    continue
                lo = max(0, p - self.window + 1) if self.window else 0
                visible = [displaced[j] if j in displaced else self.slots[self.slot(j)][1]
                           for j in range(lo, start)]
                # The ring may already contain a later row of this same batch.
                visible.extend(batch[max(0, lo - start):p - start + 1])
                check(p, visible)
            keep = len(batch) if accept is None else accept
        finally:
            # Undo in reverse when a long batch writes the same slot twice.
            for slot, old in reversed(undo[keep:]):
                if old is None:
                    del self.slots[slot]
                else:
                    self.slots[slot] = old
            self.length = start + keep


class Gqa16(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = fixture()
        cls.rows = data["kv"]
        cls.probes = {probe["position"]: probe for probe in data["probes"]}

    def test_scalar_oracle(self):
        # Cross-check the compressed oracle using one probability per token.
        for p in (0, 2048, 4097):
            probe = self.probes[p]
            for window, name in ((None, "global_output"), (WINDOW, "local_output")):
                left = max(0, p + 1 - window) if window else 0
                for h in (0, 15, 16, 31):
                    q = probe["query"][h]
                    pairs = [row[h // 16] for row in self.rows[left:p + 1]]
                    weights = [math.exp(sum(a * b for a, b in zip(q, key)) / math.sqrt(128))
                               for key, _ in pairs]
                    denom = math.fsum(weights)
                    for i, actual in enumerate(probe[name][h]):
                        expected = math.fsum(w * v[i] for w, (_, v) in zip(weights, pairs)) / denom
                        self.assertAlmostEqual(actual, expected, places=12)

    def test_prefill_chunks_and_decode(self):
        size = len(self.rows)
        for window, name in ((None, "global_output"), (WINDOW, "local_output")):
            for ends, tile in (([size], 16), ([2047, 2050, 4095, size], 8), (range(1, size + 1), 16)):
                cache, seen = Cache(window), []

                def check(p, visible):
                    probe = self.probes[p]
                    self.assertEqual(len(visible), min(p + 1, window or p + 1))
                    self.assertEqual(attend(visible, probe["query"], tile), probe[name], (name, p))
                    seen.append(p)

                for end in ends:
                    cache.append(self.rows[cache.length:end], self.probes, check)
                    self.assertEqual(len(cache.slots), min(end, window or end))
                self.assertEqual(seen, list(self.probes))

    def test_cancel_reject_and_replay(self):
        class Cancelled(Exception):
            pass

        for window in (None, WINDOW):
            for start in (2047, 4095):
                cache = Cache(window)
                cache.append(self.rows[:start])
                original = cache.slots.copy()
                # Keep the first token correct but poison the speculative tail.
                proposal = self.rows[start:start + 1] + self.rows[start + 1:][::-1]

                def cancel(p, visible):
                    if window:
                        self.assertNotEqual(cache.slots, original)
                        self.assertEqual(visible, list(self.rows[p - WINDOW + 1:p + 1]))
                    raise Cancelled

                with self.assertRaises(Cancelled):
                    cache.append(proposal, [start], cancel)
                self.assertEqual((cache.length, cache.slots), (start, original))
                cache.append(proposal, accept=0)
                self.assertEqual((cache.length, cache.slots), (start, original))
                cache.append(proposal, accept=1)
                clean = Cache(window)
                clean.append(self.rows[:start + 1])
                self.assertEqual((cache.length, cache.slots), (clean.length, clean.slots))
                resumed = {}

                def resume(p, rows):
                    resumed[p] = attend(rows, self.probes[p]["query"])

                cache.append(self.rows[start + 1:], self.probes, resume)
                clean.append(self.rows[start + 1:])
                self.assertEqual((cache.length, cache.slots), (clean.length, clean.slots))
                name = "local_output" if window else "global_output"
                self.assertEqual(resumed, {p: row[name] for p, row in self.probes.items() if p > start})


if __name__ == "__main__":
    unittest.main()
