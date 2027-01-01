"""Single-threaded CPU checks for route_drift.py. Never start an engine."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import route_drift as d
import numpy as np


def sample(logical=None, mapping=None, first=4, ranks=True):
    if logical is None:
        logical = np.arange(16, dtype="u1").reshape(2, 8)
    if mapping is None:
        mapping = np.arange(256, dtype="u1")
    token = np.arange(len(logical), dtype="<u4")
    pairs = ((token[:, None] << 8) | mapping[logical]).ravel()
    order = np.argsort(pairs & 255, kind="stable")
    rank_indices = np.argsort(order).astype("<u4").reshape(-1, 8)
    return pairs[order], mapping, first, rank_indices if ranks else None


def fixture(**kwargs):
    ids, slots, first, ranks = sample(**kwargs)
    logical, ranked, host, active, _ = d.recover(ids, slots, first, ranks)
    x = np.ones((len(logical), 4), dtype="<f4")
    return d.Frame(x, logical, ranked, first, slots, slots >= first, 1, active, host, 16, {})


class TestRoutes(unittest.TestCase):
    def test_residency_changes_do_not_change_logical_set_or_rank(self):
        other = np.arange(256, dtype="u1")
        other[0], other[122] = other[122], other[0]
        left, right = fixture(), fixture(mapping=other)
        row, cols = d.compare(left, right, 1024)
        self.assertEqual(row["changed_slots"], 2)
        self.assertEqual(row["lost_resident"], 1)
        self.assertEqual(row["gained_resident"], 1)
        self.assertEqual(row["host_pairs_a"], 12)
        self.assertEqual(row["host_pairs_delta"], 1)
        self.assertEqual(row["route_host_delta"], 0)
        self.assertEqual(row["placement_host_delta"], 1)
        self.assertEqual(row["placement_active_bytes_delta"], 1024)
        self.assertEqual(row["set_exact"], 1)
        self.assertEqual(row["ordered_exact"], 1)
        self.assertEqual(row["top1_exact"], 1)
        np.testing.assert_array_equal(cols[0], [8, 8])

    def test_order_only_then_replacement(self):
        a = fixture()
        changed = a.ranked.copy()
        changed[0, [0, 1]] = changed[0, [1, 0]]
        b = fixture(logical=changed)
        row, _ = d.compare(a, b, 128)
        self.assertEqual((row["set_exact"], row["ordered_exact"], row["top1_exact"]), (1, .5, .5))
        self.assertEqual(row["first_set_token"], d.NA)
        self.assertEqual(row["first_ordered_token"], 0)
        changed[1, 7] = 194
        row2, cols = d.compare(a, fixture(logical=changed), 128)
        self.assertEqual(row2["first_set_token"], 1)
        self.assertEqual(row2["overlap"], 15/16)
        self.assertEqual(row2["set_exact"], .5)
        np.testing.assert_array_equal(cols[0], [8, 7])
        result = d.total([dict(row, layer=0, prefill_rows=2), dict(row2, layer=1, prefill_rows=2)])
        self.assertEqual(result["set_exact"], .75)
        self.assertEqual(result["first_set_layer"], 1)
        self.assertEqual(result["first_set_token"], 1)
        self.assertEqual(result["first_ordered_layer"], 0)
        self.assertEqual(result["overlap"], 31/32)

    def test_rank_required_for_order(self):
        row, _ = d.compare(fixture(), fixture(ranks=False), 1)
        for k in ("ordered_exact", "same_ordered", "top1_exact", "first_ordered_token"):
            self.assertEqual(row[k], d.NA)

    def test_invalid_pair_or_order(self):
        ids, slots, first, rank = sample()
        for broken in (rank[:, ::-1]*0, rank[::-1], rank.astype("f4")+.125, rank+1):
            with self.assertRaises(ValueError):
                d.recover(ids, slots, first, broken)
        with self.assertRaises(ValueError):
            d.recover(ids, np.zeros(256, "u1"), first)
        with self.assertRaises(ValueError):
            d.recover(ids | np.uint32(512), slots, first)
        ids[1] = ids[0]
        with self.assertRaises(ValueError):
            d.recover(ids, slots, first)

    def test_large_token_fanout_65536(self):
        # Full 8K workload has exactly 2**16 routes per layer.
        route = np.tile(np.arange(8, dtype="u1"), (8192, 1))
        ids, slots, first, ranks = sample(route, first=1)
        logical, ordered, host, _, _ = d.recover(ids, slots, first, ranks)
        np.testing.assert_array_equal(logical, route)
        np.testing.assert_array_equal(ordered, route)
        self.assertEqual(int(host.sum()), 8192*7)

    def test_activation_metrics(self):
        a = np.array([[0, 0], [3, 4]], dtype="<f4")
        b = np.array([[0, 0], [0, 4]], dtype="<f4")
        row, same = d.activation(a, b)
        self.assertEqual(row["x_maxabs"], 3)
        self.assertAlmostEqual(row["x_rel_l2"], .6)
        self.assertAlmostEqual(row["x_cosine"], .8)
        self.assertEqual(row["x_first_token"], 1)
        np.testing.assert_array_equal(same, [True, False])
        b[0] = [np.inf, np.nan]
        row, _ = d.activation(a, b)
        self.assertEqual((row["x_inf_b"], row["x_nan_b"]), (1, 1))
        for k in ("x_maxabs", "x_rel_l2", "x_cosine"):
            self.assertEqual(row[k], d.NA)

    def test_identity_exception_only_for_executable(self):
        a = dict(exe_sha256="old", profile_sha256="x")
        b = dict(exe_sha256="new", profile_sha256="x")
        with self.assertRaises(ValueError):
            d.check_identity(a, b, False)
        d.check_identity(a, b, True)
        with self.assertRaises(ValueError):
            d.check_identity(a, dict(b, profile_sha256="y"), True)

    def test_capture_with_and_without_mix(self):
        with TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder:
            path = Path(folder)/"prefill-2-0.bin"
            ids, slots, first, ranks = sample()
            def tiles(count):
                # Permuting tiles must not permute tokens or ranks.
                return np.asarray([(i, i, 1) for i in reversed(range(count))], dtype="<u4")
            path.write_bytes(b"".join([bytes(2*2048*4), ids.tobytes(), tiles(4).tobytes(),
                                       bytes(256), tiles(12).tobytes(), slots.tobytes()]))
            path.with_suffix(".txt").write_text(f"2 0 {first} 4 4\n4 12 12 {list(range(12))}\n")
            old = d.frame(path.parent, 2, 0)
            self.assertIsNone(old.ranked)
            weights = np.full_like(ranks, .125, dtype="<f4")
            mix = np.concatenate((weights, ranks.astype("<f4")), axis=1)
            mix.tofile(path.with_suffix(".mix"))
            new = d.frame(path.parent, 2, 0)
            np.testing.assert_array_equal(new.ranked, np.arange(16).reshape(2, 8))
            self.assertEqual(new.hashes["rank_source"], "mix")
            self.assertEqual(new.tiles, 16)
            del old, new  # Release the read-only memory maps before changing the file on Windows.
            with path.open("ab") as f:
                f.write(b"x")
            with self.assertRaises(ValueError):
                d.frame(path.parent, 2, 0)


if __name__ == "__main__":
    unittest.main()
