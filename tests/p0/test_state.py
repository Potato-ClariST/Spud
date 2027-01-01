"""Small synthetic snapshots exercise the offline verifier with no model."""
import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import state


class ReplayState(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        h = hashlib.sha256(b"row").hexdigest()
        self.record = dict(schema=1, fixture="rdna4_restore_across_sparse_boundary",
                           prefix_tokens=2049, decode_tokens=4, config={"kv_v": "q8"},
                           prefix_ids_sha256=h, input_ids_sha256=h, predicted_ids_sha256=h,
                           first_decode_layer_residuals_sha256=[h] * 40,
                           state_sha256=dict.fromkeys(state.STATE, h))
        for name, _ in state.digests(self.record):
            (self.folder / (name + ".bin")).write_bytes(b"row")
        (self.folder / "manifest.json").write_text(json.dumps(self.record), encoding="utf8")

    def test_corrupt_local_data(self):
        self.assertEqual(state.verify(self.folder, self.record), self.record)
        (self.folder / "logits.bin").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "logits"):
            state.verify(self.folder, self.record)

    def test_changed_baseline(self):
        new = copy.deepcopy(self.record)
        new["config"]["kv_v"] = "q4"
        new["first_decode_layer_residuals_sha256"][23] = "0" * 64
        new["state_sha256"]["active_kv"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "config, layer_23, active_kv"):
            state.verify(self.folder, new)
        del new["state_sha256"]["active_kv"]
        with self.assertRaisesRegex(ValueError, "incomplete"):
            state.verify(self.folder, new)
