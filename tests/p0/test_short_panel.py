"""Model-free coverage of frozen input handling and the two Phase E graders."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import short_panel as panel


class ShortPanel(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        data = "".join(f"{key} {limit} 2 1 2\n" for key, limit in panel.chat.LIMITS.items()).encode()
        with patch.object(panel, "CHAT_SHA256", panel.sha(data)), patch.object(
                panel.chat, "prepare", lambda cli, model, folder: (folder / "cases.txt").write_bytes(data)):
            self.prepared = panel.prepare(self.root, None, None)
        self.data = data
        self.short = self.root / "short"
        self.chat = self.root / "stock-chat.jsonl"
        self.rust = self.root / "stock-rust.jsonl"
        ref = dict(ctx=262144, kv_k="q8", kv_v="q8")
        cases = [dict(name=name, tokens=2, generated=[17, 248046]) for name in panel.chat.LIMITS]
        losses = [dict(name=name, tokens=257, generated=[], nll=40, prefill_nll=42, seconds=1, ttft=0)
                  for name in panel.kv_rust.NAMES]
        self.write(self.chat, [dict(row, **ref) for row in cases])
        self.write(self.rust, [dict(ref, name="middle", tokens=32768, generated=[248046]),
                               *[dict(row, **ref) for row in losses]])
        kernels = dict(kv_v="q8", rdna4=True, fp32_scan=False, packed_kv=True, stream_experts=True,
                       gpu_prompt_groups=True)
        self.rows = [dict(row, gpu_experts=3270, prefill_tile=4096, gpu_bytes=128, promoted=2,
                          ctx=262144, cpu_activations="q8-k", kernels=kernels.copy(), mapped_decode=True)
                     for row in cases + losses]

    @staticmethod
    def write(path, rows):
        path.write_bytes(b"".join(json.dumps(r).encode() + b"\n" for r in rows))

    def grade(self):
        self.write(self.short / "q8-k.jsonl", self.rows)
        with patch.object(panel, "CHAT_SHA256", panel.sha(self.data)), patch.object(
                panel.chat, "check_ids") as check, patch.object(
                panel.chat, "decoder", return_value=lambda ids: "private completion"):
            result = panel.report(self.root, None, self.chat, self.rust, self.root)
            check.assert_called_once()
            return result

    def test_combined_scores_and_privacy(self):
        result = self.grade()
        self.assertEqual(result["inputs"], self.prepared)
        self.assertEqual(result["controls"]["stock_rust_sha256"], panel.sha(self.rust.read_bytes()))
        self.assertEqual(result["rust"]["targets"], 1024)
        self.assertEqual(result["rust"]["stock"], result["rust"]["spud"])
        self.assertNotIn("private", json.dumps(result))
        self.assertEqual(result["chat"]["passed"], {"stock": 0, "q8-k": 0})
        self.assertEqual(result["chat"]["cases"]["hk"]["q8-k"]["ids_sha256"],
                         panel.sha(b"\x11\0\0\0" + (248046).to_bytes(4, "little")))
        with self.assertRaisesRegex(ValueError, "results already exist"):
            panel.prepare(self.root, None, None)

    def test_digest_and_order(self):
        with self.assertRaisesRegex(ValueError, "chat input"):
            panel.joined(b"changed")
        self.rows.reverse()
        with self.assertRaisesRegex(ValueError, "reordered"):
            self.grade()
        (self.short / "cases.txt").write_bytes(self.data)
        with self.assertRaisesRegex(ValueError, "joined panel"):
            self.grade()

    def test_hip_control_mismatch(self):
        self.rows[0]["kernels"]["fp32_scan"] = True
        with self.assertRaisesRegex(ValueError, "inconsistent HIP"):
            self.grade()

    def test_invalid_chat_completion(self):
        self.rows[0]["generated"] = [248046, 17]
        with self.assertRaisesRegex(ValueError, "invalid intervals"):
            self.grade()

    def test_invalid_rust_cache(self):
        rows = panel.rows(self.rust.read_bytes())
        rows[3]["kv_k"] = "q4"
        self.write(self.rust, rows)
        with self.assertRaisesRegex(ValueError, "Rust stock"):
            self.grade()


if __name__ == "__main__":
    unittest.main()
