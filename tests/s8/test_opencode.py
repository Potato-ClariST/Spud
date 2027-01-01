"""Independent checks on captured OpenCode wire responses and replay logs."""
import json
import tempfile
import unittest
from pathlib import Path

from opencode_turns import check_replay, normalized_reply, placement_match, tool_outcomes


class Measurement(unittest.TestCase):
    def test_report_turn_requires_a_successful_source_read(self):
        def call(tool, **state):
            return dict(type="tool_use", sessionID="one", part=dict(
                tool=tool, state={"status": "completed", **state}))

        failed = call("shell", metadata=dict(metadata=dict(exit=1)))
        passed = call("shell", metadata=dict(metadata=dict(exit=0)))
        edit = call("edit")
        calc = call("read", input=dict(path="calc.py"))
        source = call("read", input=dict(path="./routes.rs"))
        denied = call("read", input=dict(path="routes.rs"), status="error")
        first = [failed, calc, edit, passed]
        for reads in ([calc], [calc, denied]):
            with self.assertRaisesRegex(ValueError, "routes.rs"):
                tool_outcomes([first, [failed, *reads, edit, passed]], [1, 2], require_routes=True)
        last = [failed, calc, denied, source, edit, passed]
        turns = tool_outcomes([first, last], [1, 2], require_routes=True)
        self.assertEqual([t["errors"] for t in turns], [0, 1])

    def test_replay_requires_real_depth_and_same_placement(self):
        command = ["--ctx", "131072", "--gpu-experts", "4100", "--prefill-chunk", "2048",
                   "--mtp-2", "--mtp-shortlist", "--elastic-experts"]
        row = dict(configured_depth="mtp-2", speculation="mtp-2", greedy=True, limit=1024,
                   mtp={"shortlist": True}, ctx=131072, gpu_experts=4100, prefill_tile=2048,
                   kv_k="q8", kv_v="q8", elastic=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "server.log"
            path.write_text("Metrics " + json.dumps(row))
            check_replay(path, command, 1)
            with self.assertRaises(ValueError):
                check_replay(path, command, 1, check_router=True)
            for policy in ("--compact-routing", "--gpu-prompt-groups", None):
                settings = dict(stream_experts=True, compact_routing=policy == "--compact-routing",
                                gpu_prompt_groups=policy == "--gpu-prompt-groups")
                path.write_text("Kernel settings " + json.dumps(settings) + "\nMetrics " + json.dumps(row))
                for flag in ("--compact-routing", "--gpu-prompt-groups", None):
                    args = command + ([flag] if flag else [])
                    if flag == policy:
                        check_replay(path, args, 1, check_router=True)
                        # The schedules of the Q8 kernels, in every request.
                        for q8, named, valid in ((True, ("q8", "q8"), True), (False, ("fp16", "fp16"), False),
                                                 (True, ("q8", "fp16"), False), (True, ("q8", None), False),
                                                 (None, ("fp16", "fp16"), False), (None, (None, None), True)):
                            logged = settings if q8 is None else dict(settings, q8_prompt=q8)
                            turns = [row if name is None else dict(row, prompt_kernels=name) for name in named]
                            other = Path(tmp) / "kernels.log"
                            other.write_text("\n".join(["Kernel settings " + json.dumps(logged)]
                                                       + ["Metrics " + json.dumps(turn) for turn in turns]))
                            if valid:
                                check_replay(other, args, 2, check_router=True)
                            else:
                                with self.assertRaisesRegex(ValueError, "prompt (kernels|router)"):
                                    check_replay(other, args, 2, check_router=True)
                    else:
                        with self.assertRaises(ValueError):
                            check_replay(path, args, 1, check_router=True)
            with self.assertRaises(ValueError):
                check_replay(path, command, 2)
            for change in [dict(prefill_tile=1024), dict(mtp={"shortlist": False}),
                           dict(speculation="off", mtp=None), dict(greedy=False, speculation="off", mtp=None)]:
                path.write_text("Metrics " + json.dumps(dict(row, **change)))
                with self.assertRaises(ValueError):
                    check_replay(path, command, 1)
            for mode in ("adaptive", "adaptive-two", "hk", "hybrid"):
                policy = dict(row, mtp=dict(shortlist=None, vocab_policy=mode))
                path.write_text("Metrics " + json.dumps(policy))
                check_replay(path, command[:-2] + ["--elastic-experts", "--mtp-vocab", mode], 1)
                with self.assertRaises(ValueError):
                    check_replay(path, command, 1)

    def test_chat_replay_keeps_tool_content_and_usage(self):
        frames = [dict(id="r1", created=1, choices=[dict(delta=dict(tool_calls=[
            dict(id="c1", function=dict(name="reserve", arguments='{"n":3}'))]))]),
                  dict(id="r1", created=1, choices=[], usage=dict(completion_tokens=7))]
        data = b"".join(b"data: " + json.dumps(f).encode() + b"\n\n" for f in frames)
        with self.assertRaises(ValueError):
            normalized_reply(data)
        data += b"data: [DONE]\n\n"
        self.assertEqual(normalized_reply(data),
                         normalized_reply(data.replace(b"r1", b"r2").replace(b"c1", b"c2")))
        for old, new in [(b"3", b"4"), (b"7", b"8"), (b"reserve", b"cancel")]:
            self.assertNotEqual(normalized_reply(data), normalized_reply(data.replace(old, new)))
            match = placement_match(b"private prompt", normalized_reply(data),
                                    normalized_reply(data.replace(old, new)))
            self.assertFalse(match["exact"])
            self.assertEqual(match["choices_match"], old == b"7")
            self.assertNotIn("private prompt", json.dumps(match))
            self.assertNotIn("reserve", json.dumps(match))
        with self.assertRaises(ValueError):
            placement_match(b"body", normalized_reply(data), [{"error": "interrupted"}])


if __name__ == "__main__":
    unittest.main()
