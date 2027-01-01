"""Offline checks for the opt-in Rust 70K Q4_K_XL goal."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_dynamic_experts import (ANSWERS, reference, replay, same_reply, worker_metrics, check_q4xl_target,
                                   check_decode_move, check_prefill_reuse)


ANSWER = next(iter(ANSWERS))


class SingleRequest(unittest.TestCase):
    def test_client_time_and_channel_hash_ignore_transport_framing(self):
        args = SimpleNamespace(port=1, log=None, plain=False)
        health = b'{"status":"ok","busy":false,"queued":0}'

        def turn(parts):
            frames = [dict(choices=[dict(delta=delta)]) for delta in parts]
            frames[-1]["choices"][0]["finish_reason"] = "stop"
            frames[-1].update(usage=dict(prompt_tokens=69999, completion_tokens=2), timings=dict(speculation="mtp-2"))
            with (patch("check_dynamic_experts.http.client.HTTPConnection") as connection,
                  patch("check_dynamic_experts.streaming", return_value=frames),
                  patch("check_dynamic_experts.time.perf_counter", side_effect=[9.0, 10.5])):
                response = connection.return_value.getresponse.return_value
                response.status = 200
                response.read.return_value = health
                return replay(args, {})

        a = turn([dict(reasoning_content="ab"), dict(content="cd")])
        b = turn([dict(reasoning_content="a"), dict(reasoning_content="b", content="c"), dict(content="d")])
        c = turn([dict(reasoning_content="x"), dict(content="cd")])
        self.assertEqual(a["client_s"], 1.5)
        self.assertEqual(a, b)
        self.assertEqual(a["answer_sha256"], c["answer_sha256"])
        self.assertNotEqual(a["channels_sha256"], c["channels_sha256"])
        self.assertTrue(same_reply(a, b))
        self.assertFalse(same_reply(a, c))

    def setUp(self):
        self.turn = {
            "usage": {"prompt_tokens": 69999, "completion_tokens": ANSWER[1],
                      "prompt_tokens_details": {"cached_tokens": 0}},
            "timings": {"prefill_tps": 7700, "decode_tps": 150},
            "worker": {"startup_min_gpu_gb_s": 400},
            "answer_sha256": ANSWER[0],
            "channels_sha256": "channels",
        }

    def test_decode_move_requires_real_swaps_and_an_uncached_reset(self):
        self.turn["worker"]["decode_move"] = {"swaps": 7, "after_tokens": 258}
        retry = {"worker": {"decode_move": None}}
        check_decode_move(self.turn, self.turn, retry, self.turn)
        with self.assertRaises(ValueError):
            check_decode_move(self.turn, self.turn, self.turn, self.turn)
        with self.assertRaises(ValueError):
            check_decode_move(self.turn, self.turn, retry, dict(self.turn, answer_sha256="changed"))
        with self.assertRaises(ValueError):
            check_decode_move(self.turn, self.turn, retry, dict(self.turn, channels_sha256="changed"))
        self.turn["worker"]["decode_move"]["swaps"] = 0
        with self.assertRaises(ValueError):
            check_decode_move(self.turn, self.turn, retry, self.turn)

    def test_idle_move_needs_new_misses_and_a_long_cold_turn(self):
        followup = {"after_tokens": 1025, "mapped_bytes_before": 200}
        cold = dict(self.turn, worker={
            "decode_move": {"swaps": 7, "after_tokens": 258, "mapped_bytes_before": 100},
            "idle_move": followup,
        })
        retry = {"worker": {"decode_move": None}}
        control = {key: self.turn[key] for key in ("usage", "answer_sha256", "channels_sha256")}
        check_decode_move(control, cold, retry, control)
        for changes in ({"after_tokens": 1023}, {"after_tokens": ANSWER[1]}, {"mapped_bytes_before": 100}):
            cold["worker"]["idle_move"] = dict(followup, **changes)
            with self.assertRaises(ValueError):
                check_decode_move(self.turn, cold, retry, self.turn)
        cold["worker"]["idle_move"] = followup
        retry["worker"]["idle_move"] = followup
        with self.assertRaises(ValueError):
            check_decode_move(self.turn, cold, retry, self.turn)

    def test_pair_count_partial_tile_and_cached_uploads(self):
        self.turn["worker"].update(prefill_tile=4608, prefill_reused_pairs=8, prefill_stream={"weight_bytes": 1})
        retry = {"worker": {"prefill_reused_pairs": 0, "prefill_stream": {"weight_bytes": 0}}}
        check_prefill_reuse(self.turn, retry)
        self.turn["worker"]["prefill_reused_pairs"] = 7
        with self.assertRaises(ValueError):
            check_prefill_reuse(self.turn, retry)
        self.turn["worker"]["prefill_tile"] = 4666  # 15 full tiles, only 8 tokens left
        check_prefill_reuse(self.turn, retry)
        retry["worker"]["prefill_stream"]["weight_bytes"] = 1
        with self.assertRaises(ValueError):
            check_prefill_reuse(self.turn, retry)

    def test_quad_count_and_fallback(self):
        w = self.turn["worker"]
        w.update(prefill_tile=4608, prefill_reused_quads=4, prefill_stream={"weight_bytes": 1})
        retry = {"worker": {"prefill_stream": {"weight_bytes": 0}}}
        check_prefill_reuse(self.turn, retry, width=4)
        w.update(prefill_reused_pairs=2, prefill_reused_quads=3)
        check_prefill_reuse(self.turn, retry, width=4, first_pair=True)
        w.update(prefill_tile=4666, prefill_reused_quads=3, prefill_reused_triples=1, prefill_reused_pairs=0)
        check_prefill_reuse(self.turn, retry, width=4)
        w.update(prefill_reused_quads=0, prefill_reused_triples=0, prefill_reused_pairs=7)
        with self.assertRaises(ValueError):
            check_prefill_reuse(self.turn, retry, width=4)

    def test_all_floors_are_inclusive_and_independent(self):
        self.assertEqual(check_q4xl_target(self.turn), {})
        self.turn["timings"]["decode_tps"] = 149.99
        self.turn["worker"]["startup_min_gpu_gb_s"] = None
        self.assertEqual(set(check_q4xl_target(self.turn)), {"decode_tps", "startup_min_gpu_gb_s"})
        self.turn["timings"]["prefill_tps"] = 7699.99
        self.assertEqual(len(check_q4xl_target(self.turn)), 3)
        self.turn["timings"]["prefill_tps"] = float("nan")
        self.assertEqual(len(check_q4xl_target(self.turn)), 3)

    def test_references_need_both_the_answer_and_its_length(self):
        for (digest, tokens), name in ANSWERS.items():
            self.turn["answer_sha256"], self.turn["usage"]["completion_tokens"] = digest, tokens
            self.assertEqual(reference(self.turn), name)
            if name.startswith("UD-Q4_K_XL"):
                self.assertEqual(check_q4xl_target(self.turn), {})
            else:
                with self.assertRaises(ValueError):
                    check_q4xl_target(self.turn)
            self.turn["usage"]["completion_tokens"] = tokens + 1
            self.assertIsNone(reference(self.turn))

    def test_the_answer_must_come_from_the_kernels_that_ran(self):
        for (digest, tokens), name in ANSWERS.items():
            self.turn["answer_sha256"], self.turn["usage"]["completion_tokens"] = digest, tokens
            for kernels, mode in (("fp16", "default"), ("q8", "q8")):
                self.turn["worker"]["prompt_kernels"] = kernels
                self.assertEqual(reference(self.turn), name if name.endswith(" " + mode) else None)

    def test_the_worker_log_names_the_kernels_of_the_turn(self):
        row = dict(prompt=9, cached=0, generated=2, ctx=262144, limit=32768, kv_k="q8", kv_v="q8", speculation="off",
                   configured_depth="off", mtp=None, gpu_experts=1, copies=dict(capacity=0), min_dxgi_margin=1,
                   ttft_s=1, total_s=2, mapped_bytes=0, mapped_triples=0)
        usage = dict(prompt_tokens=9, completion_tokens=2, prompt_tokens_details=dict(cached_tokens=0))
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "worker.log"
            for named, valid in (("fp16", True), ("q8", False), (None, False)):
                head = b'Kernel settings {}\nKernel settings {"q8_prompt": false}\n'
                turn = row if named is None else dict(row, prompt_kernels=named)
                log.write_bytes(head + b"Metrics " + json.dumps(turn).encode() + b"\n")
                if valid:
                    self.assertEqual(worker_metrics(log, len(head), usage, "off")["prompt_kernels"], named)
                else:
                    with self.assertRaisesRegex(ValueError, "prompt kernels"):
                        worker_metrics(log, len(head), usage, "off")

    def test_copy_replay_has_its_own_mode_and_four_row_counts(self):
        mode = "mtp-2+copy"
        mtp = dict(accepted=[0, 0, 0, 1], vocab_policy="adaptive", ngram_tested=1,
                   ngram_proposed=1, ngram_accepted=1)
        row = dict(prompt=9, cached=0, generated=5, ctx=262144, limit=32768, kv_k="q8", kv_v="q8",
                   speculation=mode, configured_depth=mode, mtp=mtp, gpu_experts=1, copies=dict(capacity=0),
                   min_dxgi_margin=1, ttft_s=1, total_s=2, mapped_bytes=0, mapped_triples=0, prompt_kernels="fp16")
        usage = dict(prompt_tokens=9, completion_tokens=5, prompt_tokens_details=dict(cached_tokens=0))
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "worker.log"
            log.write_text("Metrics " + json.dumps(row) + "\n")
            self.assertEqual(worker_metrics(log, 0, usage, mode)["mtp"], mtp)
            with self.assertRaisesRegex(ValueError, "mtp-2"):
                worker_metrics(log, 0, usage)
            for change in [
                dict(ngram_accepted=0), dict(ngram_proposed=2), dict(ngram_tested=True),
                dict(extra_proposed=1),
                dict(repeated_windows=1, repeated_accepted=1),
                dict(accepted=[4, 0, 0, 0], ngram_accepted=0),
                dict(accepted=[-1, 1, 0, 1]), dict(accepted=[0, 0, 0, 1.0]),
            ]:
                with self.subTest(change=change):
                    row["mtp"] = dict(mtp, **change)
                    log.write_text("Metrics " + json.dumps(row) + "\n")
                    with self.assertRaisesRegex(ValueError, "four-row"):
                        worker_metrics(log, 0, usage, mode)

            mode = "mtp-2+adaptive"
            row.update(speculation=mode, configured_depth=mode)
            mtp = dict(mtp, accepted=[1, 0, 0, 2], extra_proposed=1, extra_tested=1, extra_accepted=1)
            row["mtp"] = mtp
            log.write_text("Metrics " + json.dumps(row) + "\n")
            self.assertEqual(worker_metrics(log, 0, usage, mode)["mtp"], mtp)
            for proposed, repeated, complete in [(1, 0, 0), (1, 1, 1), (2, 2, 1), (2, 1, 0)]:
                row["mtp"] = dict(mtp, ngram_proposed=proposed, repeated_windows=repeated,
                                  repeated_accepted=complete)
                log.write_text("Metrics " + json.dumps(row) + "\n")
                self.assertEqual(worker_metrics(log, 0, usage, mode)["mtp"], row["mtp"])
            for change in [
                dict(repeated_windows=0), dict(repeated_accepted=0),
                dict(repeated_windows=1, repeated_accepted=True),
                dict(repeated_windows=-1, repeated_accepted=0),
                dict(repeated_windows=1, repeated_accepted=2),
                dict(repeated_windows=1, repeated_accepted=0),
                dict(repeated_windows=2, repeated_accepted=1),
                dict(repeated_windows=2, repeated_accepted=2),
                dict(extra_accepted=0), dict(extra_proposed=3), dict(extra_tested=True),
                dict(extra_tested=0), dict(extra_tested=2, extra_proposed=2), dict(extra_accepted=None),
                dict(accepted=[0, 0, 2, 0], ngram_accepted=0, extra_tested=0, extra_accepted=0),
            ]:
                with self.subTest(change=change):
                    row["mtp"] = dict(mtp, **change)
                    log.write_text("Metrics " + json.dumps(row) + "\n")
                    with self.assertRaisesRegex(ValueError, "four-row"):
                        worker_metrics(log, 0, usage, mode)

            row.update(speculation="mtp-2", configured_depth="mtp-2",
                       mtp=dict(mtp, ngram_proposed=0, ngram_tested=0, ngram_accepted=0))
            log.write_text("Metrics " + json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "mtp-2"):
                worker_metrics(log, 0, usage)

    def test_retry_and_changed_answer_are_ineligible(self):
        self.turn["usage"]["prompt_tokens_details"]["cached_tokens"] = 69998
        with self.assertRaises(ValueError):
            check_q4xl_target(self.turn)
        self.turn["usage"]["prompt_tokens_details"]["cached_tokens"] = 0
        self.turn["answer_sha256"] = "different"
        with self.assertRaises(ValueError):
            check_q4xl_target(self.turn)
