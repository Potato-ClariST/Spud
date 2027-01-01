"""Replay the local 70K Rust fixture once against a running Spud worker.

    python tests/check_dynamic_experts.py
    python tests/check_dynamic_experts.py --log path/to/worker-stderr.log

Use the worker's redirected stderr for slot and DXGI measurements. Run with
--retry for a second cached turn. This script never starts or stops a worker.
"""
import argparse
import hashlib
import http.client
import json
import math
import os
import re
import time
from pathlib import Path

from check_context_limit import prompt_kernels, streaming


FIXTURE = Path(__file__).resolve().parent / "fixtures" / "rust-70k-test.txt"
SHA256 = "51ef47d9d214611c94fcddf2e48bbb038c36a5d70fc939cb7c19d7258c4090d8"


def request(path):
    raw = path.read_text(encoding="utf-8-sig")
    # Reverse the clipboard Markdown escaping in this specific fixture.
    prompt = re.sub(r"\\([^a-zA-Z0-9\s])", r"\1", raw.replace("\n\n", "\n"))
    prompt = prompt.replace("&#x20;", " ").strip()
    if hashlib.sha256(prompt.encode()).hexdigest() != SHA256:
        raise ValueError("The normalized prompt differs from the original 70K Rust fixture")
    return dict(model="spud", stream=True, messages=[dict(role="user", content=prompt)],
                stream_options=dict(include_usage=True, include_timings=True, live_timings=True),
                temperature=0.7, top_k=20, top_p=0.9, min_p=0, frequency_penalty=0,
                presence_penalty=0, seed=42, reasoning_effort="high",
                max_tokens=32768, fit_context=True)


def repeated_counts(mtp, mode):
    # Older workers emitted neither field. A partial record is invalid.
    if "repeated_windows" not in mtp and "repeated_accepted" not in mtp:
        return 0, 0
    windows, matched = mtp.get("repeated_windows"), mtp.get("repeated_accepted")
    if (type(windows) is not int or type(matched) is not int or not 0 <= matched <= windows
            or (mode != "mtp-2+adaptive" and windows)):
        raise ValueError(f"Invalid four-row repeated passage counts for {mode}")
    return windows, matched


def worker_metrics(path, offset, usage, mode="mtp-2"):
    # Ignore old turns and allow the server to flush its final log line.
    for _ in range(50):
        with path.open("rb") as log:
            settings = [json.loads(line[16:]) for line in log if line.startswith(b"Kernel settings ")]
            log.seek(offset)
            lines = log.read().splitlines()
        for line in lines:
            if not line.startswith(b"Metrics ") or not line.endswith(b"}"):
                continue
            row = json.loads(line[8:])
            if (row["prompt"], row["cached"], row["generated"]) != (
                usage["prompt_tokens"], usage["prompt_tokens_details"]["cached_tokens"],
                usage["completion_tokens"]
            ):
                continue
            if (row["ctx"] != 262144 or row["limit"] != 32768
                    or row["kv_k"] != "q8" or row["kv_v"] != "q8"
                    or row["speculation"] != mode or row["configured_depth"] != mode
                    or (mode == "off" and row["mtp"] is not None)
                    or (mode == "mtp-2" and (row["mtp"]["ngram_proposed"]
                                              or any(row["mtp"].get(f"extra_{name}", 0)
                                                     for name in ("proposed", "tested", "accepted"))
                                              or row["mtp"]["vocab_policy"] != "adaptive"))):
                raise ValueError(f"Expected 256K Q8/Q8, 32K output and {mode}")
            copy_mode = mode in ("mtp-2+copy", "mtp-2+adaptive")
            repeated, complete = repeated_counts(row["mtp"] or {}, mode)
            if copy_mode:
                mtp = row["mtp"] or {}
                accepted = mtp.get("accepted")
                keys = ("proposed", "tested", "accepted")
                proposed, tested, copied = (mtp.get(f"ngram_{key}") for key in keys)
                # Older history-only workers had no extra draft counters.
                default = 0 if mode == "mtp-2+copy" else None
                extra, checked, matched = (mtp.get(f"extra_{key}", default) for key in keys)
                # A window can extend by one token, either copied or drafted.
                # It is only tested after the first two predictions match.
                if (not isinstance(accepted, list) or len(accepted) != 4 or mtp.get("vocab_policy") != "adaptive"
                        or any(type(n) is not int or n < 0
                               for n in (*accepted, proposed, tested, copied, extra, checked, matched))
                        or not copied <= tested <= proposed or not matched <= checked <= extra
                        or complete > copied or repeated - complete > proposed - copied
                        or (mode == "mtp-2+copy" and extra != 0)
                        or proposed + extra > sum(accepted) or tested + checked > sum(accepted[2:])
                        or proposed + extra - tested - checked > sum(accepted[:2])
                        or accepted[3] != copied + matched):
                    raise ValueError("Expected four-row MTP-2 copy statistics")
            rounds = sum(row["mtp"]["accepted"]) if mode != "off" else None
            pool = row.get("dynamic_experts", {})
            margins = [row["min_dxgi_margin"], pool.get("min_margin")]
            return dict(permanent=row["gpu_experts"], temporary=row["copies"]["capacity"],
                        extra_at_start=row["copies"].get("dynamic", 0), pool=pool,
                        min_dxgi_margin_mib=min(m for m in margins if m is not None) / 2**20,
                        ttft_s=row["ttft_s"], total_s=row["total_s"],
                        startup_min_gpu_gb_s=row.get("startup_min_gpu_gb_s"),
                        prompt_kernels=prompt_kernels(settings[-1] if settings else None, [row]),
                        expert_mmq=row.get("expert_mmq"), decode_move=row.get("decode_move"),
                        idle_move=row.get("idle_move"),
                        prefill_tile=row.get("prefill_tile"), prefill_reused_pairs=row.get("prefill_reused_pairs"),
                        prefill_reused_triples=row.get("prefill_reused_triples", 0),
                        prefill_reused_quads=row.get("prefill_reused_quads", 0),
                        prefill_stream=row.get("prefill_stream"), kernel_costs=row.get("kernel_costs"),
                        prefill_ple_pages=row.get("prefill_ple_pages"), prefill_ple_wait_s=row.get("prefill_ple_wait_s"),
                        prefill_ple_jobs=row.get("prefill_ple_jobs"),
                        mapped_mib_per_round=row["mapped_bytes"] / 2**20 / rounds if rounds else None,
                        host_reads_per_round=row["mapped_triples"] / rounds if rounds else None,
                        **({"mtp": row["mtp"]} if copy_mode else {}))
        time.sleep(0.1)
    raise ValueError("No matching new Metrics line in the supplied worker log")


def replay(args, body, *, control=False):
    client = http.client.HTTPConnection("127.0.0.1", args.port, timeout=5)
    try:
        token = os.getenv("SPUD_API_KEY", "")
        headers = {"Authorization": "Bearer " + token} if token else {}
        client.request("GET", "/health", headers=headers)
        response = client.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Health check returned HTTP {response.status}")
        health = json.load(response)
        if health["status"] != "ok" or health["busy"] or health["queued"]:
            raise RuntimeError("Worker is unavailable or busy")
    finally:
        client.close()
    offset = args.log.stat().st_size if args.log else None
    # Measure the entire client turn through [DONE], including JSON, HTTP,
    # queueing and streamed output. Exclude health checks and log polling.
    started = time.perf_counter()
    frames = streaming(args.port, token, body)
    client_s = time.perf_counter() - started
    choices = [c for frame in frames for c in frame["choices"]]
    answer = "".join(c["delta"].get("content") or "" for c in choices)
    usage, timings = frames[-1]["usage"], frames[-1]["timings"]
    expected = 55 if control else 69999
    mode = "off" if getattr(args, "plain", False) else "mtp-2"
    if getattr(args, "mtp_copy", False):
        mode = "mtp-2+adaptive" if args.mtp_copy == "adaptive" else "mtp-2+copy"
    if (usage["prompt_tokens"] != expected or timings["speculation"] != mode
            or not answer or choices[-1].get("finish_reason") != "stop"):
        raise ValueError(f"Expected a completed {expected:,}-token replay with speculation {mode}")
    channels = ["".join(c["delta"].get(k) or "" for c in choices)
                for k in ("reasoning", "reasoning_content")]
    channels.append(answer)
    result = dict(usage=usage, timings=timings, client_s=client_s,
                  answer_sha256=hashlib.sha256(answer.encode()).hexdigest(),
                  channels_sha256=hashlib.sha256(json.dumps(channels).encode()).hexdigest())
    if args.log and not control:
        result["worker"] = worker_metrics(args.log, offset, usage, mode)
    return result


# Reference answers of the Rust 70K request. "default" needs 8,192-row tiles,
# as in an automatic profile. "q8" is --q8-prompt and older builds.
ANSWERS = {
    ("b299217df41f9e011027b5c60891495d4d208549a3fba1e7aa6734df8f703e35", 5597): "UD-Q4_K_XL default",
    ("2db6281811c423da997cba57ff0443b0fa542ce25bd7440948d724fd02adc11d", 2416): "UD-Q4_K_XL q8",
    ("e529116e8f6950a7892d17fca08fbd04c14e00fa620f5e88dba1b91892a1ea58", 3330): "UD-IQ4_XS default",
    ("08e4d1ad02606638bfb1a926203d98fc11b892575c6b5d05feeda81465b563fa", 3444): "UD-IQ4_XS q8",
}


def reference(result):
    """The reference this answer matches, or None. A worker log names the prompt
    kernels, and only their own answer counts then."""
    name = ANSWERS.get((result["answer_sha256"], result["usage"]["completion_tokens"]))
    kernels = result.get("worker", {}).get("prompt_kernels")
    if name and kernels and name.split()[1] != {"fp16": "default"}.get(kernels, kernels):
        return None
    return name


def check_q4xl_target(result):
    """Check both rates on the very same uncached Q4_K_XL turn."""
    usage = result["usage"]
    if (usage["prompt_tokens"] != 69999 or usage["prompt_tokens_details"]["cached_tokens"] != 0
            or not (reference(result) or "").startswith("UD-Q4_K_XL")):
        raise ValueError("Expected the uncached Q4_K_XL baseline output and length")
    measured = {**result["timings"], "startup_min_gpu_gb_s": result["worker"]["startup_min_gpu_gb_s"]}
    floors = {"prefill_tps": 7700, "decode_tps": 150, "startup_min_gpu_gb_s": 400}
    missed = {}
    for key, floor in floors.items():
        value = measured.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < floor:
            missed[key] = {"measured": value, "required": floor}
    return missed


def check_prefill_reuse(cold, retry, width=2, first_pair=False):
    """Check the schedule independently of the throughput targets."""
    check_q4xl_target(cold)
    worker = cold["worker"]
    tile = worker.get("prefill_tile")
    if not tile or tile < 128:
        raise ValueError("Missing prompt tile size")
    full, tail = divmod(cold["usage"]["prompt_tokens"] - 1, tile)
    groups, last = divmod(full + int(tail >= 128) - (2 if first_pair else 0), width)
    fields = ["prefill_reused_pairs", "prefill_reused_triples", "prefill_reused_quads"]
    expected = [int(last == n) + groups * (width == n) for n in range(2, 5)]
    expected[0] += int(first_pair)
    if (groups <= 0 or [worker.get(k, 0) for k in fields] != expected
            or (worker.get("prefill_stream") or {}).get("weight_bytes", 0) <= 0):
        raise ValueError(f"Expected shared uploads with {width} tiles and groups {expected}")
    if (any(retry["worker"].get(k, 0) != 0 for k in fields)
            or (retry["worker"].get("prefill_stream") or {}).get("weight_bytes") != 0):
        raise ValueError("Cached replay unexpectedly staged prompt experts")


def same_reply(first, second):
    return (first["usage"]["completion_tokens"] == second["usage"]["completion_tokens"]
            and first["answer_sha256"] == second["answer_sha256"]
            and first["channels_sha256"] == second["channels_sha256"])


def check_decode_move(before, cold, retry, after):
    move = cold["worker"]["decode_move"]
    if (not move or move["swaps"] <= 0 or not 256 <= move["after_tokens"] < cold["usage"]["completion_tokens"]
            or retry["worker"]["decode_move"] is not None):
        raise ValueError("Expected a mid-decode placement change on the cold turn only")
    followup = cold["worker"].get("idle_move")
    if (retry["worker"].get("idle_move") is not None
            or (followup is not None and not (
                move["after_tokens"] < followup["after_tokens"] < cold["usage"]["completion_tokens"]
                and followup["after_tokens"] >= 1024
                and followup["mapped_bytes_before"] > move["mapped_bytes_before"]))):
        raise ValueError("Unexpected follow-up placement change or timing")
    if (any(turn["usage"]["prompt_tokens_details"]["cached_tokens"] for turn in (before, cold, after))
            or not same_reply(before, after)):
        raise ValueError("Expected matching uncached control replies before and after the long turn")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=14938)
    parser.add_argument("--prompt", type=Path, default=FIXTURE)
    parser.add_argument("--log", type=Path, help="Running worker's stderr log")
    parser.add_argument("--plain", action="store_true", help="Require plain decode with speculation off")
    parser.add_argument("--mtp-copy", nargs="?", const="history", choices=("history", "adaptive"),
                        help="Require the selected MTP-2 extension mode and its log")
    parser.add_argument("--retry", action="store_true", help="Also verify cached replay")
    parser.add_argument("--q4xl-target", action="store_true",
                        help="Check the cold 7,700/150 tok/s target and 400 GB/s startup floor")
    parser.add_argument("--verify-prefill-reuse", nargs="?", const="2", choices=["2", "4", "2+4"],
                        help="Check Q4_K_XL expert upload groups and cached replay, requires --log")
    parser.add_argument("--verify-decode-promote", action="store_true",
                        help="Bracket the Q4_K_XL cold and cached tests with a short control, requires --log")
    args = parser.parse_args()
    if args.mtp_copy and (not args.log or args.plain or args.q4xl_target or args.verify_decode_promote):
        parser.error("--mtp-copy requires --log and a separate run from the plain and MTP-2 targets")
    if args.plain and (args.q4xl_target or args.verify_prefill_reuse or args.verify_decode_promote):
        parser.error("MTP-2 target and scheduling checks cannot be used with --plain")
    if args.verify_decode_promote:
        args.q4xl_target = args.retry = True
    if args.verify_prefill_reuse:
        args.retry = True
        if not args.log:
            parser.error("--verify-prefill-reuse requires --log")
    if args.q4xl_target and not args.log:
        parser.error("--q4xl-target requires --log for the GPU read measurement")
    body = request(args.prompt)
    if args.verify_decode_promote:
        control = dict(body, max_tokens=4096, messages=[dict(role="user", content=(
            "Count from 1 to 100 in ascending order as a single line of numbers separated by a comma and a space. "
            "Output only the numbers and separators."))])
        before = replay(args, control, control=True)
    first = replay(args, body)
    # request() already checked the normalized fixture digest for any path.
    if args.mtp_copy or args.prompt == FIXTURE:
        first["reference"] = reference(first)
        if args.mtp_copy and (not first["reference"]
                              or first["usage"]["prompt_tokens_details"]["cached_tokens"] != 0
                              or not first["worker"]["mtp"]["ngram_tested"]):
            raise ValueError("Expected an uncached reference answer with a target-tested history continuation")
        if args.mtp_copy == "adaptive" and not first["worker"]["mtp"]["extra_tested"]:
            raise ValueError("Expected a target-tested third MTP prediction on the adaptive replay")
    print(json.dumps(first), flush=True)
    if args.retry:
        retry = replay(args, body)
        print(json.dumps(retry), flush=True)
        if (retry["usage"]["prompt_tokens_details"]["cached_tokens"] != 69998
                or not same_reply(first, retry)):
            raise ValueError("Unexpected cache hit or changed response on retry")
    if args.verify_prefill_reuse:
        check_prefill_reuse(first, retry, width=2 if args.verify_prefill_reuse == "2" else 4,
                             first_pair=args.verify_prefill_reuse == "2+4")
    if args.verify_decode_promote:
        after = replay(args, control, control=True)
        check_decode_move(before, first, retry, after)
        print(json.dumps({"control_sha256": after["answer_sha256"], "control_matched": True}))
    if args.q4xl_target:
        missed = check_q4xl_target(first)
        print(json.dumps({"passed": not missed, "missed": missed}))
        if missed:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
