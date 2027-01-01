"""Replay the same greedy requests through serial workers on one GPU.

Input files are local chat-completions JSON bodies. The harness never executes
tools, and stores response digests instead of prompt or response text.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from check_context_limit import server, streaming

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.analyze_draft import observation, summarize


def command(args, mode):
    if args.automatic:
        return [str(args.cli), "serve", "--model", str(args.model), "--port", "0",
                "--ctx", str(args.ctx)]
    shared = [
        str(args.cli), "serve", "--model", str(args.model), "--port", "0", "--no-profile",
        "--ctx", str(args.ctx), "--gpu-experts", str(args.gpu_experts),
        "--prefill-chunk", str(args.tile), "--ple-queue-depth", str(args.queue),
        "--stream-experts", "--wide-experts", "--stage-16", "--packed-kv",
        "--fused-decode", "--device-routing", "--gpu-prompt-groups", "--elastic-experts",
        "--rolling-experts", "--early-stage", "--prefetch-experts", "--paired-mmq",
        "--map-embedding", "--kv-k", "q8", "--kv-v", "q8",
    ]
    if getattr(args, "window_cache", False):
        shared.append("--window-cache")
    if getattr(args, "verify_costs", None):
        shared.extend(["--verify-costs", str(args.verify_costs)])
    if args.trust_verified:
        shared.append("--trust-verified")
    if mode == "mtp":
        shared.extend(["--mtp-2", "--mtp-adaptive-vocab"])
    if mode in ("fixed", "adaptive", "shortlist"):
        shared.extend(["--dflash2", str(args.dflash2)])
    if mode in ("adaptive", "shortlist"):
        shared.append("--adaptive-window")
    if mode == "shortlist":
        shared.append("--dflash-shortlist")
    return shared


def reply(frames):
    # Do not hash transport framing. Compare the complete decoded channels.
    choices = [c for frame in frames for c in frame.get("choices", [])]
    if not choices or any(c["delta"].get("tool_calls") for c in choices):
        raise ValueError("expected a text reply")
    channels = ["".join(c["delta"].get(k) or "" for c in choices)
                for k in ("reasoning", "reasoning_content", "content")]
    usage = frames[-1]["usage"]
    if not any(channels) or not choices[-1]["finish_reason"] or usage["completion_tokens"] < 2:
        raise ValueError("empty or incomplete reply")
    data = [channels, choices[-1]["finish_reason"], usage["prompt_tokens"], usage["completion_tokens"]]
    return hashlib.sha256(json.dumps(data).encode()).hexdigest()


def replay(args, mode, requests):
    folder = args.out / mode
    folder.mkdir()
    log = folder / "worker.log"
    cmd = command(args, mode)
    answers = []
    with server(cmd, log) as (port, key):
        for i, body in enumerate(requests):
            answers.append(reply(streaming(port, key, body)))
            print(mode, i + 1, answers[-1][:10], flush=True)
    metrics = [json.loads(s[8:]) for s in log.read_text(encoding="utf8").splitlines()
               if s.startswith("Metrics ")]
    if len(metrics) != len(answers):
        raise ValueError("incomplete worker log")
    expected = {"mtp": "mtp-2", "plain": "off"}.get(mode, "dflash2")
    for m in metrics:
        if (m["speculation"] != expected or not m["greedy"] or m["cached"] or m["stop_rollback"]
                or m["generated"] < 2 or not m["decode_tps"]):
            raise ValueError("expected uncached greedy decode under the requested policy")
        if expected == "dflash2":
            s = m["dflash2"]
            if (s["adaptive_window"] != (mode in ("adaptive", "shortlist"))
                    or (s.get("shortlist_rounds", 0) > 0) != (mode == "shortlist" and s["proposed"] > 0)
                    or sum(s["mapped_bytes_by_width"]) != m["mapped_bytes"]
                    or sum(s["passes_by_width"]) != s["verify_passes"]
                    or sum(s["planned_rows"]) != s["rounds"]
                    or sum((i + 1) * n for i, n in enumerate(s["passes_by_width"])) != s["verified_rows"]):
                raise ValueError("inconsistent draft counters")
    return answers, metrics


def measure(args, mode, requests):
    answers, metrics = replay(args, mode, requests)
    # The first request only warms the worker, and is checked for parity too.
    result = {"mode": mode, "digests": answers}
    result["cases"] = []
    for i in range(len(args.requests)):
        group = metrics[1 + i::len(args.requests)]
        tokens = sum(m["generated"] - 1 for m in group)
        rate = tokens / sum((m["generated"] - 1) / m["decode_tps"] for m in group)
        row = {"tokens": tokens, "decode_tps": rate}
        if mode != "plain":
            row = summarize([observation(m) for m in group])
        result["cases"].append(row)
    (args.out / mode / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(mode, [round(x["decode_tps"], 2) for x in result["cases"]], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("cli", "model", "out"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--ctx", required=True, type=int)
    parser.add_argument("--automatic", action="store_true",
                        help="test normal serve defaults and require MTP-2 on every request")
    parser.add_argument("--baseline", type=Path,
                        help="check all response digests against a previous summary.json")
    parser.add_argument("--dflash2", type=Path)
    for flag in ("gpu-experts", "tile", "queue"):
        parser.add_argument("--" + flag, type=int)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--trust-verified", action="store_true")
    parser.add_argument("--modes", nargs="+", choices=("plain", "mtp", "fixed", "adaptive", "shortlist"))
    parser.add_argument("requests", type=Path, nargs="+")
    args = parser.parse_args()
    manual = (args.gpu_experts, args.tile, args.queue)
    if args.automatic:
        if (any(v is not None for v in manual) or args.dflash2 or args.trust_verified
                or args.modes not in (None, ["mtp"])):
            parser.error("--automatic cannot be combined with manual settings or other draft modes")
        args.modes = ["mtp"]
    else:
        args.modes = args.modes or ["plain", "mtp", "fixed", "adaptive"]
        if any(v is None for v in manual):
            parser.error("supply --gpu-experts, --tile and --queue or use --automatic")
        if not args.dflash2 and set(args.modes).intersection({"fixed", "adaptive", "shortlist"}):
            parser.error("DFlash2 modes require --dflash2")
    if args.runs < 1 or len(args.requests) < 2 or len(set(args.modes)) != len(args.modes):
        parser.error("use distinct modes, a positive run count and at least two alternating requests")
    baseline = None
    if args.baseline:
        baseline = json.loads(args.baseline.read_bytes())["digests"]
        if len(baseline) != 1 + len(args.requests) * args.runs:
            parser.error("baseline must use the same request count and number of runs")
    requests = [json.loads(path.read_bytes()) for path in args.requests]
    for body in requests:
        body.update(stream=True, temperature=0, stream_options={"include_usage": True})
    warmup = dict(model="spud", stream=True, temperature=0, reasoning_effort="off",
                  stream_options={"include_usage": True}, max_tokens=32,
                  messages=[dict(role="user", content="List the letters A to Z in order.")])
    args.out.mkdir(parents=True, exist_ok=False)
    results = [measure(args, mode, [warmup] + requests * args.runs) for mode in args.modes]
    reference = results[0]["digests"] if baseline is None else baseline
    if any(r["digests"] != reference for r in results):
        raise ValueError("output mismatch, inspect individual cases before comparing speed")
    if baseline is not None or len(results) > 1:
        print("Matched decoded text, finish reasons and token counts against the reference.")
    else:
        print("Recorded response digests. Use --baseline to compare another build.")


if __name__ == "__main__":
    main()
