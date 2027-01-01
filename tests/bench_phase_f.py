"""Phase F. Isolate device probes from scored AB/BA Rust 70K replays."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median

import bench_sources as bench
from report_sources import BASELINE, TURN, require

GATE = ("--min-vram-gb-s", "400")
PROBES = {
    "prefill": (("--prefill-costs",), 65536 * 16),
    "verify": (("--verify-costs", "20"), 4096 * 16),
    "host": (("--kernel-costs",), 0),
}


def series(count):
    for i in range(count):
        for side in ("BA" if i % 2 else "AB"):
            yield i + 1, side


def audit(rows, count):
    require(count >= 3, "at least three pairs")
    for (index, side), row in zip(series(count), rows, strict=True):
        require((row["pair"], row["side"]) == (index, side), "wrong pair or order")
        require(row["min_gbps"] >= 400 and not row.get("probe"), "unscored run")
        require(all(math.isfinite(row[turn][k]) for turn in ("cold", "retry") for k in TURN),
                "nonfinite metric")
        require(bench.answer(row["cold"]) == bench.answer(row["retry"]) == BASELINE,
                "answer or length drift")
        require(row["cold"]["cached"] == 0 and row["retry"]["cached"] == 69998, "cache drift")
        require(row["warmup"] == rows[0]["warmup"], "warmup drift")
    require(len({(r["source"], r["mode"]) for r in rows}) == 1, "different workload")
    arms = {s: [r for r in rows if r["side"] == s] for s in "AB"}
    for arm in arms.values():
        require(len({r["binary_sha256"] for r in arm}) == 1, "binary changed")
        require(len({tuple(r["flags"]) for r in arm}) == 1, "switches changed")
    result = {}
    for phase in ("cold", "retry"):
        for metric in TURN:
            a, b = ([r[phase][metric] for r in arm] for arm in arms.values())
            if metric == "prefill_tps" and phase == "retry":
                continue
            delta = [y-x for x, y in zip(a, b, strict=True)]
            result[phase + "/" + metric] = {
                key: dict(median=median(v), low=min(v), high=max(v))
                for key, v in (("A", a), ("B", b), ("B_minus_A", delta))}
            result[phase + "/" + metric]["paired_deltas"] = delta
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("cli", "pack", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--gguf", type=Path, help="Use direct GGUF with the pack's sidecar")
    parser.add_argument("--plain", action="store_true")
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--extend", action="store_true", help="append complete pairs to a validated shorter series")
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--lever", choices=["prefill-loan", "gpu-sampling", "replay-delta", "window-cache",
                                            "decode-promote", "gpu-top20", "reuse-prefill",
                                            "prefetch-experts", "paired-mmq"])
    parser.add_argument("--base-loan", action="store_true", help="enable the prefill loan on both sides")
    parser.add_argument("--final", action="store_true", help="compare the candidate with the combined options")
    parser.add_argument("--candidate-gpu-experts", type=int, default=2370,
                        help="permanent GPU expert count for arm B (default 2370)")
    parser.add_argument("--probe", choices=PROBES)
    args = parser.parse_args()
    if args.base_loan and (args.final or args.probe or args.lever == "prefill-loan"):
        parser.error("--base-loan is only for independent follow-up trials")
    if args.final and (not args.candidate or args.lever or args.pairs < 5):
        parser.error("the combined comparison needs a candidate, no isolated lever, and at least five pairs")
    if args.probe:
        if args.candidate or args.lever or (args.plain and args.probe == "verify"):
            parser.error("run a probe on one binary and a compatible mode")
    elif args.pairs < 3 or not (args.candidate or args.lever):
        parser.error("provide a candidate or lever and at least three pairs")
    args.allocations = False
    rows = []
    if args.extend:
        rows = [json.loads(s) for s in (args.out / "runs.jsonl").read_text(encoding="utf8").splitlines()]
        if args.probe or len(rows) >= 2 * args.pairs:
            parser.error("extension requires a higher pair count and no probe")
        require(audit(rows, len(rows) // 2) == json.loads((args.out / "summary.json").read_bytes()),
                "prior audit differs")
    else:
        args.out.mkdir(parents=True)
    os.environ["PATH"] = os.environ["SYSTEMROOT"] + "/System32"
    for key in ("HIP_PATH", "ROCM_PATH", "VIRTUAL_ENV", "SPUD_API_KEY", "GPU_RESOURCE_CACHE_SIZE"):
        os.environ.pop(key, None)
    control = args.cli
    existing = iter(rows.copy())
    for i, side in ([(1, "A")] if args.probe else series(args.pairs)):
        args.cli = (args.candidate or control) if side == "B" else control
        flags, size = PROBES.get(args.probe, ((), 0))
        if side == "B" and args.lever:
            flags = ("--" + args.lever,)
        if args.base_loan:
            flags = ("--prefill-loan", *flags)
        if side == "B" and args.final:
            flags = ("--prefill-loan", "--prefetch-experts", "--gpu-sampling")
            if not args.plain:
                flags += ("--window-cache", "--replay-delta")
        experts = args.candidate_gpu_experts if side == "B" else 2370
        recorded = GATE + flags + (("--gpu-experts", str(experts)) if experts != 2370 else ())
        digest = hashlib.sha256(args.cli.read_bytes()).hexdigest()
        prior = next(existing, None)
        if prior:
            require(prior["binary_sha256"] == digest and tuple(prior["flags"]) == recorded
                    and prior["mode"] == ("off" if args.plain else "mtp-2")
                    and prior["source"] == ("gguf" if args.gguf else "v2"), "cannot mix trial settings")
            continue
        row = bench.worker(args, f"{i}{side}", "gguf" if args.gguf else "v2",
                           "off" if args.plain else "mtp-2", flags=GATE + flags,
                           probe_bytes=size, gpu_experts=experts)
        row.update(binary_sha256=digest, side=side, pair=i, probe=args.probe, flags=recorded)
        require(bench.answer(row["cold"]) == BASELINE, "fixture drift")
        with (args.out / "runs.jsonl").open("a", encoding="utf8") as stream:
            print(json.dumps(row, allow_nan=False), file=stream)
        rows.append(row)
    if not args.probe:
        summary = audit(rows, args.pairs)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
