"""Diagnostic replay using frozen residency-v1 inputs and placement. Never updates the automatic baseline."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics

import bench_residency as b
from check_draft_window import command, observation, replay, summarize


def score(mode, rows):
    tokens = sum(m["generated"] - 1 for m in rows)
    elapsed = sum((m["generated"] - 1) / m["decode_tps"] for m in rows)
    result = dict(requests=len(rows), tokens=tokens, decode_tps=tokens / elapsed,
                  mapped_mb_per_token=sum(m["mapped_bytes"] for m in rows) / tokens / 1e6,
                  ttft_s=statistics.mean(m["ttft_s"] for m in rows),
                  total_s=statistics.mean(m["total_s"] for m in rows))
    if any("window_cache" in m for m in rows):
        keys = ("hits", "fills", "hit_bytes", "written_bytes")
        for m in rows:
            counts = m.get("window_cache", {})
            if any(type(counts.get(k)) is not int or counts[k] < 0 for k in keys):
                raise ValueError("missing or invalid window cache counters")
            if (bool(counts["hits"]) != bool(counts["hit_bytes"])
                    or bool(counts["fills"]) != bool(counts["written_bytes"])):
                raise ValueError("inconsistent window cache bytes")
        result["window_cache"] = {k: sum(m["window_cache"][k] for m in rows) for k in keys}
    if mode != "plain":
        result.update(summarize([observation(m) for m in rows]))
    return result


def serving_settings(reference, speculation, found, window_cache):
    """The frozen settings of a manual worker. Workers since kernel epoch 3 also
    log their serving switches, all off here except a requested window cache."""
    switches = ("window_cache", "replay_delta", "gpu_sampling", "decode_promote")
    logged = {k: k == "window_cache" and window_cache for k in switches if k in found}
    return dict(reference, speculation=speculation, **logged)


def evaluate(suite, reference, mode, settings, digests, metrics, window_cache=False):
    kernels = b.prompt_kernels(metrics, settings)
    same = b.expected(reference, kernels)
    if reference["suite"] != b.SUITE_DIGEST or digests != same["digests"]:
        raise ValueError("suite or response digest mismatch, cannot compare")
    expected = {"plain": "off", "mtp": "mtp-2"}.get(mode, "dflash2")
    old = reference["settings"]
    serving = serving_settings(old["Serving settings"], expected, settings["Serving settings"], window_cache)
    # The frozen worker did not log the switch.
    logged = {k: v for k, v in settings["Kernel settings"].items() if k != "q8_prompt"}
    if dict(settings, **{"Kernel settings": logged}) != dict(
            old, configured_depth=expected, **{"Serving settings": serving}):
        raise ValueError("unexpected device, placement, speculation or kernel settings")
    pairs = list(zip(suite["order"], metrics, strict=True))
    for name, m in pairs:
        if (m["expert_history_seeded"] or m["cached"] or m["stop_rollback"] or not m["greedy"]
                or m["speculation"] != expected or not 2 <= m["generated"] <= m["limit"]
                or m["limit"] != suite["requests"][name]["max_tokens"]
                or not all(math.isfinite(m[k]) and m[k] > 0 for k in ("decode_tps", "ttft_s", "total_s"))):
            raise ValueError(f"invalid measurement for {name}")
    groups = {name: (name,) for name in dict.fromkeys(suite["order"][1:])}
    groups.update(b.GROUPS)
    scores = {}
    for key, names in groups.items():
        row = score(mode, [m for name, m in pairs[1:] if name in names])
        base = same["scores"][key]  # the kernels decide where a reply ends
        if (row["requests"], row["tokens"]) != (base["runs"], base["intervals"]):
            raise ValueError(f"workload changed for {key}")
        scores[key] = row
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("cli", "model", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--dflash2", type=Path)
    parser.add_argument("--window-cache", action="store_true",
                        help="test read-through caching in multi-row expert verification")
    parser.add_argument("--verify-costs", type=int, metavar="N",
                        help="probe GPU time every N verification windows. Suppresses throughput scores")
    parser.add_argument("--mode", choices=("plain", "mtp", "fixed", "adaptive", "shortlist"), required=True)
    args = parser.parse_args()
    if args.window_cache and args.mode == "plain":
        parser.error("--window-cache needs a speculative mode")
    if args.verify_costs is not None and (args.verify_costs < 1 or args.mode == "plain"):
        parser.error("--verify-costs needs a positive interval and a speculative mode")
    if args.mode not in ("plain", "mtp") and not args.dflash2:
        parser.error("supply --dflash2 for this mode")
    args.cli, args.model = args.cli.resolve(strict=True), args.model.resolve(strict=True)
    suite = b.load_suite()
    manifest = b.model_id(args.model)
    ref = json.loads((b.ROOT / "baseline.json").read_bytes()).get(manifest)
    if not ref:
        parser.error("unknown pack manifest")
    cfg = ref["settings"]
    args.automatic = args.trust_verified = False
    args.ctx, args.gpu_experts = suite["ctx"], cfg["gpu_experts"]
    args.tile, args.queue = cfg["prefill_tile"], cfg["ple_queue_depth"]
    args.out.mkdir(parents=True, exist_ok=False)
    os.environ.update(LOCALAPPDATA=str(args.out.resolve()), PATH=os.environ["SYSTEMROOT"] + "/System32")
    for var in ("HIP_PATH", "ROCM_PATH", "VIRTUAL_ENV", "SPUD_API_KEY", "GPU_RESOURCE_CACHE_SIZE"):
        os.environ.pop(var, None)
    record = dict(mode=args.mode, suite=b.SUITE_DIGEST, manifest=manifest,
                  command=command(args, args.mode), executable=hashlib.sha256(args.cli.read_bytes()).hexdigest())
    requests = [suite["requests"][name] for name in suite["order"]]
    digests, metrics = replay(args, args.mode, requests)
    settings = b.configuration(args.out / args.mode / "worker.log", metrics)
    record.update(settings=settings, digests=digests)
    path = args.out / "diagnostic.json"
    path.write_text(json.dumps(record, indent=2), encoding="utf8")
    scores = evaluate(suite, ref, args.mode, settings, digests, metrics, args.window_cache)
    b.require_current(args.cli, record["command"], ref, digests)
    if args.window_cache:
        for key in ("hits", "fills", "hit_bytes", "written_bytes"):
            if not sum(m["window_cache"][key] for m in metrics[1:]):
                raise ValueError(f"window cache did not exercise {key}")
    if args.verify_costs:
        if any(m.get("verify_costs", {}).get("interval") != args.verify_costs for m in metrics):
            raise ValueError("missing verification diagnostics")
        record["verify_costs"] = args.verify_costs
        path.write_text(json.dumps(record, indent=2), encoding="utf8")
        print("Matched frozen outputs. Instrumented run, see worker.log for counters.")
        return
    record["scores"] = scores
    path.write_text(json.dumps(record, indent=2), encoding="utf8")
    for key, row in scores.items():
        print(f"{key:10} {row['decode_tps']:7.2f} tok/s  TTFT {row['ttft_s']:.3f}s")


if __name__ == "__main__":
    main()
