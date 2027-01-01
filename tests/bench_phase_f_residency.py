"""Alternate automatic residency-v1 workers with a fresh same-session baseline."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from unittest.mock import patch

import bench_residency as suite
import check_draft_window as draft
from bench_phase_f import series
from bench_sources import require


def window_cache_flags(cli, side):
    """Switch the cache both ways, because automatic profiles turn it on. Builds
    before kernel epoch 3 leave it off and take no value."""
    if side == "B":
        return ["--window-cache"]
    usage = subprocess.run([cli, "serve", "--help"], capture_output=True, text=True, encoding="utf8", check=True).stdout
    return ["--window-cache=false"] if "--window-cache[=" in usage else []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cli", "model", "out", "candidate"):
        parser.add_argument("--" + name, type=Path, required=name != "candidate")
    parser.add_argument("--window-cache", action="store_true")
    parser.add_argument("--pairs", type=int, default=5)
    args = parser.parse_args()
    if args.pairs < 3 or not (args.window_cache or args.candidate):
        parser.error("specify a candidate or window cache and at least three pairs")
    data = suite.load_suite()
    reference = json.loads((suite.ROOT / "baseline.json").read_bytes())[suite.model_id(args.model)]
    requests = [data["requests"][name] for name in data["order"]]
    os.environ["PATH"] = os.environ["SYSTEMROOT"] + "/System32"
    for key in ("HIP_PATH", "ROCM_PATH", "VIRTUAL_ENV", "SPUD_API_KEY", "GPU_RESOURCE_CACHE_SIZE"):
        os.environ.pop(key, None)
    args.out.mkdir(parents=True)
    baseline = None
    for pair, side in series(args.pairs):
        folder = args.out / f"{pair}{side}"
        folder.mkdir()
        binary = (args.candidate or args.cli) if side == "B" else args.cli
        opts = argparse.Namespace(automatic=True, out=folder, ctx=data["ctx"], model=args.model, cli=binary)
        cmd = draft.command(opts, "mtp")
        if args.window_cache:
            cmd += window_cache_flags(binary, side)
        with patch.dict(os.environ, LOCALAPPDATA=str(folder.resolve())), patch.object(draft, "command", return_value=cmd):
            digests, metrics = draft.replay(opts, "mtp", requests)
        result = suite.record(data, args.model, binary, folder / "mtp/worker.log", digests, metrics)
        result.update(pair=pair, side=side, window_cache=suite.cache_enabled(result["settings"], cmd),
                      cache_trial=args.window_cache)
        require(not args.window_cache or result["window_cache"] == (side == "B"), "window cache differs from its arm")
        kernels = suite.prompt_kernels(metrics, result["settings"])
        require(result["digests"] == suite.expected(reference, kernels)["digests"], "pinned response mismatch")
        suite.require_current(binary, cmd, reference, result["digests"])
        require(all(m["kv_k"] == m["kv_v"] == "q8" and m["min_dxgi_margin"] > 0
                    and m["min_host_free"] >= m["host_headroom"] >= 2048 << 20
                    for m in metrics), "KV or memory guard mismatch")
        if result["window_cache"]:
            result["hits"] = sum(m["window_cache"]["hits"] for m in metrics)
        with (args.out / "runs.jsonl").open("a", encoding="utf8") as f:
            print(json.dumps(result, allow_nan=False), file=f)
        if baseline is None:
            baseline = result
        suite.compare(result, baseline, ("window_cache",) if args.window_cache else ())


if __name__ == "__main__":
    main()
