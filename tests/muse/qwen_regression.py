"""Paired short 256K-capacity Qwen4 checks when onboarding dense models."""
import argparse
import json
from pathlib import Path
from statistics import median
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))
from bench_sources import recorded_kernels, require_recorded
from serve import command, open_worker, request, require


def run(args, cli, source, directory):
    model = args.pack if source == "v2" else args.gguf
    flags = [] if source == "v2" else ["--ple", args.pack.with_suffix(".spudple")]
    # Two builds have to agree, and an older one has only the Q8 prompt kernels.
    flags.extend(recorded_kernels(cli))
    flags.extend("""--no-profile --ctx 262144 --gpu-experts 2370 --host-headroom-mib 2048
        --host-mib 24576 --stream-experts --wide-experts --stage-16 --packed-kv --fused-decode
        --device-routing --kv-k q8 --kv-v q8 --gpu-prompt-groups --elastic-experts
        --rolling-experts --map-embedding --threads 8 --prefill-chunk 4608
        --ple-queue-depth 16 --mtp-2 --mtp-adaptive-vocab""".split())
    with open_worker(command(cli, model, *flags), directory) as w:
        w.ask(request("Say hello.", limit=12))
        reports = []
        for trial in range(args.trials):
            prompt = (f"Trial {trial}. Here is a Rust archive.\n"
                      + "".join(f"pub const ITEM_{i}: u32 = {i*i};\n" for i in range(120))
                      + "List the first fifty values in ascending order, separated by commas.")
            result = w.ask(request(prompt, limit=64))
            metrics = w.event("Metrics")
            require(metrics["cached"] == 0 and metrics["generated"] == 64, "unexpected reuse or stop")
            reports.append(dict(hash=result["sha256"], prefill=metrics["prompt"]/metrics["ttft_s"],
                                decode=metrics["decode_tps"], speculative=metrics["speculation"]))
        require_recorded(w.log)
        return reports


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["cli", "baseline", "pack", "gguf", "out"]:
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--source", choices=["v2", "gguf"])
    args = p.parse_args()
    checks = {}
    for source in ([args.source] if args.source else ["v2", "gguf"]):
        order = ["baseline", "cli"] if source == "v2" else ["cli", "baseline"]
        for tag in (reversed(order) if args.reverse else order):
            name = f"{source}-{tag}"
            result = run(args, getattr(args, tag), source, args.out/name)
            checks[name] = result
            print(name, median(r["prefill"] for r in result),
                  median(r["decode"] for r in result), result[0]["speculative"], flush=True)
            (args.out/"runs.json").write_text(json.dumps(checks, indent=2), encoding="utf8")
    for group in zip(*checks.values()):
        require(len(set(r["hash"] for r in group)) == 1, "different greedy output")


if __name__ == "__main__":
    main()
