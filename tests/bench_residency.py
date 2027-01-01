"""Single-worker automatic MTP regression test. Run from the checkout on Windows."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess

import check_context_limit as api
from check_draft_window import replay

ROOT = Path(__file__).parent / "fixtures" / "residency-v1"
SUITE_DIGEST = "a74abb13a4a4531b35c08b48c6efe30946371699a4d1e80711c393aaa7f2ee8f"
GROUPS = {"long": ("code", "count", "csv", "handover"), "short": ("short-a", "short-b")}
SETTINGS = ("gpu_experts", "threads", "prefill_tile", "ple_queue_depth", "configured_depth",
            "kv_k", "kv_v", "rolling_experts", "ctx")


def load_suite(path=ROOT / "requests.json"):
    suite = json.loads(path.read_bytes())
    # Keep field order, especially tool schemas. Whitespace and checkout line endings may vary.
    encoded = json.dumps(suite, separators=(",", ":")).encode()
    if hashlib.sha256(encoded).hexdigest() != SUITE_DIGEST:
        raise ValueError("residency-v1 inputs changed, create a new suite for different workloads")
    return suite


def model_id(model):
    # serve verifies the directory digest and actual model + PLE payloads on startup.
    with model.open("rb") as f:
        header = f.read(64)
    if len(header) != 64 or header[:8] != b"SPUDPACK":
        raise ValueError("expected a Spud pack")
    return header[32:].hex()


def configuration(log, metrics):
    lines = log.read_text(encoding="utf8").splitlines()
    result = {}
    for key in ("Kernel settings", "Serving settings"):
        # A start that had to retry logs one record per worker. The last one served.
        result[key] = json.loads([s[len(key)+1:] for s in lines if s.startswith(key + " ")][-1])
    result["device"] = next(s.split(" | HIP ")[0] for s in lines if " | gfx" in s and " | HIP " in s)
    for key in SETTINGS:
        result[key] = metrics[0][key]
        if any(m[key] != result[key] for m in metrics):
            raise ValueError(f"{key} changed during the run")
    return result


def score(rows):
    tokens = sum(m["generated"] - 1 for m in rows)
    elapsed = sum((m["generated"] - 1) / m["decode_tps"] for m in rows)
    return dict(runs=len(rows), intervals=tokens, decode_tps=tokens / elapsed,
                ttft_s=statistics.mean(m["ttft_s"] for m in rows),
                total_s=statistics.mean(m["total_s"] for m in rows),
                mapped_mb=sum(m["mapped_bytes"] for m in rows) / tokens / 1e6,
                verify_ms=sum(m["mtp"]["verify_s"] for m in rows) * 1000 / tokens,
                refresh_ms=statistics.mean(m["refresh_s"] for m in rows) * 1000)


def summarize(suite, metrics):
    pairs = list(zip(suite["order"], metrics, strict=True))
    for name, row in pairs:
        if (row["cached"] or row["stop_rollback"] or not row["greedy"] or row["expert_history_seeded"]
                or row["ctx"] != suite["ctx"] or row["speculation"] != "mtp-2"
                or row["mtp"]["proposed"] <= 0
                or row["limit"] != suite["requests"][name]["max_tokens"]
                or not 2 <= row["generated"] <= row["limit"]
                or not all(math.isfinite(row[k]) and row[k] > 0
                           for k in ("decode_tps", "ttft_s", "total_s"))):
            raise ValueError(f"invalid measurement for {name}")
    groups = {name: (name,) for name in dict.fromkeys(suite["order"][1:])}
    groups.update(GROUPS)
    groups["all"] = GROUPS["long"] + GROUPS["short"]
    return {k: score([m for name, m in pairs[1:] if name in names]) for k, names in groups.items()}


def record(suite, model, cli, log, digests, metrics):
    if len(digests) != len(suite["order"]):
        raise ValueError("missing response digests")
    settings = configuration(log, metrics)
    prompt_kernels(metrics, settings)
    return dict(suite=SUITE_DIGEST, manifest=model_id(model),
                executable=hashlib.sha256(cli.read_bytes()).hexdigest(),
                settings=settings,
                digests=digests, scores=summarize(suite, metrics),
                first_long={k: metrics[1][k] for k in ("ttft_s", "prefill_ple_wait_s", "decode_tps")},
                bandwidth=metrics[1]["startup_min_gpu_gb_s"])


def common_settings(run, varied=()):
    """The settings without the serving switches in `varied`, which the two arms
    of a pair set on purpose."""
    kept = {k: v for k, v in run["settings"]["Serving settings"].items() if k not in varied}
    return {**run["settings"], "Serving settings": kept}


def cache_enabled(settings, command):
    """Whether the worker used the window cache. Automatic profiles turn it on
    without a flag. Builds before kernel epoch 3 do not log it."""
    return settings["Serving settings"].get("window_cache", "--window-cache" in command)


def compare(result, reference, varied=()):
    for field in ("suite", "manifest", "digests"):
        if result[field] != reference[field]:
            raise ValueError(f"{field} mismatch, scores cannot be compared")
    new, old = common_settings(result, varied), common_settings(reference, varied)
    changed = sorted(k for k in new.keys() | old.keys() if old.get(k) != new.get(k))
    if changed:
        raise ValueError(f"automatic settings or device changed ({', '.join(changed)}), report separately")
    for name, row in result["scores"].items():
        old = reference["scores"][name]
        if (old["runs"], old["intervals"]) != (row["runs"], row["intervals"]):
            raise ValueError(f"{name} sample size changed")
    print("case         ref t/s    new t/s    change    TTFT s    total s    mapped MB/int")
    for name, row in result["scores"].items():
        prev = reference["scores"][name]["decode_tps"]
        speed = row["decode_tps"]
        print(f'{name:11} {prev:8.2f} {speed:10.2f} {speed/prev-1:+9.1%}'
              f' {row["ttft_s"]:9.3f} {row["total_s"]:10.3f} {row["mapped_mb"]:16.2f}')


def automatic(entry):
    """Expected settings and speeds of the current automatic profile. The entry
    itself stays frozen, because other replays pin its placement."""
    return {**entry, **entry.get("automatic", {})}


def prompt_kernels(metrics, settings):
    return api.prompt_kernels(settings["Kernel settings"], metrics)


def expected(entry, kernels):
    """Answers and lengths of these prompt kernels. The frozen entry has those
    of --q8-prompt and older builds."""
    return automatic(entry) if kernels == "fp16" else entry


def require_current(cli, command, entry, digests):
    """A build with the switch must have used the kernels that the command asks for."""
    usage = subprocess.run([cli, "serve", "--help"], capture_output=True, text=True, encoding="utf8", check=True).stdout
    if "--q8-prompt" in usage:
        kernels = "q8" if "--q8-prompt" in command else "fp16"
        if digests != expected(entry, kernels)["digests"]:
            raise ValueError(f"not the answers of the {kernels} prompt kernels")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("cli", "model", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--control", type=Path, help="also compare a same-session result.json")
    args = parser.parse_args()
    suite = load_suite()
    pinned = json.loads((ROOT / "baseline.json").read_bytes())
    manifest = model_id(args.model)
    if manifest not in pinned:
        parser.error("unknown pack manifest, use the exact baseline pack or a new series")
    reference = automatic(pinned[manifest])
    print(f'{suite["suite"]} / {reference["pack"]} / ctx {suite["ctx"]} / automatic MTP-2')
    args.ctx, args.automatic = suite["ctx"], True
    args.cli, args.model = args.cli.resolve(strict=True), args.model.resolve(strict=True)
    args.out.mkdir(parents=True, exist_ok=False)
    os.environ.update(LOCALAPPDATA=str(args.out.resolve()), PATH=os.environ["SYSTEMROOT"] + "/System32")
    for var in ("HIP_PATH", "ROCM_PATH", "VIRTUAL_ENV", "SPUD_API_KEY", "GPU_RESOURCE_CACHE_SIZE"):
        os.environ.pop(var, None)
    requests = [suite["requests"][name] for name in suite["order"]]
    digests, metrics = replay(args, "mtp", requests)
    result = record(suite, args.model, args.cli, args.out / "mtp/worker.log", digests, metrics)
    (args.out / "result.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print("Measured executable", result["executable"])
    print("First long request", result["first_long"])
    print("Reference", reference["executable"])
    compare(result, reference)
    if args.control:
        control = json.loads(args.control.read_bytes())
        print("Same-session control", control["executable"])
        compare(result, control)


if __name__ == "__main__":
    main()
