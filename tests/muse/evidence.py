"""Summarize local runs without recording paths, prompts or generated text."""
import argparse
import hashlib
import json
import re
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_bytes())


def text(path):
    return path.read_text(encoding="utf8", errors="replace")


def loss_sample(base, log, name, count):
    stock = float(re.search(r"Final estimate: PPL = ([0-9.]+)", text(base/"stock.log"))[1])
    loss = re.search(r"likelihood sample.tokens targets=(\d+) nll=[0-9.]+ ppl=([0-9.]+)", text(log))
    actual = float(loss[2])
    if int(loss[1]) != count or actual <= 0:
        raise ValueError("incorrect scoring mask")
    return dict(mode=name, corpus_sha256=hashlib.sha256((base/"corpus.txt").read_bytes()).hexdigest(),
                targets=count, stock_ppl=stock, ppl=actual, delta_percent=round(100*(actual/stock-1), 5))


def panel(baseline, checks):
    tasks = {}
    if len(checks) != 8 or checks.keys() != baseline.keys():
        raise ValueError("incomplete quality runs")
    for key, record in checks.items():
        b = baseline[key]
        if record["prompt_tokens"] != b["prompt_tokens"]:
            raise ValueError("different prompt lengths")
        tasks[key] = {"input": record["prompt_tokens"], "pass": record["pass_exact"],
                      "stock_pass": b["pass_exact"], "same_answer": record["sha256"] == b["sha256"],
                      "generated": record["generated"], "stock_generated": b["generated"],
                      "finish": record["finish"], "stock_finish": b["finish"]}
    return tasks


def summary(directory, production):
    continuous = directory/"continuous"
    scores = [loss_sample(directory, production/"spud.log", "interleaved_decode", 510),
              loss_sample(directory, directory/"batch.log", "interleaved_batch", 510),
              loss_sample(continuous, continuous/"spud.log", "continuous_batch", 1530)]
    if (directory/"sample.tokens").read_bytes() != (production/"sample.tokens").read_bytes():
        raise ValueError("scoring IDs changed")
    baseline = read(directory/"quality/quality.json")["stock"]
    checks = read(production/"quality/quality.json")["quantized"]
    if "retrieval" not in checks and (directory/"retrieval/quality.json").exists():
        checks.update(read(directory/"retrieval/quality.json")["quantized"])
    tasks = {"low_768": panel(baseline, checks)}
    for name in ["direct", "extended"]:
        file = directory/name/"quality.json"
        if file.exists():
            data = read(file)
            tasks[name] = panel(data["stock"], data["quantized"])
    perf = {}
    bench = read(production/"bench/report.json")["runs"]
    for ctx in sorted(set(r["context"] for r in bench)):
        selected = [r for r in bench if r["context"] == ctx]
        rows = [r["measurements"] for r in selected]
        samples = [[round(m["cold"][key], 4) for key in ["prefill_tps", "decode_tps"]] for m in rows]
        perf[ctx] = {"input": rows[0]["cold"]["prompt"], "pairs_prefill_decode": samples,
                     "median_prefill": median(r[0] for r in samples),
                     "median_decode": median(r[1] for r in samples),
                     "gpu_allocated": rows[0]["gpu_allocated"], "host_reserved": rows[0]["host_reserved"],
                     "peak_local": max(m["cold"]["peaks"]["dxgi_local"] for m in rows)}
    placement = read(directory/"place/placement.json")
    owners = {k: {field: v["startup"][field] for field in ["gpu_allocated", "host_reserved", "weights", "audit"]}
              for k, v in placement.items()}
    if not all(s["audit"] for s in owners.values()):
        raise ValueError("placement audit")
    boundary = text(directory/"check.log").splitlines()
    if not boundary or not all(re.fullmatch(r"(?:cancel, context guard and retry passed|retrieval passed) [0-9]+", s) for s in boundary):
        raise ValueError("incomplete boundary results")
    swaps = read(directory/"mixed/swaps.json")
    if any(r["cached"] != 0 for r in swaps.values()):
        raise ValueError("hot-swap reused a prefix")
    return {"benchmark_binary": bench[0]["binary"], "scores": scores,
            "tasks": tasks, "bench": perf, "placement": owners,
            "boundary": boundary, "swap_first_requests": swaps}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--production", type=Path)
    args = p.parse_args()
    report = summary(args.directory, args.production or args.directory)
    print(json.dumps(report, indent=2, allow_nan=False))
    primary = "extended" if "extended" in report["tasks"] else "low_768"
    passed = sum(row["pass"] for row in report["tasks"][primary].values())
    if abs(report["scores"][-1]["delta_percent"]) > 2 or passed < 5:
        raise SystemExit("integration gate incomplete")


if __name__ == "__main__":
    main()
