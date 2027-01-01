"""Report elapsed GPU intervals, not hardware counters or allocation of time inside a fused kernel."""
import argparse
import csv
import json
from pathlib import Path
import re


def category(symbol):
    if symbol.startswith(("p16_gate_up_", "p16_down_", "p16_expert")):
        return "experts"
    if symbol.startswith(("mmq_", "mmvq_", "p16_q", "p16_any_", "p16_iq", "project_wmma",
                          "project_tile", "project_q", "project_short", "prompt_hc_q", "index_scores_wmma")):
        return "matrix"
    if symbol.startswith(("gqa", "store_kv", "select_pages", "rotate", "op_attn_")):
        return "attention"
    if symbol.startswith(("norm", "pack_", "p16_pack")):
        return "pack_norm"
    if "wait" in symbol:
        return "wait"
    return "other"


def write(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf8") as dst:
        writer = csv.DictWriter(dst, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def summarize(folder):
    totals, kernels = [], []
    for path in sorted(folder.glob("costs-*/probe.json")):
        name = path.parent.name.removeprefix("costs-")
        m = json.loads(path.read_text())["worker"]
        p = m["prefill_costs"]
        if p["skipped_launches"] or p["invalid_times"] or m["cached"] or p["rows"] != m["prompt"]-1:
            raise ValueError(f"unreliable {path}")
        elapsed = m["ttft_s"]
        groups = dict.fromkeys(("experts", "matrix", "attention", "pack_norm", "wait", "other"), 0.)
        for symbol, item in p["kernels"].items():
            seconds = item["gpu_us"]/1e6
            groups[category(symbol)] += seconds
            kernels.append(dict(name=name, category=category(symbol), symbol=symbol, calls=item["calls"],
                                gpu_us=item["gpu_us"], pct_ttft=100*seconds/elapsed))
        matrix = groups["experts"]+groups["matrix"]
        if matrix > elapsed:
            raise ValueError("overlap in matrix attribution")
        fraction = matrix/elapsed
        totals.append(dict(name=name, prompt=m["prompt"], sampled=p["rows"], ttft_s=elapsed,
                           launches=sum(x["calls"] for x in p["kernels"].values()),
                           intervals_s=sum(groups.values()), **{k+"_s": v for k, v in groups.items()},
                           attributed_pct=100*fraction, optimistic_ratio=1/(1-fraction/2),
                           implied_ttft_s=elapsed-matrix/2))
    write(folder/"intervals.csv", kernels)
    write(folder/"bounds.csv", totals)
    return totals


def verify_category(name):
    if name.startswith(("window_gu_", "window_down_")):
        return "experts"
    if name.startswith(("window_q", "window_iq", "project_short")):
        return "matrix"
    return category(name)


def dense_profile(folder):
    records, groups = [], []
    for path in sorted(folder.glob("muse-cost-*.log")):
        text = path.read_text(encoding="utf8", errors="replace")
        if "1 passed" not in text:
            continue
        costs = [json.loads(line[6:]) for line in text.splitlines() if line.startswith("COSTS ")]
        times = {(half, timed): float(value) for half, timed, value in
                 re.findall(r"fp16=(true|false) probed=(true|false) ([0-9.]+) s", text)}
        if len(times) != 4 or len(costs) != 2:
            raise ValueError(f"incomplete dense profile {path}")
        for half, v in zip(("false", "true"), costs):
            row = dict(run=path.stem, fp16=half, rows=v["rows"], total_s=times[half, "false"],
                       profiled_s=times[half, "true"], windows=v["windows"], invalid_times=v["invalid_times"],
                       skipped_launches=v["skipped_launches"])
            matrix = 0.
            for symbol, item in v["kernels"].items():
                group = category(symbol)
                if group == "matrix":
                    matrix += item["gpu_us"]/1e6
                records.append(dict(run=path.stem, fp16=half, symbol=symbol, category=group,
                                    calls=item["calls"], gpu_us=item["gpu_us"]))
            valid = not v["invalid_times"] and not v["skipped_launches"] and v["sampled_windows"] == v["windows"]
            groups.append(dict(row, valid=valid, matrix_s=matrix if valid else "N/A",
                               partial_ratio=1/(1-.5*matrix/row["profiled_s"]) if valid else "N/A"))
    write(folder/"muse-kernels.csv", records)
    write(folder/"muse-profile.csv", groups)


def profile(folder):
    sampled, breakdown, kernels = [], [], []
    for session in sorted(folder.glob("*/run.json")):
        root = session.parent
        if not (root/"elapsed.json").exists():
            continue
        for task in ("2k", "8k"):
            path = root/(task+".json")
            if not path.exists():
                continue
            row = json.loads(path.read_text(encoding="utf8"))
            m = row.get("worker") or {}
            v, b = m.get("verify_costs"), m.get("breakdown")
            if not v and not (b and b.get("enabled")):
                continue
            if row["exclusions"] or m["cached"]:
                continue
            base = dict(run=root.name, task=task, prompt=m["prompt"], generated=m["generated"],
                        mode=m["speculation"], ttft_s=m["ttft_s"], total_s=m["total_s"])
            if b and b.get("enabled"):
                # The synchronized layer intervals span prefill and generation.
                # Draft and verify wall times overlap these intervals.
                matrix = b["moe_s"] + b["shared_dense_s"]
                breakdown.append(dict(base, **b, moe_shared_pct=matrix*100/m["total_s"],
                                      partial_ratio=1/(1-.5*matrix/m["total_s"])))
            if not v or not v["sampled_windows"]:
                continue
            valid = not v["invalid_times"] and not v["skipped_launches"]
            elapsed = sum(item["gpu_us"] for item in v["kernels"].values())
            groups = dict.fromkeys(("experts", "matrix", "attention", "pack_norm", "wait", "other"), 0.)
            for symbol, item in v["kernels"].items():
                key = verify_category(symbol)
                groups[key] += item["gpu_us"]
                kernels.append(dict(run=root.name, task=task, valid=valid, symbol=symbol, category=key,
                                    calls=item["calls"], gpu_us=item["gpu_us"]))
            fraction = (groups["experts"] + groups["matrix"])/elapsed if elapsed else 0.
            counters = {k: x for k, x in v.items() if isinstance(x, (int, float))}
            sampled.append(dict(base, **counters, **{k+"_us": x for k, x in groups.items()},
                                launches=sum(item["calls"] for item in v["kernels"].values()),
                                sample_device_us=elapsed, valid=valid,
                                sample_matrix_pct=fraction*100 if valid else "N/A",
                                sample_ratio=1/(1-fraction/2) if valid else "N/A"))
    write(folder/"verify.csv", sampled)
    write(folder/"verify-kernels.csv", kernels)
    write(folder/"nano-profile.csv", breakdown)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    folder = ap.parse_args().root
    profile(folder)
    dense_profile(folder)
    for row in summarize(folder):
        print(row["name"], "expert, matrix, attention, total, ratio",
              *(round(row[k], 4) for k in ("experts_s", "matrix_s", "attention_s", "ttft_s", "optimistic_ratio")))
