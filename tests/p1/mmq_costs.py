"""Summarize the model-free device_mmq_costs test, keeping fences out of wall times."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from allocations import counts, require
from profile_costs import check_times, time_us, totals


def summarize(lines):
    windows = defaultdict(dict)
    profiles = {}
    shapes = set()
    for line in lines:
        _, marker, payload = line.partition("MMQ {")
        if not marker:
            continue
        row = json.loads("{" + payload)
        n = counts(row, "pairs repeat round")
        repeat = n["repeat"]
        require(repeat > 0 and n["pairs"] > 0, "empty workload")
        shapes.add(n["pairs"])
        key = row["gate"], row["down"], row["variant"]
        if row["costs"] is None:
            require(n["round"] not in windows[key], "duplicate window")
            windows[key][n["round"]] = time_us(row["window_us"]) / repeat
            continue
        require(key not in profiles, "duplicate profile")
        ops = []
        for group in row["costs"].values():
            kernels = group["kernels"]
            check_times(group, totals(kernels.values()))
            require(sum(m["launches"] for m in kernels.values()) == group["launches"], "launch mismatch")
            for name, m in kernels.items():
                calls, rem = divmod(counts(m, "launches")["launches"], repeat)
                require(calls > 0 and rem == 0, "invalid repeat count")
                us = (m["submit_us"] + m["sync_us"]) / repeat
                ops.append(dict(kernel=name, launches=calls, mean_us=round(us/calls, 3),
                                total_us=round(us, 3)))
        require(ops, "no kernels")
        profiles[key] = sorted(ops, key=lambda op: -op["total_us"])

    require(len(shapes) == 1 and windows.keys() == profiles.keys(), "missing profile or windows")
    rounds = len(next(iter(windows.values())))
    require(rounds > 0 and all(set(w) == set(range(rounds)) for w in windows.values()), "missing rounds")
    rows = []
    for (gate, down, variant), samples in windows.items():
        ops = profiles[gate, down, variant]
        rows.append(dict(gate=gate, down=down, variant=variant,
                         median_us=round(median(samples.values()), 3),
                         launches=sum(op["launches"] for op in ops), operations=ops))
    return dict(pairs=shapes.pop(), rounds=rounds, results=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = summarize(args.log.read_text(encoding="utf-8-sig").splitlines())
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for row in report["results"]:
        print(row["gate"], row["down"], row["variant"], row["median_us"], "us", row["launches"], "launches")
