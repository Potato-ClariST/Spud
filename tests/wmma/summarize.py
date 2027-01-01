"""Aggregate two independent L0 sweeps without treating individual launches as runs."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median

from bench import SHAPES


def load_pair(folder):
    data = defaultdict(dict)
    for run in ("forward", "reverse"):
        with (folder/(run+".jsonl")).open() as f:
            for line in f:
                x = json.loads(line)
                key = x["shape"], x["t"], x["mode"]
                if run in data[key]:
                    raise ValueError(f"Repeated sample {run} {key}")
                data[key][run] = x
    if not data or any(len(d) != 2 for d in data.values()):
        raise ValueError("Incomplete sweeps")
    return data


def summary(data):
    for (shape, t, mode), pair in sorted(data.items()):
        a, b = pair["forward"], pair["reverse"]
        identity = ("input_sha256", "fmt", "r", "k", "kernels", "scratch", "resources",
                    "max_abs", "rel_l2", "cosine", "nonfinite", "sampled_row_nonfinite")
        if any(a.get(k) != b.get(k) for k in identity):
            raise ValueError(f"Sweep mismatch {shape, t, mode}")
        key, tensor = SHAPES[shape]
        res = a["resources"]
        wall = [x["host_us"] for x in pair.values()]
        events = [x["event_us"] for x in pair.values()]
        ref = data.get((shape, t, "p16"))
        ratio = [ref[name]["host_us"]/x["host_us"] if ref else None for name, x in pair.items()]
        if mode.startswith(("prep-", "act-", "pure-")):
            ratio = [None, None]
        row = dict(shape=shape, model=key, tensor=tensor, fmt=a["fmt"], t=t, r=a["r"], k=a["k"],
                   mode=mode, forward_us=wall[0], reverse_us=wall[1], host_median_us=median(wall),
                   event_median_us=median(events) if all(events) else None,
                   p16_ratio_forward=ratio[0], p16_ratio_reverse=ratio[1],
                   scratch_bytes=a["scratch"], logical_gb_s=median(x["logical_GB_s"] for x in pair.values())
                   if a.get("logical_GB_s") else None,
                   vgpr=res.get("vgpr_count"), spills=res.get("vgpr_spill_count"),
                   private_bytes=res.get("private_segment_fixed_size"), lds=res.get("group_segment_fixed_size"),
                   max_blocks_per_cu=a["blocks_per_cu"], input_sha256=a["input_sha256"],
                   fp32_rel_l2=a["ref"].get("rel_l2"))
        for key in ("max_abs", "rel_l2", "cosine", "checked", "nonfinite", "sampled_row_nonfinite",
                    "clipped_x", "checked_x", "clipped_w", "checked_w"):
            row[key] = a.get(key)
        yield row


def write(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: "N/A" if x is None else x for k, x in row.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", type=Path)
    args = ap.parse_args()
    rows = list(summary(load_pair(args.path)))
    write(args.path/"summary.csv", rows)
    print(len(rows), "pairs,", sum(r["event_median_us"] is None for r in rows), "unusable events")
    for mode in ("p16", "p16-narrow", "mmvq", "window-e4", "reg-f16", "reg-fp8", "static-fp8", "dynamic-fp8",
                 "repack-fp8", "repack-bf8", "repack-i8"):
        subset = [r for r in rows if r["mode"] == mode]
        if not subset:
            continue
        l2 = [r["rel_l2"] for r in subset if r["rel_l2"] is not None]
        print(mode, "groups", len(subset), "median/max relative L2", median(l2), max(l2),
              "nonfinite", sum(r["sampled_row_nonfinite"] for r in subset))


if __name__ == "__main__":
    main()
