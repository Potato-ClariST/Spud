"""Independently recompute IQ L0 paired summaries from archived host timings."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import median, stdev
import sys


def audit(folder):
    done = json.loads((folder / "complete.json").read_text())
    if done["dry_run"]:
        raise ValueError("expected GPU measurements")
    for name, expected in done["hashes"].items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != expected:
            raise ValueError("archive mismatch: " + name)
    plan = json.loads((folder / "plan.json").read_text())
    n = plan["rounds"]
    if n < 2 or n % 2:
        raise ValueError("need balanced paired rounds")
    modules = {Path(k.replace("\\", "/")).name: v for k, v in plan["modules"].items()}
    stages = ("matrix", "pack_matrix") if plan["include_pack"] else ("matrix",)
    keys = {(p["case"], p["t"], s, m) for p in plan["cases"] for s in stages for m in p["launches"]}
    data = {k: [] for k in keys}
    outputs = {}
    with (folder / "runs.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            if r["phase"] == "pack_check":
                continue
            case = r["case"], r["t"]
            digest = r["input_sha256"], r["weight_sha256"], r["output_sha256"]
            if (r["status"] != "recorded" or not r["bitwise"] or not r["guard_ok"]
                    or r["checked"] != r["t"] * r["rows"] or outputs.setdefault(case, digest) != digest):
                raise ValueError(("output validation", case))
            if r["phase"] == "first_use":
                continue
            seq = r["sequence"]
            mode = r["mode"]
            if r["phase"] != "paired" or seq[r["position"]] != mode:
                raise ValueError(("phase or order", case))
            obs = data[(*case, r["stage"], mode)]
            t = r["timing"]
            us = median(v["host_us"] for v in t["times"])
            if len(t["times"]) != 3 or us != t["host_us"] or r["round"] != len(obs) + 1:
                raise ValueError(("invalid timing", case))
            if len(obs) % 2 and seq != obs[-1][1][::-1]:
                raise ValueError(("missing reversed order", case))
            obs.append((us, seq))
    with (folder / "summary.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            mode = row["mode"]
            base = row["case"], int(row["t"]), row["stage"]
            key = (*base, mode)
            keys.remove(key)
            reference = data[(*base, "fp")]
            obs = data[key]
            if (len(obs) != n or len(reference) != n or row["module_sha256"] !=
                    modules["quants.hsaco" if mode == "fp" else "iq.hsaco"]):
                raise ValueError(("round count or module mismatch", key))
            ratios, deltas, times, by_order = [], [], [], {"AB": [], "BA": []}
            for (a, seq), (b, order) in zip(reference, obs):
                if seq != order or a <= 0 or b <= 0:
                    raise ValueError(("unpaired inputs", key))
                ratios.append(a / b)
                deltas.append(b - a)
                times.append(b)
                by_order["AB" if seq.index("fp") < seq.index(mode) else "BA"].append(a / b)
            numbers = dict(us=median(times), min_us=min(times), max_us=max(times), sd_us=stdev(times),
                           vs_fp=median(ratios), vs_fp_min=min(ratios), vs_fp_max=max(ratios),
                           vs_fp_sd=stdev(ratios), delta_us_vs_fp=median(deltas))
            if mode != "fp":
                numbers.update(AB_vs_fp=median(by_order["AB"]), BA_vs_fp=median(by_order["BA"]))
            if (any(float(row[k]) != v for k, v in numbers.items())
                    or json.loads(row["vs_fp_trials"]) != ratios or json.loads(row["paired_delta_us"]) != deltas
                    or json.loads(row["trials_us"]) != times or row["output_sha256"] != outputs[base[:2]][2]):
                raise ValueError(("summary mismatch", key))
    if keys or len(data) != done["rows"] or len(outputs) != done["cases"]:
        raise ValueError("incomplete results")
    print(folder.name, len(outputs), "cases,", len(data), "rows,", n, "rounds each")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: check_results.py <run directory> [...]")
    for arg in sys.argv[1:]:
        audit(Path(arg))
