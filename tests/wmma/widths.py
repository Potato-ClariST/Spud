"""Check DFlash2 row histograms and estimate the effect of halving an entire timed phase."""
import argparse
import math
from pathlib import Path

from report import load, write


def widths(d, wall):
    calls, times = d["draft_calls_by_rows"], d["draft_s_by_rows"]
    passes, seconds = d["passes_by_width"], d["verify_s_by_width"]
    if (len(calls) != len(times) or len(calls) != 8 or len(passes) != len(seconds)
            or len(passes) != d["width"] or sum(passes) != d["verify_passes"]
            or sum((i+1)*v for i, v in enumerate(passes)) != d["verified_rows"]
            or sum(calls) > d["rounds"] or sum(times) > d["draft_s"] + 1e-6
            or not math.isclose(sum(seconds), d["verify_s"], abs_tol=1e-6)
            or not all(math.isfinite(v) and v >= 0 for v in (*calls, *passes, *times, *seconds))
            or not wall > 0 or wall < max(d["verify_s"], d["draft_s"])):
        raise ValueError("inconsistent width metrics")
    row = dict(rounds=d["rounds"], draft_calls=sum(calls), verify_passes=sum(passes),
               unbinned_rounds=d["rounds"]-sum(calls), proposed=d["proposed"], accepted=d["accepted"],
               draft_s=d["draft_s"], verify_s=d["verify_s"], wall_s=wall)
    for tag, counts, durations in (("draft", calls, times), ("verify", passes, seconds)):
        for i in range(8):
            row[f"{tag}_n{i+1}"] = counts[i] if i < len(counts) else 0
            row[f"{tag}_s{i+1}"] = durations[i] if i < len(durations) else 0
        for label, duration in (("all", d[tag+"_s"]), ("t8", row[tag+"_s8"])):
            row[f"half_{tag}_{label}_wall_ratio"] = wall/(wall-duration/2)
    return row


def observations(root):
    for meta in sorted(root.glob("v35-*/run.json")):
        info = load(meta)
        if info.get("engine") != "spud" or info.get("expected_mode") != "dflash2":
            continue
        for task in info["tasks"]:
            path = meta.parent/(task+".json")
            if not path.is_file():
                continue
            r = load(path)
            d = r["worker"].get("dflash2")
            if not d or "draft_calls_by_rows" not in d:
                continue
            yield dict(run=meta.parent.name, task=task, input_sha256=r["input_sha256"], prompt=r["prompt"],
                       profile_key=r["profile_key"], exe_sha256=r["exe_sha256"],
                       gpu_experts=r["worker"]["gpu_experts"], cached=r["cached"],
                       output_sha256=r.get("tokens_sha256"), decode_tps=r.get("decode_tps"),
                       exclusion=" | ".join(r["exclusions"]), **widths(d, r["wall_s"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    root = ap.parse_args().root
    write(root/"v35-widths.csv", list(observations(root)))
