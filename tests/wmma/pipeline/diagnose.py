"""Summarize diagnostic processes only. Never include their timings in paired speed."""
import argparse
from collections import Counter
from pathlib import Path
import re

import measure
from profile_shared import category as shared_category
from replay import load, sha
from report import write
from shared_results import matched, summarize

GROUPS = {
    "q5": {"p16_q5", "p16_q5_full", "q5x_lap"},
    "gqa_tiles": {"gqa8_tile_fast", "gqax_align_deep", "gqax_dense_chain_q"},
    "scan": {"gdn_w12_scan_packed", "gdnx_fac"},
    "conv": {"conv_tile_unit", "convx_stream"},
    "norm_prompt": {"norm_pack_prompt"},
    "hc_up": {"prompt_hc_q8", "hcx_cols"},
    # mmq_q8 also launches for unrelated projections, neither arm gets to drop those.
    "hc_down_and_other_mmq_q8": {"mmq_q8", "hcxd_next"},
    "iq3_gate_up": {"fp_fast_10", "fp_fast_12", "input_fast_10", "input_fast_12",
                    "balanced_inline_10", "balanced_inline_12"},
}
WEIGHTS = ("q5", "hc_up", "hc_down_and_other_mmq_q8", "iq3_gate_up",
           "other_gate_up", "expert_down", "other_projections")


def category(k):
    return next((tag for tag, names in GROUPS.items() if k in names), shared_category(k))


def sessions(folder):
    plan = load(folder/"plan.json")
    for job in plan["jobs"]:
        out = folder/job["label"]
        if load(out/"complete.json")["plan_sha256"] != sha(folder/"plan.json"):
            raise ValueError("schedule changed")
        info = load(out/"run.json")
        if job["settings"] != info["env"] or info["tasks"] != plan["tasks"]:
            raise ValueError(out.name)
        yield out, info


def profile(folder):
    rows, details, hashes = [], [], {}
    for out, info in sessions(folder):
        if "--prefill-costs" not in load(out/"serve-args.json"):
            raise ValueError(out.name)
        for task in info["tasks"][1:]:
            raw = load(out/(task+".json"))
            w = raw["worker"]
            p = w["prefill_costs"]
            if (w["cached"] or raw["exclusions"] or p["rows"] != w["prompt"]-1 or p["invalid_times"]
                    or p["skipped_launches"] or p["windows"] != p["sampled_windows"]):
                raise ValueError((out.name, task))
            key = raw["input_sha256"], raw["exe_sha256"], raw["request_sha256"]
            if hashes.setdefault(task, key) != key:
                raise ValueError("different inputs")
            tag = dict(arm=info["variant"], task=task, prompt=w["prompt"], windows=p["windows"],
                       input_sha256=key[0], exe_sha256=key[1])
            groups = Counter()
            elapsed = w["prompt"] * 1e6 / raw["prefill_tps"]
            for k, v in p["kernels"].items():
                name = category(k)
                groups[name] += v["gpu_us"]
                details.append(dict(tag, kernel=k, group=name, share=v["gpu_us"]/elapsed, **v))
            sums = dict(groups)
            sums["projection_total"] = sum(groups[k] for k in WEIGHTS)
            sums["iq3_incl_pack"] = groups["iq3_gate_up"] + groups["tile_pack_vec"]
            # These are two distinct counterfactuals, using measured times from
            # the same diagnostic request and changing only prefill launches.
            wall = raw["wall_s"] * 1e6
            row = dict(tag, elapsed_us=elapsed, wall_us=wall, mtp_prefill_us=w["mtp"]["prefill_s"]*1e6,
                       timestamped_us=sum(groups.values()), residual_us=elapsed-sum(groups.values()),
                       marker_us=p["marker_us"], instrument_bytes=p["buffer_bytes"],
                       transfer_bytes_logical=w["prefill_stream"]["weight_bytes"], hardware_pcie_bytes=None,
                       invalid=p["invalid_times"], skipped=p["skipped_launches"])
            for k, v in sums.items():
                row[k+"_us"] = v
                row[k+"_share"] = v/elapsed
                if k in WEIGHTS or k in ("gqa_tiles", "projection_total", "iq3_incl_pack", "scan", "norm_prompt"):
                    row[k+"_2x_bound"] = elapsed / (elapsed - v/2)
                    row[k+"_wall_2x_bound"] = wall / (wall - v/2)
            rows.append(row)
    write(folder/"groups.csv", rows)
    write(folder/"kernels.csv", details)


def trace(folder):
    runs = []
    for out, info in sessions(folder):
        arm = info["variant"]
        log = (out/"live/worker.log").read_text(encoding="utf8", errors="replace")
        segments = re.split(r"(?m)(?=^Prompt \d+, cached )", log)[1:]
        for task, part in zip(info["tasks"], segments, strict=True):
            raw = load(out/(task+".json"))
            if not part.startswith(f"Prompt {raw['prompt']}, cached 0, "):
                raise ValueError(task)
            hits = Counter(re.findall(r'pipeline launched "([^"]+)"', part))
            # i8-prefill launched describes the call site. A replacement takes its place.
            aliases = Counter(re.findall(r'i8-prefill launched "([^"]+)"', part))
            pack = re.findall(r"i8-prefill pack tokens=\d+ bytes=(\d+)", part)
            reuse = part.count("i8-prefill reuse ")
            geom = re.findall(r"i8-prefill geometry (\S+) (\d+) (\d+) .*? (true|false)\s*$", part, re.M)
            ok = [(fmt, int(t), int(n)) for fmt, t, n, active in geom if active == "true"]
            if len(ok) != sum(aliases.values()) or len(ok) != len(pack)+reuse:
                raise ValueError(("geometry", task, len(ok), aliases, len(pack), reuse))
            for suffix in ("10", "12"):
                expected = aliases["input_fast_"+suffix] if arm == "I" else 0
                if hits["balanced_inline_"+suffix] != expected:
                    raise ValueError(("alias", out.name, task))
            excluded = Counter(fmt for fmt, t, n, active in geom if active=="false")
            runs.append(dict(arm=arm, task=task, prompt=raw["prompt"], input_sha256=raw["input_sha256"],
                             iq3_calls=sum(aliases.values()), other_format_calls=excluded["IQ4_XS"],
                             iq3_fallbacks=excluded["IQ3_XXS"] + excluded["IQ3_S"],
                             iq3_pairs=sum(n for fmt, t, n in ok), packs=len(pack), reuse=reuse,
                             pack_bytes=sum(map(int, pack)), **hits))
    write(folder/"dispatch-summary.csv", runs)


def develop(folder):
    rows = [row for out, _ in sessions(folder) for row in measure.collect(out)]
    pairs, records = [], []
    for a, b in ("DI", "FI", "FD"):
        # Use the same matching implementation without joining the formal speed data.
        samples = []
        for row in rows:
            if row["variant"] not in (a, b):
                continue
            order = row["series_order"]
            samples.append(dict(row, stage="speed", side="A" if row["variant"]==a else "B",
                                order="AB" if order.index(a)<order.index(b) else "BA"))
        data = [dict(p, reference=a, trial=b, stage="development") for p in matched(samples)]
        if any(p["status"] != "recorded" for p in data):
            raise ValueError("invalid pair")
        pairs.extend(data)
        for result in summarize(data):
            result.update(reference=a, trial=b, stage="development")
            key = result["metric"]+"_pct"
            ab, ba = ([p[key] for p in data if p["task"]==result["task"] and p["order"]==order
                       and p.get(key) is not None] for order in ("AB", "BA"))
            overlap = len(ab)==len(ba)==2 and min(max(ab),max(ba)) >= max(min(ab),min(ba))
            result["order_overlap"] = overlap
            result["direction"] = result["sign"] if overlap and result["same_ids"]==4 else "insufficient"
            records.append(result)
    write(folder/"pairs.csv", pairs)
    write(folder/"summary.csv", records)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("stages", choices=("costs", "trace", "idev"), nargs="+")
    a = ap.parse_args()
    for stage in a.stages:
        {"costs": profile, "trace": trace, "idev": develop}[stage](a.folder.resolve()/stage)
