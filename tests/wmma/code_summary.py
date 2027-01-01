"""Pair independent L0 runs and isolate changes in the teacher-forced development replay."""
import argparse
import json
import statistics
from pathlib import Path

from bench import SHAPES, SIZES
from report import dispatch, load, write


def index(path):
    rows = {}
    with path.open(encoding="utf8") as f:
        for line in f:
            m = json.loads(line)
            key = (m["shape"], m["t"], m["mode"])
            if key in rows:
                raise ValueError(f"repeated row {key}")
            if any(m[x] for x in ("nonfinite", "activation_code_mismatch")):
                raise ValueError(f"invalid output {key}")
            if (m["checked"] != min(16, m["t"])*64
                    or m["checked_outputs"] != m["r"]*m["t"]
                    or m["checked_weights"] != m["k"]*64):
                raise ValueError(f"missing checks {key}")
            rows[key] = m
    return rows


def score_l0(folder, forward, reverse, sizes=SIZES, out="code-summary.csv"):
    a, b = [index(folder/(name+".jsonl")) for name in (forward, reverse)]
    if not a or a.keys() != b.keys():
        raise ValueError("mismatched forward/reverse rows")
    expected = {(i,t) for i, (_, tensor) in enumerate(SHAPES) for t in sizes
                if t <= 16 or tensor != "output.weight"}
    for arm in ("e4", "i8"):
        if {(i,t) for i,t,m in a if m == arm} != expected:
            raise ValueError(f"missing {arm} measurement")
    result = []
    for key in sorted(a):
        i,t,mode = key
        rows = [a[key], b[key]]
        fixed = ("model", "shape", "fmt", "t", "r", "k", "tensor", "mode", "input_sha256",
                 "weight_sha256", "checked_weights", "weight_code_abs_max", "weight_e4_changed",
                 "checked_activation", "activation_e4_changed", "checked", "checked_outputs",
                 "nonfinite", "offset_nonzero", "activation_code_mismatch", "activation_code_abs_max",
                 "scratch_bytes", "blocks_per_cu", "sum_double_round_changes")
        if any(a[key][k] != b[key][k] for k in fixed) or a[key]["resource"] != b[key]["resource"]:
            raise ValueError(f"different input or kernel across runs {key}")
        if any(a[key][k] != a[i,t,"i8"][k] for k in ("weight_sha256", "input_sha256")):
            raise ValueError(f"different inputs across modes {key}")
        r = {k: a[key][k] for k in fixed}
        r.update(a[key]["resource"])
        for k in ("weight_max_abs", "activation_q8_rel_l2", "max_abs_q8", "rel_l2_q8",
                  "oracle_l2", "rel_l2_original", "q8_only_l2", "q8_fp32_l2", "different_from_int8", "int8_vs_exact_e4"):
            r[k] = max(v[k] for v in rows)
        r["cosine_q8"] = min(v["cosine_q8"] for v in rows)
        r["logical_gb_s"] = statistics.median(v["logical_gb_s"] for v in rows)
        for name in ("pack", "solo", "full"):
            host = [v[name]["host_us"] for v in rows]
            r[name+"_us_fwd"], r[name+"_us_rev"] = host
            r[name+"_us"] = statistics.median(host)
            if name != "pack":
                for other in ("mmvq", "i8"):
                    ref = (i,t,other)
                    if ref in a:
                        ratio = [g[ref][name]["host_us"]/v for g,v in zip((a,b),host)]
                        r[name+"_vs_"+other] = statistics.median(ratio)
                        r[name+"_min_vs_"+other] = min(ratio)
                        r[name+"_max_vs_"+other] = max(ratio)
        result.append(r)
    write(folder/out, result)
    print("paired kernel measurements", len(result), "distinct shapes/T", len(expected))
    for mode in ("i8", "ds", "e4", "mmvq", "w", "x", "both"):
        group = [r for r in result if r["mode"] == mode]
        print(mode, len(group), "max L2 vs Q8", max(r["rel_l2_q8"] for r in group),
              "max L2 vs own oracle", max(r["oracle_l2"] for r in group),
              "different vs i8", sum(r["different_from_int8"] for r in group))


def diagnostic(folder):
    rows, layers = [], []
    for file in sorted(folder.glob("scores-*.json")):
        arm = file.stem.removeprefix("scores-")
        d = load(file)
        name = arm.removeprefix("forced-")
        log = (folder/(arm+".log")).read_text(encoding="utf8", errors="replace")
        if "1 passed" not in log or (name == "base" and "WMMA trial dispatch" in log):
            raise ValueError(f"unexpected baseline or failed run {arm}")
        activity = None
        if name != "base":
            state = dispatch(dict(window_fp8="verify", code_probe=name), log)
            if not state["dispatch_confirmed"]:
                raise ValueError(f"wrong kernel {arm}")
            activity = state["dispatch_kernels"]
        m = d["routing"]
        if arm.startswith("forced-") and (m["reference_sha256"] != m["trial_sha256"] or m["exact_order"] != 1):
            raise ValueError(f"route choice differs under replay {arm}")
        r = dict(arm=arm, fixed_ids=arm.startswith("forced-"), kernel=activity, positions=d["targets"],
                 nonfinite=d["nonfinite"], reference_sha256=d["reference_sha256"], trial_sha256=d["trial_sha256"],
                 same_logits=d["trial_sha256"] == d["reference_sha256"],
                 route_top1_pct=100*m["top1"], route_top8_pct=100*m["mean_overlap"],
                 route_same_set_pct=100*m["exact_set"], route_same_order_pct=100*m["exact_order"])
        if not d["nonfinite"]:
            r.update(max_abs=d["max_abs"]["max"], max_rel_l2=d["rel_l2"]["max"],
                     min_cosine=d["cosine"]["min"], mean_kl=d["kl"]["mean"],
                     top1_pct=100*d["top1"]["mean"], top5_pct=100*d["top5_overlap"]["mean"],
                     base_ppl=d["reference_ppl"], ppl=d["trial_ppl"],
                     ppl_pct=100*(d["trial_ppl"]/d["reference_ppl"]-1))
        for layer, v in enumerate(m["layer_overlap"]):
            layers.append(dict(arm=arm, layer=layer, route_top8_pct=100*v, positions=d["targets"]))
        rows.append(r)
        print(arm, r["route_top8_pct"], r.get("max_rel_l2"), r.get("mean_kl"))
    if not rows or len({r["reference_sha256"] for r in rows}) != 1:
        raise ValueError("missing replay or inconsistent reference")
    write(folder/"code-quality.csv", rows)
    write(folder/"code-layers.csv", layers)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--forward", default="forward")
    ap.add_argument("--reverse", default="reverse")
    ap.add_argument("--diagnostic", action="store_true")
    ap.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    ap.add_argument("--out", default="code-summary.csv")
    args = ap.parse_args()
    if args.diagnostic:
        diagnostic(args.folder)
    else:
        score_l0(args.folder, args.forward, args.reverse, args.sizes, args.out)
