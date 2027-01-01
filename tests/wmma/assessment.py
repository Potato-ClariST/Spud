"""Evaluate sealed observations only. No selection, tuning, generation or changes to gate state."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean, median, stdev

import numpy as np

from acceptance import check_files, suite
from independent import CATEGORIES, LANGUAGES
from report import load, sha, write

PASS, FAIL, ABSENT = "通過", "失敗", "證據不足"


def verdict(value, bound, lower=False, enough=True):
    if value is None or not math.isfinite(value) or not enough:
        return ABSENT
    return PASS if (value >= bound if lower else value <= bound) else FAIL


def measure(dst, group, metric, base, candidate, value, unit, bound, n, lower=False, enough=True, detail=None):
    dst.append(dict(group=group, metric=metric, baseline=base, candidate=candidate, value=value, unit=unit,
                    direction=">=" if lower else "<=", threshold=bound, n=n,
                    decision=verdict(value, bound, lower, enough), detail=detail))


def relative(a, b):
    return 100*(b-a)/a


def numeric(root, limits, decisions, replay=False):
    if replay:
        from numeric_replay import check_replay
        data = check_replay(root)
    else:
        data = root/"data"
    control, by_lang, layers = [], [], []
    blocks = load(data/"blocks.json")
    for arm in ("trial", "repeat", "serial"):
        score = data/("scores-"+arm+".json")
        if not score.exists():
            continue
        d = load(score)
        n = d["targets"]
        if n != len(blocks)*255 or len(d["rows"]) != n:
            raise ValueError("incomplete numeric replay")
        by_lang = [b["language"] for b in blocks for _ in range(255)]
        r = d.get("routing", {})
        for lang in ("all", *LANGUAGES):
            rows = [v for v,language in zip(d["rows"], by_lang) if lang in ("all",language)]
            bad = sum(v["nonfinite"] for v in rows)
            m = dict(arm=arm, lang=lang, positions=len(rows), nonfinite=bad,
                     logits_identical=d["reference_sha256"] == d["trial_sha256"],
                     baseline_sha256=d["reference_sha256"], candidate_sha256=d["trial_sha256"])
            if not bad and rows:
                for key,fn in (("max_abs",max), ("rel_l2",max), ("cosine",min), ("kl",mean),
                               ("top1",mean), ("top5_overlap",mean)):
                    m[key] = fn(x[key] for x in rows)
                m["reference_ppl"] = math.exp(mean(v["reference_nll"] for v in rows))
                m["trial_ppl"] = math.exp(mean(v["trial_nll"] for v in rows))
                m["ppl_increase_pct"] = relative(m["reference_ppl"], m["trial_ppl"])
            if r and lang == "all":
                m.update(route_top1_pct=r["top1"]*100, route_top8_pct=r["mean_overlap"]*100,
                         same_order_pct=r["exact_order"]*100, same_set_pct=r["exact_set"]*100)
                for i,overlap in enumerate(r["layer_overlap"]):
                    layers.append(dict(arm=arm, layer=i, route_top8_pct=overlap*100, positions=n))
            control.append(m)
    write(root/"balanced-numeric.csv", control)
    write(root/"balanced-routing.csv", layers)
    all_rows = [m for m in control if m["lang"] == "all"]
    check = len(all_rows) == 3 and len({m["baseline_sha256"] for m in all_rows}) == 1
    for lang in ("all", *LANGUAGES):
        row = next((m for m in control if m["arm"] == "trial" and m["lang"] == lang), {})
        n = row.get("positions", 0)
        valid = check and n >= (limits["positions"] if lang == "all" else limits["positions"]/2)
        for key, limit, ref, unit, factor, lower in (
                ("max_abs","max_abs",0,"logit",1,False), ("rel_l2","max_relative_l2",0,"ratio",1,False),
                ("cosine","min_cosine",1,"ratio",1,True), ("kl","max_mean_kl_nat",0,"nat",1,False),
                ("top1","min_top1_pct",100,"%",100,True), ("top5_overlap","min_top5_pct",100,"%",100,True),
                ("nonfinite","max_nan_inf",0,"count",1,False),
                ("route_top1_pct","min_route_top1_pct",100,"%",1,True),
                ("route_top8_pct","min_route_top8_pct",100,"%",1,True)):
            if key.startswith("route") and lang != "all":
                continue
            val = row[key]*factor if key in row else None
            measure(decisions, "numeric-"+lang, key, ref, val, val, unit, limits[limit], n, lower, valid)
        measure(decisions, "numeric-"+lang, "ppl_increase", row.get("reference_ppl"), row.get("trial_ppl"),
                row.get("ppl_increase_pct"), "%", limits["max_ppl_increase_pct"], n, enough=valid)
    measure(decisions, "numeric", "saturation", None, None, None, "pp", limits["max_extra_saturation_pp"], 0,
            detail="正式候選冇逐層飽和計數")
    measure(decisions, "archive", "long_logit_drift", None, None, None, "logit", limits["max_abs"], 0,
            detail="長文只收集完整生成，冇逐段全詞表 logits")


def read_lines(path):
    with path.open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def records(root, group, replacements):
    items = list(read_lines(root/"data"/(group+".jsonl")))
    for arm, label, cases in suite(group, items):
        key = f"{group}-{label}-{arm}"
        folder = root/replacements.get(key, key)
        if folder.parent != root:
            raise ValueError("unexpected run folder")
        if not (folder/"done.json").exists():
            continue
        done = load(folder/"done.json")
        raw = folder/"records.jsonl"
        if (done["requests"] != len(cases) or done["records_sha256"] != sha(raw)
                or done["dispatched"] != (["verify"] if arm == "verify" else [])):
            raise ValueError("unverified session "+key)
        stream = read_lines(raw)
        if next(stream)["task"] != "warm":
            raise ValueError("missing warmup")
        for v,item in zip(stream,cases,strict=True):
            if v["task"] != item["task"] or v["input_sha256"] != item["input_sha256"]:
                raise ValueError("record does not match the independent input")
            m, t = v["worker"], v["timing"]
            d = m.get("dflash2") or {}
            row = dict(group=group, run=folder.name, arm=arm, label=label, task=v["task"],
                       lang=v["language"], category=v["category"], sample=v["sample"], correct=v["correct"],
                       input_sha256=v["input_sha256"], tokens_sha256=m.get("tokens_sha256"),
                       finish=v["finish"], errors=" | ".join(v["errors"]), start=v["start_unix"],
                       mode=m["speculation"], cached=m["cached"], prompt=m["prompt"], generated=m["generated"],
                       delivered=v["delivered"], prefill_tps=v["reported"].get("prefill_tps"),
                       vram_mib=m["peak_dxgi"]/2**20, ram_mib=m["peak_working_set"]/2**20,
                       swaps=m.get("swaps"), mapped_bytes=m.get("mapped_bytes"),
                       prefill_weight_bytes=(m.get("prefill_stream") or {}).get("weight_bytes"),
                       proposed=d.get("proposed"), accepted=d.get("accepted"), rounds=d.get("rounds"),
                       per_round=v["delivered"]/d["rounds"] if d.get("rounds") else None,
                       draft_s=d.get("draft_s"), verify_s=d.get("verify_s"), catchup_s=d.get("catchup_s"),
                       rollback_s=None, pcie_bytes=None)
            row.update({k:t.get(k) for k in ("decode_tps","wall_s","ttft_s","p50_ms","p95_ms","p99_ms")})
            if group == "speed":
                arrivals = t["arrivals"]
                if all(str(i) in arrivals for i in range(1,257)):
                    row["gaps"] = [1000*(arrivals[str(i+1)]-arrivals[str(i)]) for i in range(1,256)]
                else:
                    row["gaps"] = []
            yield row


def populations(rows):
    pairs = defaultdict(dict)
    for row in rows:
        pair = pairs[(row["label"] if row["group"] == "speed" else "",row["task"])]
        if row["arm"] in pair:
            raise ValueError("repeated sample")
        pair[row["arm"]] = row
    return list(pairs.values())


def paired(pool, arm="base", other="verify"):
    return [(p[arm],p[other]) for p in pool if arm in p and other in p and
            p[arm]["input_sha256"] == p[other]["input_sha256"] and
            not (p[arm]["errors"] or p[other]["errors"])]


def acceptance_rate(pairs, group, limits, decisions):
    total, rate = [], []
    for j in (0,1):
        n = sum(p[j]["proposed"] or 0 for p in pairs)
        total.append(n)
        rate.append(100*sum(p[j]["accepted"] or 0 for p in pairs)/n if n else None)
    drop = rate[0]-rate[1] if all(total) else None
    measure(decisions,group,"acceptance_drop",*rate,drop,"pp",limits["acceptance_drop_pp"],
            min(total),enough=min(total)>=limits["minimum_proposals"],detail=f"{total[0]} / {total[1]} 次提議")


def quality(rows, limits, decisions):
    pool = populations(rows)
    for cat in CATEGORIES:
        for sample in (False,True):
            for lang in ("all",*LANGUAGES):
                pairs = [(a,b) for a,b in paired(pool) if a["category"] == cat and
                         a["sample"] == sample and lang in ("all",a["lang"])]
                group = f"{cat}-{'sample' if sample else 'greedy'}-{lang}"
                n = len(pairs)
                a,b = [100*mean(p[j]["correct"] for p in pairs) if n else None for j in (0,1)]
                target = limits["minimum_each_task_each_mode"]/(1 if lang=="all" else 2)
                measure(decisions,group,"accuracy_drop",a,b,a-b if n else None,"pp",limits["task_drop_pp"],n,
                        enough=n >= target)
                if lang == "all":
                    acceptance_rate(pairs,group,limits,decisions)
    for ref in ("plain","base"):
        for arm in (("base","verify") if ref == "plain" else ("verify",)):
            pairs = [(a,b) for a,b in paired(pool,ref,arm) if not a["sample"]]
            # Incomplete output cannot satisfy full ID equality, even with matching hashes.
            exact = sum(a["tokens_sha256"] == b["tokens_sha256"] and a["finish"] == b["finish"]
                        and a["finish"] in ("stop","tool_calls") for a,b in pairs)
            val = 100*exact/len(pairs) if pairs else None
            measure(decisions,ref+"-"+arm,"greedy_exact",100,val,val,"%",limits["greedy_exact_pct"],
                    len(pairs),True,len(pairs)>=limits["minimum_greedy_pairs"],f"{exact} / {len(pairs)}")


def archive(rows, limits, decisions):
    pairs = [(a,b) for a,b in paired(populations(rows)) if a["prompt"]>=limits["minimum_long_prompt"]]
    a,b = [100*mean(p[j]["correct"] for p in pairs) if pairs else None for j in (0,1)]
    measure(decisions,"archive","long_exact",a,b,b,"%",limits["long_exact_pct"],len(pairs),
            True,len(pairs)>=limits["minimum_long"])
    acceptance_rate(pairs,"archive",limits,decisions)


def nearest(data, p):
    return sorted(data)[math.ceil(p*len(data)/100)-1] if data else None


def speed(rows, limits, decisions, stats):
    pool = populations(rows)
    grouped = defaultdict(list)
    for a,b in paired(pool):
        if (a["start"] < b["start"]) != bool(int(a["label"].removeprefix("pair")) % 2):
            raise ValueError("pair order mismatch")
        grouped[a["task"]].append((a,b))
    groups = defaultdict(list)
    for name, pairs in grouped.items():
        groups["-".join(name.split("-")[:-1])].extend(pairs)
        for metric in ("prefill_tps","decode_tps","ttft_s","wall_s","p50_ms","p95_ms","p99_ms"):
            valid = [(a,b) for a,b in pairs if a.get(metric) and b.get(metric)]
            if not valid:
                continue
            a,b = [[p[j][metric] for p in valid] for j in (0,1)]
            diff = [y-x for x,y in zip(a,b)]
            delta = [relative(x,y) for x,y in zip(a,b)]
            item = dict(task=name, metric=metric, n=len(a), prompt=pairs[0][0]["prompt"],
                        pairs=",".join(x["label"] for x,y in valid),
                        delta=json.dumps(diff), delta_pct=json.dumps(delta), median_pct=median(delta))
            for side,vals in (("base",a),("verify",b)):
                item[side+"_median"] = median(vals)
                item[side+"_min"] = min(vals)
                item[side+"_max"] = max(vals)
                item[side+"_cv_pct"] = 100*stdev(vals)/mean(vals) if len(vals)>1 else None
            clear = (len(a) >= limits["ambiguous_pairs"] and (min(diff)>0 or max(diff)<0) and
                     abs(median(delta))>max(item["base_cv_pct"],item["verify_cv_pct"]))
            item["direction"] = ("上升" if median(delta)>0 else "下降") if clear else "未能分辨"
            stats.append(item)
    for bucket in ("222","904"):
        for lang in LANGUAGES:
            group = "speed-"+bucket+"-"+lang
            pairs = groups[group]
            complete = len(pairs) == 8*limits["ambiguous_pairs"]
            for metric, threshold, lower in (("prefill_tps",-limits["regression_pct"],True),
                                             ("decode_tps",limits["decode_gain_pct"],True),
                                             ("ttft_s",limits["regression_pct"],False),
                                             ("wall_s",limits["regression_pct"],False)):
                obs = [s for s in stats if s["task"].startswith(group+"-") and s["metric"]==metric
                       and s["n"]>=limits["ambiguous_pairs"]]
                if len(obs)==8:
                    a,b,c = [median(s[k] for s in obs) for k in ("base_median","verify_median","median_pct")]
                else:
                    a=b=c=None
                measure(decisions,group,metric,a,b,c,"%",threshold,len(pairs),lower,complete,
                        f"{sum(s['direction']=='未能分辨' for s in obs)} / {len(obs)} 題方向未能分辨")
            gaps = [[v for p in pairs for v in p[j]["gaps"]] for j in (0,1)]
            for p in (95,99):
                x,y = [nearest(v,p) for v in gaps]
                count = min(map(len,gaps))
                measure(decisions,group,f"p{p}_ms",x,y,relative(x,y) if x else None,"%",
                        limits[f"p{p}_regression_pct"],count,
                        enough=complete and count>=limits["minimum_gaps"])
            for metric, key in (("vram_mib","extra_vram_mib"),("ram_mib","extra_ram_mib")):
                peaks = [max((p[j][metric] for p in pairs),default=None) for j in (0,1)]
                difference = max((b[metric]-a[metric] for a,b in pairs),default=None)
                measure(decisions,group,metric,*peaks,difference,"MiB",limits[key],len(pairs),
                        enough=complete,detail="各邊峰值同逐對差值最大值")
            acceptance_rate(pairs,group,limits,decisions)
    for phase in ("prefill","decode"):
        measure(decisions,"speed",phase+"_pcie",None,None,None,"%",limits["extra_pcie_pct"],0,
                detail="冇實測 PCIe 計數，mapped bytes 只屬邏輯數量")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("--numeric-replay", action="store_true")
    ap.add_argument("--replacements",type=Path,help="Recorded failed-session retries, never fastest runs")
    args = ap.parse_args()
    root = args.root.resolve()
    check_files(root)
    limits = load(root/"freeze.json")["requirements"]
    replacements = load(args.replacements) if args.replacements else {}
    decisions, stats, observed = [], [], []
    numeric(root, limits, decisions, args.numeric_replay)
    for group,fn in (("quality",quality),("archive",archive),("speed",speed)):
        rows = list(records(root, group, replacements))
        observed.extend({k:v for k,v in r.items() if k != "gaps"} for r in rows)
        if group == "speed":
            speed(rows, limits, decisions, stats)
        else:
            fn(rows, limits, decisions)
        print(group, len(rows), "invalid", sum(bool(r["errors"]) for r in rows))
    write(root/"balanced-observations.csv",observed)
    write(root/"balanced-pairs.csv",stats)
    write(root/"balanced-decisions.csv",decisions)
    for status in (FAIL,ABSENT,PASS):
        print(status,sum(v["decision"]==status for v in decisions))


if __name__ == "__main__":
    main()
