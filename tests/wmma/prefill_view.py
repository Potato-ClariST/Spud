"""Produce a self-contained local reader from labelled results, without model paths or prompts."""
import argparse
import csv
import json
from pathlib import Path


def read(path):
    with path.open(encoding="utf-8-sig") as src:
        yield from csv.DictReader(src)


def num(x):
    return None if x in ("","N/A",None) else float(x)


def dispatch_labels(lab):
    if not all((lab/f).is_file() for f in ("speed-runs.csv","trace-runs.csv")):
        return {}
    calls={}
    for r in read(lab/"trace-runs.csv"):
        if r["arm"]=="C" and int(r["pairs"])>0:
            calls.setdefault(int(r["t"]),set()).add(r["kernel"])
    labels={}
    for r in read(lab/"speed-runs.csv"):
        if r["variant"]!="C" or r["task"] in ("session","warm"):
            continue
        # Only describe the single-tile launches in the separate trace.
        names=calls.get(int(r["prompt"])-1,set())
        if names:
            hits=[label for code,label in (("10","XXS"),("12","S")) if "input_fast_"+code in names]
            labels[r["task"]]="INT8 "+" + ".join(hits) if hits else "FP16"
    return labels


def full_trace(lab):
    path=lab/"full-trace.csv"
    if not path.is_file():
        return []
    inputs={(r["task"],r["input_sha256"],int(r["prompt"])) for r in read(lab/"speed-runs.csv")
            if r["variant"]=="C" and r["task"] not in ("warm","session")}
    rows=[r for r in read(path) if r["task"]!="warm"]
    if len(rows)!=len(inputs) or {(r["task"],r["input_sha256"],int(r["prompt"])) for r in rows}!=inputs:
        raise ValueError("trace input mismatch")
    return [dict(task=r["task"],n=int(r["prompt"]),tiles=r["tiles"],pairs=int(r["direct_pairs"]),
                 total=int(r["iq3_pairs"]),pack=int(r["pack"]),reuse=int(r["reuse"]),
                 same=r["same_ids"]=="True") for r in rows]


def contrasts(repaired,group,preview):
    direct=group=="direct"
    reports=repaired.parent/"direct" if direct else repaired/"reports"
    label="speed" if direct else group
    path=reports/(label+"-summary.csv")
    if preview and not path.is_file():
        return []
    pairs=list(read(reports/(label+"-pairs.csv")))
    rounds=6 if group=="fixed" else 4
    metrics=("prefill_tps","decode_tps","ttft_s","wall_s","p50_ms","p95_ms","p99_ms")
    rows=[]
    for r in read(path):
        metric=r["metric"]
        if metric not in metrics:
            continue
        values={"AB":[],"BA":[]}
        for p in pairs:
            if p["contrast"]!=r["contrast"] or p["task"]!=r["task"] or p["status"]!="recorded":
                continue
            delta=num(p.get(metric+"_pct"))
            if delta is not None:
                values[p["order"]].append(delta)
        ab,ba=values.values()
        confirmed=(len(ab)==len(ba)==rounds//2 and max(min(ab),min(ba))<=min(max(ab),max(ba)))
        rows.append(dict(group=group,pair=r["contrast"],task=r["task"],n=int(r["valid"]),ids=int(r["same_ids"]),
                         m=metric,a=num(r["a_median"]),b=num(r["b_median"]),x=num(r["pct_median"]),
                         lo=num(r["pct_min"]),hi=num(r["pct_max"]),ab=num(r.get("AB_pct")),ba=num(r.get("BA_pct")),
                         overlap=confirmed))
    count=9 if direct else 7
    if not preview and (len(rows)!=3*count*len(metrics) or len(pairs)!=rounds*3*count or
                        any(x["n"]!=rounds or x["x"] is None for x in rows)):
        raise ValueError("incomplete repair comparison "+group)
    return rows


def build(root,path,preview):
    lab=root/"overlap"
    data=lab/"results"
    fields="prompt delivered prefill_tps decode_tps ttft_s wall_s p50_ms p95_ms p99_ms acceptance proposed accepted delivered_per_round peak_dxgi peak_working_set prefill_weight_bytes resident_pair_fraction_est draft_s verify_s sclk_mhz_median power_median temp_max".split()
    rows=[]
    for x in read(data/"layers-runs.csv"):
        if x["task"] in ("warm","session"):
            continue
        row={k:num(x.get(k)) for k in fields}
        row.update(task=x["task"],v=x["variant"],b=int(x["pair"]),ok=x["status"]=="recorded")
        rows.append(row)
    pairs=[dict(v=x["variant"],b=int(x["pair"]),order=x["order"],task=x["task"],
                valid=x["status"]=="recorded",ids=x.get("same_ids")=="True")
           for x in read(data/"layers-pairs.csv")]
    if len({(x["v"],x["b"],x["task"]) for x in rows})!=len(rows):
        raise ValueError("duplicate raw row")
    if not preview and (len(rows)!=210 or len(pairs)!=168 or
                        not all(r["ok"] for r in rows) or not all(p["valid"] for p in pairs)):
        raise ValueError("review incomplete fixed matrix before generating a final report")
    audit=[dict(v=x["variant"],task=x["task"],m=x["metric"],ab=num(x["AB_pct"]),ba=num(x["BA_pct"]),
                overlap=x["range_overlap"]=="True",ok=x["status"]=="recorded")
           for x in read(lab/"order-review/order.csv")]
    kernels=[]
    for r in read(lab/"check-linked/batches.csv"):
        if r["mode"] in ("iq_lut","iq_wide","header"):
            kernels.append(dict(mode=r["mode"],fmt=r["fmt"],n=int(r["t"]),layer=int(r["layer"]),
                x=num(r["vs_fp"]),lo=num(r["min_vs_fp"]),hi=num(r["max_vs_fp"]),
                us=num(r["us"]),rounds=json.loads(r["trials_us"])))
    routes=[]
    for v,dirname in (("full","full"),("iq3s","iq3s"),("tail","late"),("last","last")):
        for r in read(lab/dirname/"summary.csv"):
            routes.append(dict(v=v,n=int(r["input_tokens"]),top=num(r["top1_exact"]),
                set=num(r["set_exact"]),rank=num(r["ordered_exact"]),overlap=num(r["overlap"]),
                end=num(r["x_rel_l2_last"])))
    teacher=[]
    if (lab/"teacher.csv").exists():
        for r in read(lab/"teacher.csv"):
            teacher.append(dict(v=r["variant"],top=num(r["top1_mean"]),ppl=num(r["ppl"]),
                                base=num(r["ppl_fp"]),kl=num(r["kl_mean"]),worst=num(r["rel_l2_max"])))
    repaired=root/"iqfix"
    fixes=[]
    detail=[]
    choose={}
    if (repaired/"reports/fixed-summary.csv").is_file():
        fixes=contrasts(repaired,"fixed",preview)+contrasts(repaired,"gs",preview)
        choose=json.loads((repaired/"choice.json").read_text(encoding="utf8"))
        for r in read(repaired/"fair-linked/fair.csv"):
            if r["stage"]!="complete":
                continue
            fmt=r["fmt"]
            if r["mode"]!=choose["int8"]["selected"]:
                continue
            f="vs_fp_"+choose[fmt]["selected"]
            detail.append(dict(fmt=fmt,layer=int(r["layer"]),t=int(r["t"]),split=r["split"],
                               x=num(r[f]),lo=num(r[f+"_min"]),hi=num(r[f+"_max"]),original=num(r["vs_fp"]),
                               masked=num(r["skip_fraction"])))
        if not preview and len(detail)!=24:
            raise ValueError("incomplete repair comparison")
    if not preview and (not fixes or len(teacher)!=7):
        raise ValueError("review missing teacher-forcing or repair data")
    direct=contrasts(repaired,"direct",preview)
    l0=[]
    for r in read(repaired/"last-ops/challenge.csv"):
        if r["mode"] in ("fp","fixed"):
            continue
        l0.append(dict(fmt=r["fmt"],layer=int(r["layer"]),t=int(r["t"]),split=r["split"],mode=r["mode"],
                       stage=r["stage"],x=num(r["vs_fixed"]),lo=num(r["vs_fixed_min"]),hi=num(r["vs_fixed_max"])))
    file=root/"direct/replay/linked.csv"
    if file.is_file():
        for r in read(file):
            l0.append(dict(fmt=r["fmt"],layer=int(r["layer"]),t=int(r["t"]),split=r["split"],
                           mode="linked",stage="complete",x=num(r["vs_fixed"]),lo=num(r["min_ratio"]),hi=num(r["max_ratio"])))
    if not preview and len(l0)!=24*(2*6+1):
        raise ValueError("check input layout and linked capture coverage")
    report=dict(runs=rows,pairs=pairs,kernels=kernels,routes=routes,teacher=teacher,preview=preview,
                audit=audit,fixes=fixes,detail=detail,choice=choose,direct=direct,l0=l0,
                dispatch=dispatch_labels(root/"direct"),fullTrace=full_trace(root/"direct"))
    code=json.dumps(report,separators=(",",":"),allow_nan=False).replace("<",r"\u003c")
    template=Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    if template.count("/*DATA*/null")!=1:
        raise ValueError("data marker")
    path.write_text(template.replace("/*DATA*/null",code),encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--preview",action="store_true")
    a=p.parse_args()
    build(a.root,a.out,a.preview)
