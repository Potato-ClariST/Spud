"""Export policy, verification saturation and exploratory measurements."""
from pathlib import Path
import sys
from summarize import compare, load, row, write


def profile(raw, out):
    samples=[]
    for folder in ("verify/1R","dispatch/1D"):
        data=load(raw/folder/"dev.json")
        m=data["worker"]
        v=m["verify_costs"]
        if v["invalid_times"] or v["skipped_launches"]:
            raise ValueError(folder)
        total=sum(k["gpu_us"] for k in v["kernels"].values())
        for name,kernel in v["kernels"].items():
            weight=kernel["gpu_us"]/total
            # Illustrative upper bound with a serial time decomposition.
            # The fraction outside verification includes draft, promotion and refresh.
            fraction=weight*m["mtp"]["verify_s"]/(m["total_s"]-m["ttft_s"])
            samples.append(dict(arm=folder,kernel=name,calls=kernel["calls"],
                **{k:v[k] for k in ("windows","sampled_windows","rows","expert_routes","expert_groups",
                                      "mapped_routes","mapped_groups","logical_bytes","grouped_bytes")},
                relative_kernel_pct=weight*100,us_per_window=kernel["gpu_us"]/v["sampled_windows"],
                estimated_decode_pct=fraction*100,
                **{"upper_gain_pct_at_"+str(p):100*(1/(1-fraction*p/(100+p))-1)
                   for p in (10,25,50,100)}))
    write(out/"profile.csv",samples)


def placements(raw,out):
    data=[]
    for name in ("placement","placement-loan","pin"):
        case=raw/name
        choice=load(case/"candidate.json")
        for obs in load(case/"observations.json"):
            h=obs["health"]
            data.append(dict(trial=name,ctx=choice["ctx"],mode=choice["mode"],
                experts=h["gpu_experts"],selected=h["gpu_experts"]==choice["experts"],
                load_s=h["load_s"],min_gbs=h["min_gpu_gb_s"],margin_mib=h["min_dxgi_margin_mib"],
                slow_bytes=h["slow_bytes"],scans=len(h["scans"]),
                scan_ms=sum(s["elapsed_ms"] for s in h["scans"]),reason=h["rejected"],
                probe_tps=h["decode_tps"]))
    write(out/"placement.csv",data)


def explore(raw,out):
    rows=[]
    for f in sorted(raw.glob("*/plan.json")):
        p=load(f)
        if not p.get("order") or not p.get("complete") or p["suite"] in ("rust","restart"):
            continue
        if not p["unchanged"] or len(p["order"])!=1:
            raise ValueError(f)
        for side in p["order"][0]:
            folder=f.parent/("1"+side)
            for task,_,_ in load(f.parent/"inputs.json")[1:]:
                data=row(folder,task,load(folder/(task+".json")))
                reasons=[]
                if not data["paired_mmq"] or data["vocab"]!="adaptive":
                    reasons.append("draft or paired MMQ mismatch")
                if task=="dev" and data["workspace"]!=8192:
                    reasons.append("workspace mismatch")
                if f.parent.name in ["dispatch","verify"]:
                    reasons.append("profiling only")
                if "--dynamic-experts" in str(p["arms"][side]):
                    reasons.append("dynamic placement")
                if "--no-profile" in p["arms"][side]["cmd"]:
                    reasons.append("fixed placement")
                rows.append(dict(experiment=f.parent.name,comparison_limit="|".join(reasons) or "explore",**data))
    write(out/"explore.csv",rows)
    for name in ("initial","extended","confirm","brief-dev"):
        compare(raw/name,out/name)


if __name__=="__main__":
    for report in (profile,placements,explore):
        report(*map(Path,sys.argv[1:]))
