"""Build a compact, reproducible report. Original recordings stay in benchmark-results."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
from statistics import median, pstdev

import measure
import report
from replay import load, sha
from series import read, verify
from shared_results import summarize

NA = "N/A"


def emit(path, rows):
    if not rows:
        raise ValueError("no records for "+path.name)
    if any(isinstance(v,str) and (":\\" in v or ":/" in v or v.startswith("/Users/"))
           for r in rows for v in r.values()):
        raise ValueError("absolute path in "+path.name)
    report.write(path, rows)


def copy_csv(src, dst):
    emit(dst, read(src))


def small(raw, keys):
    return {k:raw.get(k) for k in keys}


def l0(base, dest):
    folders = ["q507","q508","gqa10","gqa11","gqa-edge",*sorted(x.name for x in base.glob("gqa-d-*") if x.is_dir()),
               "scan05","norm03","norm04","hd04","hd05","resident-b1","resident-b5"]
    files, by, resources, captures, checks = [], {}, {}, [], []
    records = read(base/"p3/embedded.csv")
    if len(records)!=8 or any(r["occurrences"]!="1" for r in records):
        raise ValueError("missing embedded modules")
    embedded = {r["sha256"] for r in records}
    choice = set(verify(base/"p3").values())
    copy_csv(base/"p3/embedded.csv",dest/"modules.csv")
    for tag in folders:
        sub = base/tag
        for f in sorted(sub.iterdir()):
            if f.suffix in (".csv",".jsonl",".json"):
                files.append(dict(path=sub.name+"/"+f.name, sha256=sha(f), bytes=f.stat().st_size))
        group = re.sub(r"\d+$","",tag)
        if tag.startswith("gqa"):
            group="gqa"
            if (sub/"capture.csv").is_file():
                for r in read(sub/"capture.csv"):
                    captures.append(dict(run=tag, **{k:v for k,v in r.items() if k not in ("positions","query","kv")}))
        if tag.startswith("resident"):
            group="int8"
            complete=load(sub/"complete.json")
            if tag=="resident-b1" and load(sub/"manifest.json")["module"] not in embedded:
                raise ValueError("mismatched INT8 module")
            if complete["dry_run"] or complete["captures"]!=16 or any(
                    sha(sub/k)!=v for k,v in complete["hashes"].items()):
                raise ValueError("incomplete INT8 record")
        if (sub/"checks.csv").is_file():
            tests = read(sub/"checks.csv")
            if not tests or any(row["ok"]!="True" for row in tests):
                raise ValueError(("failed check",tag))
            checks.append(dict(run=tag,checks=len(tests),passed=len(tests),
                               checked_values=sum(int(r[k]) for r in tests
                                                  for k in ("checked","output_checked","state_checked","z_checked")
                                                  if r.get(k) not in (None,NA,""))))
        if (sub/"summary.csv").is_file():
            for r in read(sub/"summary.csv"):
                if any(r.get(k,"True")!="True" for k in ("bitwise","guard_ok","all_checks_ok")):
                    raise ValueError(("failed comparison",tag))
                by.setdefault(group,[]).append(dict(run=tag,**r))
        for row in read(sub/"isa.csv"):
            k=row["kernel"]
            if group=="int8":
                key="module" if tag=="resident-b1" else ("inline" if k.startswith("balanced_") else "weave")
                row["module_sha256"]=load(sub/"manifest.json")[key]
            if row.get("module"):
                row["module"]=Path(row["module"]).name
            selected=k in choice and tag!="resident-b5"
            h=row.get("module_sha256")
            if selected and h and h not in embedded:
                raise ValueError("unlinked trial "+k)
            if selected and (row.get("spill",row.get("spills"))!="0" or row["private"]!="0"):
                raise ValueError("inspect spill "+k)
            resources.setdefault((k,h,tag if group=="int8" else ""), dict(run=tag,selected=selected,**row))
    if {r["kernel"] for r in resources.values() if r["selected"]}!=choice:
        raise ValueError("missing selected symbols")
    for group,rows in by.items():
        emit(dest/("l0-"+group+".csv"),rows)
    emit(dest/"l0-checks.csv",checks)
    emit(dest/"l0-hashes.csv",files)
    emit(dest/"l0-isa.csv",list(resources.values()))
    emit(dest/"gqa-captures.csv",captures)
    copy_csv(base/"resident-b1/captures.csv",dest/"int8-captures.csv")
    # Cross-check fixed-route CPU decomposition from earlier work by capture SHA only.
    cap = {r["capture_sha256"] for r in read(dest/"int8-captures.csv")}
    fixed = [r for r in read(Path("docs/results/gfx1201-trial/fixed-prefill.csv")) if r["capture_sha256"] in cap]
    if not fixed:
        raise ValueError("no matching CPU decomposition")
    emit(dest/"reuse-fixed.csv",fixed)


def quality(base, dest):
    folder=base/"p3/teacher"
    evidence=read(folder/"evidence.csv")
    if "".join(r["arm"] for r in evidence)!="AFDIXSR":
        raise ValueError("incomplete replay")
    info = {r["arm"]:r for r in evidence}
    launches = []
    for arm,row in info.items():
        p=folder/(arm+".log")
        if sha(p)!=row["log_sha256"]:
            raise ValueError("changed replay")
        ops=Counter(re.findall(r'pipeline launched "([^"]+)"',p.read_text(encoding="utf8")))
        if (arm in "AR" and ops) or (arm not in "AR" and not all(
                ops[k] for k in ("hcxd_next","hcx_cols","q5x_lap","gdnx_fac","gqax_dense_chain_q"))):
            raise ValueError("incomplete trace "+arm)
        launches.append(dict(row,**ops))
    emit(dest/"teacher.csv",launches)
    summary, layers = [], []
    for ref,test in ("AF","AD","AI","AX","AS","AR","DI"):
        path=folder/f"score-{ref}{test}.json"
        r=load(path)
        routing=r["routing"]
        if (r["reference_sha256"]!=info[ref]["logits_sha256"] or r["trial_sha256"]!=info[test]["logits_sha256"]
                or routing["reference_sha256"]!=info[ref]["route_sha256"]
                or routing["trial_sha256"]!=info[test]["route_sha256"] or len(r["rows"])!=510):
            raise ValueError("replay mismatch")
        row=dict(ref=ref,test=test,score_sha256=sha(path),
                 **small(r,("targets","vocab","nonfinite","reference_ppl","trial_ppl")))
        if not r["nonfinite"]:
            row["ppl_change_pct"]=100*(r["trial_ppl"]/r["reference_ppl"]-1)
            for key in ("max_abs","rel_l2","cosine","kl","top1","top5_overlap"):
                for metric,value in r[key].items():
                    row[key+"_"+metric]=value
        row.update({"routing_"+k:v for k,v in routing.items() if k!="layer_overlap" and not k.endswith("sha256")})
        for j,overlap in enumerate(routing["layer_overlap"]):
            layers.append(dict(ref=ref,test=test,layer=j,positions=routing["positions"],overlap=overlap))
        summary.append(row)
    emit(dest/"quality.csv",summary)
    emit(dest/"layers.csv",layers)


def gate(base, dest, q4=False):
    data=[]
    root=base/("q4" if q4 else "p3/gate")
    folders=[root/("gate-"+arm) for arm in "AF"] if q4 else sorted(x for x in root.glob("gate-1-?") if x.is_dir())
    for folder in folders:
        decision=load(folder/"gate.json")
        result=dict(arm=folder.name[-1], decision=decision["decision"],threshold_pct=decision["threshold_pct"],
                    gains=" ".join(decision["gains"]),regressions=" ".join(decision["regressions"]),
                    gate_sha256=sha(folder/"gate.json"),ref_sha256=(decision.get("reference") or {}).get("exe_sha256"))
        if (folder/"holdout.json").is_file():
            raw=load(folder/"holdout.json")
            result.update(round_id=raw["round"],prompt=raw["worker"]["prompt"],cached=raw["worker"]["cached"],
                          hits=raw["score"]["hits"],exact=raw["score"]["exact"])
        for topic in ("story","math","code"):
            for suffix in ("","-repeat"):
                raw_path=folder/(topic+suffix+".json")
                if raw_path.exists():
                    r=load(raw_path)
                    data.append(dict(result,task=topic,repeat=bool(suffix),
                        **small(r["timings"],("prefill_tps","decode_tps")),
                        **small(r["worker"],("gpu_experts","prefill_ple_wait_s","generated","ttft_s")),
                        **small(r,("answer_sha256","input_sha256","request_sha256")),
                        **{k+"_pct":x for k,x in decision["repeat_pct" if suffix else "changes_pct"].get(topic,{}).items()}))
    emit(dest/("q4-gates.csv" if q4 else "gates.csv"),data)


def typed(row):
    def value(s):
        if s==NA:
            return None
        if s in ("True","False"):
            return s=="True"
        try:
            return float(s)
        except ValueError:
            return s
    return {k:value(v) for k,v in row.items()}


def sensitivity(pairs):
    # A chronological sensitivity analysis. Do not count these as additional runs.
    stats=[]
    for arm in "QGSHF":
        both=[typed(p) for p in pairs if p["variant"]==arm and int(p["pair"])>=3]
        if len(both)!=28:
            raise ValueError("expected seven topics in four blocks")
        for row in summarize(both):
            key=row["metric"]+"_pct"
            sample=[p for p in both if p["task"]==row["task"] and p["status"]=="recorded" and p.get(key) is not None]
            a,b=([p[key] for p in sample if p["order"]==s] for s in ("AB","BA"))
            overlap=len(a)==len(b)==2 and max(min(a),min(b))<=min(max(a),max(b))
            row.update(variant=arm,order_overlap=overlap,
                       direction=row["sign"] if overlap and row["same_ids"]==4 else "insufficient")
            stats.append(row)
    return stats


def summarize_runs(rows):
    arms=sorted({r["variant"] for r in rows})
    for arm in arms:
        for task in measure.FORMAL:
            sample=[r for r in rows if r["variant"]==arm and r["task"]==task]
            other=sorted({r["tokens_sha256"] for r in sample})
            rec=dict(arm=arm,task=task,n=len(sample),distinct_outputs=len(other),prompt=sample[0]["prompt"],
                     valid=sum(r["status"]=="recorded" for r in sample))
            for key in ("prefill_tps","decode_tps","ttft_s","wall_s","p50_ms","p95_ms","p99_ms","delivered",
                        "ready_s","load_s","show_s","prefill_ple_wait_s","prefill_weight_bytes","resident_pair_fraction_est",
                        "peak_dxgi","peak_commit","peak_working_set","min_dxgi_margin","sclk_mhz_median",
                        "mclk_mhz_median","power_median","temp_median","util_median","draft_s","verify_s","rollback_s",
                        "rounds","delivered_per_round","proposed","accepted","acceptance","verified_rows","sensor_n"):
                values=[float(r[key]) for r in sample if r.get(key) not in (None,NA,"")]
                rec[key]=median(values) if values else None
                if key in ("prefill_tps","decode_tps","ttft_s","wall_s","delivered","prefill_ple_wait_s"):
                    for suffix,op in (("_min",min),("_max",max),("_sd",pstdev)):
                        rec[key+suffix]=op(values) if values else None
            yield rec


def measurements(base, dest, label):
    folder=base/{"all":"p3/speed","check":"p3/recheck","q4":"q4/speed"}[label]
    plan=load(folder/"plan.json")
    prefix=label+"-"
    rows=read(folder/"runs.csv")
    pairs=read(folder/"pairs.csv")
    count={"all":36,"check":8,"q4":8}[label]
    folders=sorted({r["run"] for r in rows})
    if len(folders)!=count or len(rows)!=count*8:
        raise ValueError(label+" incomplete schedule")
    if len({r["exe_sha256"] for r in rows})!=1 or len({r["profile_id"] for r in rows})!=1:
        raise ValueError("profile or binary drift")
    hashes=plan.get("fingerprints",plan.get("hashes"))
    if any(sha(k)!=v for k,v in hashes.items()):
        raise ValueError("changed source")
    sessions=[]
    for sub in folders:
        out=folder/sub
        meta=load(out/"run.json")
        flags=load(out/"serve-args.json")
        done=load(out/"complete.json")
        if done.get("plan",done.get("plan_sha256"))!=sha(folder/"plan.json"):
            raise ValueError("changed schedule")
        if "--prefill-costs" in flags or any("TRACE" in k or "CAPTURE" in k for k in meta["env"]):
            raise ValueError("instrumentation enabled")
        group=[r for r in rows if r["run"]==sub]
        if tuple(r["task"] for r in group)!=measure.FORMAL or any(r["cached"]!="0" for r in group):
            raise ValueError("cache or task drift")
        log=(out/"live/worker.log").read_text(encoding="utf8",errors="replace")
        def startup_event(tag):
            events=re.findall(r"(?m)^Startup "+tag+r" (\{[^\n]*\})\s*$",log)
            if len(events)>1:
                raise ValueError("ambiguous startup")
            return json.loads(events[0]) if events else {}
        weights=startup_event("weights")
        times=startup_event("timing")
        bandwidth=startup_event("bandwidth")
        for r in group:
            f=out/(r["task"]+".json")
            if r["result_sha256"]!=sha(f):
                raise ValueError("raw result changed")
            # Keep the reported session fields distinct from per-request times.
            w=load(f)["worker"]
            r.update(load_s=weights.get("elapsed_s"),load_probe_s=times.get("load_and_probe_s"),
                     prefill_ple_pages=w.get("prefill_ple_pages"),prefill_ple_jobs=w.get("prefill_ple_jobs"))
            if any(w.get("prefill_reused_"+t) for t in ("pairs","triples","quads")):
                r["resident_pair_fraction_est"]=None
        if any(r["task"]=="rust" and int(r["prompt"])!=69999 for r in group):
            raise ValueError("shortened fixture")
        sensors=[json.loads(v) for v in (out/"sensors.jsonl").read_text().splitlines() if v]
        first,last=group[0],group[-1]
        sensors=[s for s in sensors if float(first["start_unix"])<=s["unix"]<=float(last["start_unix"])+float(last["wall_s"])]
        data=dict(run=sub,arm=meta["variant"],block=meta["pair"],schedule=sha(folder/"plan.json"),
                  inputs=sha(out/"inputs.json"),config=sha(out/"run.json"),sensors_sha256=sha(out/"sensors.jsonl"),
                  worker_sha256=sha(out/"live/worker.log"),start=meta["start_unix"],elapsed=load(out/"elapsed.json")["seconds"],
                  warmup_s=first["wall_s"],ready_s=first["ready_s"],sensor_n=len(sensors),
                  show_s=first["show_s"],load_s=weights.get("elapsed_s"),load_probe_s=times.get("load_and_probe_s"),
                  prepare_s=times.get("prepare_s"),host_read_s=weights.get("host_read_s"),
                  device_stage_s=weights.get("device_stage_s"),upload_copies=weights.get("upload_copies"),
                  probe_min_gpu_GB_s=bandwidth.get("min_gpu_gb_s"),
                  probe_mapped_host_GB_s=bandwidth.get("gb_s",{}).get("mapped_host"))
        for field in ("sclk_mhz","mclk_mhz","power","temp","util","mem_used","pcie_width"):
            v=[s[field] for s in sensors if s.get(field) is not None and (field!="util" or 0<=s[field]<=100)]
            for op in (min,median,max):
                data[field+"_"+op.__name__]=op(v) if v else None
        sessions.append(data)
    sessions.sort(key=lambda x:x["start"])
    if len({s["inputs"] for s in sessions})!=1:
        raise ValueError("input drift")
    for a,b in zip(sessions,sessions[1:]):
        if a["start"]+a["elapsed"]>b["start"]+.01:
            raise ValueError("overlap")
    emit(dest/(prefix+"sessions.csv"),sessions)
    emit(dest/(prefix+"tasks.csv"),list(summarize_runs(rows)))
    emit(dest/(prefix+"runs.csv"),rows)
    for f in ("pairs.csv","summary.csv"):
        copy_csv(folder/f,dest/(prefix+f))
    if label=="all":
        emit(dest/"sensitivity-summary.csv",sensitivity(pairs))
        emit(dest/"sensitivity-tasks.csv",list(summarize_runs([r for r in rows if int(r["pair"])>=3])))
    if label=="q4":
        gate(base,dest,True)
        for path in ("costs/groups.csv","costs/kernels.csv","trace/dispatch-summary.csv",
                     "trace/diagnostic-ids.csv","costs/diagnostic-ids.csv"):
            copy_csv(base/"q4"/path,dest/("q4-"+path.replace("/","-")))
    if label in ("check","q4"):
        model="q4" if label=="q4" else "p3"
        off=base/model/"greedy-off"
        if load(off/"complete.json")["summary"]!=sha(off/"results.csv"):
            raise ValueError("changed greedy replay")
        copy_csv(off/"results.csv",dest/(model+"-greedy.csv"))


def exploratory(base, dest):
    l0(base,dest)
    quality(base,dest)
    gate(base,dest)
    if (base/"fixed.csv").is_file():
        copy_csv(base/"fixed.csv",dest/"fixed.csv")
    if (base/"checks/match.csv").is_file():
        matches=read(base/"checks/match.csv")
        if not all(r["Source"]==r["Compiled"] for r in matches):
            raise ValueError("source mismatch")
        emit(dest/"linked-source.csv",matches)
    for key,path in {"drift":"drift/drift","independent":"p3/long/runs","trace":"p3/trace/dispatch-summary",
                     "kernels":"p3/costs/kernels","profile":"p3/costs/groups",
                     "dev-summary":"p3/idev/summary","dev-pairs":"p3/idev/pairs","dev-runs":"p3/idev/runs"}.items():
        copy_csv(base/(path+".csv"),dest/(key+".csv"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("stage",choices=("lab","all","check","q4"),nargs="+")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    for label in args.stage:
        folder=args.root.resolve()/"pipeline"
        if label=="lab":
            exploratory(folder,args.output)
        else:
            measurements(folder,args.output,label)
        print("exported",label)
