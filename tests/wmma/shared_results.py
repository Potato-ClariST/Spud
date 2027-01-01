"""Matched isolated prefill launches. Preserve failures and unmatched results."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from statistics import median, pstdev

from report import METRICS, collect, load, sha, write


def capture_counts(folder):
    log=(folder/"live"/"worker.log").read_text(encoding="utf8",errors="replace")
    counts=defaultdict(lambda:dict(hits=0,fp16=0,pack=0,reuse=0,eligible_pairs=0,all_pairs=0))
    for line in log.splitlines():
        fields=line.split()
        if line.startswith("i8-prefill geometry "):
            r=counts[int(fields[3])]
            r["all_pairs"]+=int(fields[4])
            if fields[-1]=="true":
                r["hits"]+=1
                r["eligible_pairs"]+=int(fields[4])
            else:
                r["fp16"]+=1
        elif line.startswith(("i8-prefill pack ","i8-prefill reuse ")):
            counts[int(fields[2].split("=")[1])][fields[1]]+=1
    for t,v in sorted(counts.items()):
        yield dict(run=folder.name,t=t,**v)


def record(folder,job,stage,*,placement=3200):
    info=load(folder/"run.json")
    engine=folder.parent/"spud-prefill.exe"
    if info["exe_sha256"]!=sha(engine):
        raise ValueError("binary changed")
    env=info["env"]
    log=(folder/"live"/"worker.log").read_text(encoding="utf8",errors="replace")
    hits=set(re.findall(r'i8-prefill hit "([^"]+)"',log))
    active=job["arm"]=="B"
    flags=job["flags"]
    read=lambda key: int(flags[flags.index(key)+1]) if key in flags else 0
    schedule=read("--schedule")
    layer=read("--from-layer")
    choices=("plan_header_{}_0","iq_wide_{}","iq_lut_{}")
    desired={choices[schedule].format(q) for q in ([12] if layer>=8 else [10,12])} if active else set()
    settings={"SPUD_I8_PREFILL":"iq3","SPUD_I8_REUSE":"1","SPUD_I8_HEADER":"1",
              "SPUD_I8_MIN_PAIRS":"1","SPUD_I8_MIN_TOKENS":"128","SPUD_I8_MAX_TOKENS":"8192",
              "SPUD_I8_MAX_ROWS":"64"}
    if schedule or layer or "--defer" in flags or "--early" in flags:
        settings.update(SPUD_I8_EARLY=str(int("--early" in flags)),SPUD_I8_DEFER=str(int("--defer" in flags)),
                        SPUD_I8_SCHEDULE=str(schedule),SPUD_I8_FROM_LAYER=str(layer))
    flags=load(folder/"serve-args.json")
    for row in collect(folder,None):
        row.update(pair=job["pair"],side=job["arm"],order=job["order"],stage=stage,
                   from_layer=layer,schedule=schedule,early=env.get("SPUD_I8_EARLY",0),defer=env.get("SPUD_I8_DEFER",0),
                   session_hits=" ".join(sorted(hits)),round_id=info["round"])
        task=row["task"]
        if task=="session":
            yield row
            continue
        raw=load(folder/(task+".json"))
        m=raw["worker"]
        stream=m.get("prefill_stream",{})
        row.update(threads=m.get("threads"),min_dxgi_margin=m.get("min_dxgi_margin"),
                   peak_commit=m.get("peak_commit"),stream_pairs=stream.get("pairs"),
                   transfers=stream.get("transfers"),replica_bytes=stream.get("replica_bytes"),
                   prefill_ple_pages=m.get("prefill_ple_pages"),gpu_top20=m.get("gpu_top20"),
                   swap_count=m.get("swaps"),answer_sha256=raw.get("answer_sha256"),
                   show_s=load(folder/"show-time.json")["elapsed_s"],result_sha256=sha(folder/(task+".json")),
                   stream_triples=stream.get("triples"),expert_mmq_pairs=m.get("expert_mmq",{}).get("pairs"),
                   pcie_hardware_bytes=None,greedy=m.get("greedy"))
        rows=320*(m["prompt"]-1)
        if rows and not m["cached"] and stream and not any(m.get("prefill_reused_"+x) for x in ("pairs","triples","quads")):
            row["resident_pair_fraction_est"]=1-stream["pairs"]/rows
        errors=[] if row["status"]=="recorded" else [row["status"]]
        if hits!=desired or active and any(env.get(k)!=v for k,v in settings.items()):
            errors.append("unexpected dispatch")
        if not active and env.get("SPUD_I8_PREFILL")!="off":
            errors.append("unexpected FP16 control")
        if stage in ("speed","repeat") and ("--prefill-costs" in flags or "SPUD_I8_TRACE" in env or "SPUD_I8_CAPTURE" in env):
            errors.append("profiling")
        if (row["mode"],row["ctx"],row["threads"],row["gpu_experts"],row["kv_k"],row["kv_v"],row["tile"])!=(
                "mtp-2",262144,8,placement,"q8","q8",4096):
            errors.append("configuration changed")
        if task!="warm" and (not row.get("delivered") or not row.get("ttft_s") or not row.get("decode_tps") or
                             row.get("verified")!="nonzero counters"):
            errors.append("incomplete delivery or mode evidence")
        row["status"]=", ".join(errors) if errors else "recorded"
        yield row


def matched(rows):
    sides=defaultdict(dict)
    for r in rows:
        if r["task"] in ("session","warm") or r["stage"] not in ("speed","repeat"):
            continue
        pair=sides[(r["task"],r["pair"])]
        if r["side"] in pair:
            raise ValueError("duplicate launch")
        pair[r["side"]]=r
    for (task,pair),arms in sides.items():
        item=dict(task=task,pair=pair,order=next(iter(arms.values()))["order"])
        if len(arms)!=2:
            yield dict(item,status="missing launch")
            continue
        a,b=arms["A"],arms["B"]
        errors=[r["side"]+" "+r["status"] for r in (a,b) if r["status"]!="recorded"]
        for k in ("input_sha256","request_sha256","exe_sha256","profile","prompt","round_id","output_limit",
                  "greedy","order","recorder_sha256"):
            if a.get(k)!=b.get(k) or a.get(k) is None:
                errors.append(k)
        if not all(v.get("tokens_sha256") for v in (a,b)):
            errors.append("missing output hash")
        item.update(status=", ".join(errors) if errors else "recorded",
                    same_ids=a.get("tokens_sha256")==b.get("tokens_sha256"),
                    same_length=a.get("delivered")==b.get("delivered"),prompt=a["prompt"])
        for k in (*METRICS,"delivered","acceptance","peak_dxgi","peak_working_set","prefill_weight_bytes",
                  "resident_pair_fraction_est","draft_s","verify_s","ready_s","proposed","accepted"):
            x,y=a.get(k),b.get(k)
            item[k+"_a"],item[k+"_b"]=x,y
            if x is None or y is None:
                continue
            item[k+"_diff"]=y-x
            item[k+"_pct"]=100*(y/x-1) if x else None
        yield item

def summarize(pairs):
    for task in sorted({p["task"] for p in pairs}):
        all_rows=[p for p in pairs if p["task"]==task]
        good=[r for r in all_rows if r["status"]=="recorded"]
        for metric in (*METRICS,"delivered","acceptance","peak_dxgi","peak_working_set","prefill_weight_bytes",
                       "resident_pair_fraction_est","draft_s","verify_s","ready_s","proposed","accepted"):
            rows=[v for v in good if v.get(metric+"_diff") is not None]
            rec=dict(task=task,metric=metric,valid=len(rows),attempted=len(all_rows),
                     same_ids=sum(v["same_ids"] for v in rows),same_length=sum(v["same_length"] for v in rows))
            for key in ("a","b","diff","pct"):
                values=[v[metric+"_"+key] for v in rows if v.get(metric+"_"+key) is not None]
                if not values:
                    continue
                rec.update({key+"_min":min(values),key+"_median":median(values),key+"_max":max(values),
                            key+"_sd":pstdev(values),key+"_trials":json.dumps(values)})
            for order in ("AB","BA"):
                ds=[v[metric+"_pct"] for v in rows if v["order"]==order and v.get(metric+"_pct") is not None]
                if ds:
                    rec[order+"_pct"]=median(ds)
            rec["sign"]="insufficient"
            if len(rows)>=3 and rec.get("AB_pct") is not None and rec.get("BA_pct") is not None:
                rec["sign"]="positive" if rec["diff_min"]>0 else "negative" if rec["diff_max"]<0 else "mixed"
            yield rec


def series(folder,prefix):
    seen=set()
    for stage in ("speed","repeat","trace","costs"):
        for manifest in sorted(folder.glob(prefix+"-"+stage+"-*.json")):
            if not manifest.stem.split("-")[-1].isnumeric():
                continue
            for job in load(manifest):
                if job["label"] in seen:
                    raise ValueError("duplicate label")
                seen.add(job["label"])
                root=folder/job["label"]
                if not (root/"elapsed.json").exists():
                    continue
                if not (root/"live"/"worker.log").exists():
                    yield dict(run=root.name,task="session",status="failed startup",stage=stage)
                    continue
                yield from record(root,job,stage)


def export(folder,out,prefix):
    rows=list(series(folder,prefix))
    pairs=list(matched(rows))
    summary=list(summarize(pairs))
    out.mkdir(exist_ok=True,parents=True)
    for tag,data in (("runs",rows),("pairs",pairs),("summary",summary)):
        write(out/("shared-"+tag+".csv"),data)
    write(out/"shared-dispatch.csv",[row for f in sorted(folder.glob("drift-*")) if f.is_dir()
                                      for row in capture_counts(f)])
    for row in summary:
        if row["metric"] not in ("prefill_tps","decode_tps"):
            continue
        print(row["task"],row["metric"],row["valid"],row["same_ids"],row["sign"],
              *[round(row[k],3) for k in ("a_median","b_median","pct_min","pct_median","pct_max") if k in row])
    for v in pairs:
        if v["status"]!="recorded":
            print("excluded",v["task"],v["pair"],v["status"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--prefix",default="compare")
    p.add_argument("out",type=Path)
    args=p.parse_args()
    export(args.folder,args.out,args.prefix)
