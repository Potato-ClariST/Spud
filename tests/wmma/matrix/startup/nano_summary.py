"""Check all scheduled restart pairs and export compact evidence without prompts."""
import argparse
import csv
import hashlib
import json
import struct
from pathlib import Path
from statistics import median
from nano_restart import marker, read_counts, require


def write(path, rows):
    with path.open("w",newline="") as f:
        out = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def check_counts(root, prior, tasks, empty=False):
    # Prefix checkpoint omits the last single-token prompt step. Only the
    # emitted next-token inputs in the committed decode prefix are learned.
    result = {}
    for kind,key in [("v1","prompt"),("decode-v1","generated")]:
        file, = (root/"private/Spud/expert-history"/kind).glob("*.counts")
        base = prior.parent.parent/kind/prior.name
        require(file.name==base.name, "fingerprint mismatch")
        b = read_counts(file)
        a = [0] * len(b) if empty else read_counts(base)
        delta = [y-x for x,y in zip(a,b,strict=True)]
        require(min(delta)>=0 and len(delta)==28*512,"invalid Nano histogram")
        expected = 10*sum(int(t[key])-1 for t in tasks)
        require(all(sum(delta[i:i+512])==expected for i in range(0,len(delta),512)),
                "committed count mismatch")
        result[kind]=hashlib.sha256(file.read_bytes()).hexdigest()
        result["delta_"+kind]=hashlib.sha256(struct.pack(f"<{len(delta)}I", *delta)).hexdigest()
    return result


def report(src, dst, prior):
    plan = load(src/"plan.json")
    require(plan["complete"] and plan["unchanged"],"incomplete series")
    a,*candidates = plan["order"][0]
    require(len(candidates)>=1,"need paired runs")
    first=plan["order"][0]
    pairs = len(plan["order"])
    require(plan["order"]==[first if i%2==0 else first[::-1] for i in range(pairs)],"order")
    with (src/"rows.csv").open() as f:
        rows = list(csv.DictReader(f))
    tasks = list(load(src/"inputs.json"))
    require(len(rows)==len(first)*pairs*len(tasks),"missing observations")
    boots,paired,stats = [],[],[]
    refs = {}
    for i, seq in enumerate(plan["order"],1):
        for side in seq:
            trial = [r for r in rows if int(r["pair"])==i and r["arm"]==side]
            require([r["task"] for r in trial]==tasks,"wrong task order")
            root = src/f"{i}{side}"
            meta = load(root/"startup.json")
            pre = (meta["preload"] or [{}])[0]
            w = meta["worker"]
            log = (root/"worker/worker.log").read_text(encoding="utf8",errors="replace")
            proof, = marker(log,"GGUF verification ")
            require(proof["fingerprint"]==prior.stem,"model drift")
            readings = [json.loads(line) for line in (root/"sensors.jsonl").read_text().splitlines()]
            counts = check_counts(root,prior,trial,side=="Z") if side in "BWZS" else {}
            if counts:
                delta = [counts["delta_"+s] for s in ("v1","decode-v1")]
                require(refs.setdefault("counts",delta)==delta,"logical route drift")
            item = dict(pair=i,arm=side,verify_s=proof["verify_s"],ready_s=meta["seconds"],
                        load_s=w["load_s"],cold_first_s=meta["seconds"]+float(trial[0]["ttft"]),
                        vram_experts=w["vram_experts"],allocated=w["gpu_allocated"],
                        **{k:pre.get(k,"N/A") for k in ("layers","changed","batched","avoided_read_bytes",
                                                        "read_and_allocate_s","upload_s")},
                        **{k+"_peak":max((v[k] for v in readings if v.get(k) is not None),default="N/A")
                           for k in ("temp","power","sclk_mhz","mclk_mhz","mem_used")},
                        **{k:counts.get(k,"N/A") for k in ("v1","decode-v1","delta_v1","delta_decode-v1")})
            if "S" in first:
                item.update(staged_bytes=pre.get("staged_bytes",0),fingerprint=proof["fingerprint"],
                            stage_s=next((x["copy_and_alloc_s"] for x in marker(log,"GGUF stage ")),0))
            boots.append(item)
            for row in trial:
                task = row["task"]
                data = load(root/(task+".json"))
                m = data["worker"]
                signature = [row[k] for k in ("input_sha256","tokens_sha256","proposed","accepted")]
                require(refs.setdefault(task, signature)==signature and m["cached"]==0 and
                        m["generated"]==len(data["arrivals"]) and data["client_decode_tps"]==float(row["decode"]),
                        "ID, speculation, cache or delivery mismatch")
                row.update(peak_vram=m["peaks"]["vram"],peak_working_set=m["peaks"]["working_set"],
                           prefill_promoted_bytes=m["prefill_promotion_bytes"],
                           prefill_hit_pct=100*m["prefill_hits"]["vram"]/sum(m["prefill_hits"].values()))
                del row["ready"],row["load"]
    def summarize(a,b,task,series,keys):
        for key in keys:
            x,y = [[float(r[key]) for r in series if r["arm"]==s] for s in (a,b)]
            require(len(x)==len(y)==pairs,"incomplete pair")
            delta = [v-u for u,v in zip(x,y)]
            pct = [100*d/u for d,u in zip(delta,x)]
            avg = median(pct)
            mad = median(abs(z-avg) for z in pct)
            clear = pairs>=3 and all(z*avg>0 for z in pct) and abs(avg)>max(1,2*mad)
            record = dict(contrast=a+b,task=task,metric=key,pairs=pairs)
            for k,v in [("control",x),("candidate",y),("delta",delta),("pct",pct)]:
                m = median(v)
                record.update({k+"_median":m,k+"_min":min(v),k+"_max":max(v),
                               k+"_mad":median(abs(z-m) for z in v)})
            stats.append(dict(record,resolved=clear))
            for j,(v1,v2,d,p) in enumerate(zip(x,y,delta,pct),1):
                paired.append(dict(contrast=a+b,pair=j,task=task,metric=key,control=v1,candidate=v2,delta=d,pct=p))
    for j,base in enumerate(first):
        for option in first[j+1:]:
            summarize(base,option,"startup",boots,["verify_s","load_s","ready_s","cold_first_s"])
            for task in tasks:
                summarize(base,option,task,[r for r in rows if r["task"]==task],
                          ["decode","prefill","ttft","wall","hit_pct","mapped_mb","p50_ms","p95_ms","p99_ms"])
    dst.mkdir(parents=True,exist_ok=True)
    for name,data in [("requests",rows),("startup",boots),("paired",paired),("summary",stats)]:
        write(dst/(name+".csv"),data)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("src","dst","prior"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    report(args.src,args.dst,args.prior)
