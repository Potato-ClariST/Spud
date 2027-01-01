"""Recompute paired comparisons and Amdahl estimates. Never pool different model inputs."""
from pathlib import Path
from statistics import median
from collections import Counter
import csv
import json
import sys


def save(path,rows):
    with path.open("w",newline="",encoding="utf8") as file:
        writer=csv.DictWriter(file,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def summarize(out,key,x):
    m=median(x)
    out.update({key+"_"+k:v for k,v in zip(("median","min","max","mad"),
               (m,min(x),max(x),median(abs(v-m) for v in x)))})


def compare(source,output):
    plan=json.loads((source/"plan.json").read_bytes())
    if not plan["completed"] or not plan["unchanged"]:
        raise ValueError("incomplete comparison")
    data=list(csv.DictReader((source/"rows.csv").open()))
    index={(x["pair"],x["task"],x["side"]):x for x in data}
    if len(index)!=len(data):
        raise ValueError("duplicate observation")
    control,*variants=plan["order"][0]
    if len(data)!=len(plan["order"])*(len(variants)+1)*(len(plan["tasks"])-1):
        raise ValueError("missing observations")
    for i,order in enumerate(plan["order"]):
        if order!=plan["order"][0][::(-1 if i%2 else 1)]:
            raise ValueError("missing alternation")
    summary,details,metrics=[],[],[]
    for row in data:
        w=json.loads((source/(row["pair"]+row["side"])/(row["task"]+".json")).read_bytes())["worker"]
        if (w["speculation"]!=plan.get("mode","off") or w["cached"] or not w["tokens_sha256"]
                or w["tokens_sha256"]!=row["tokens_sha256"]
                or w["prompt"]!=int(row["prompt"]) or w["generated"]!=int(row["generated"])):
            raise ValueError("invalid observation")
        f=dict(row)
        for key in ("min_dxgi_margin","decode_logical_gb_s","startup_probe_gb_s"):
            f[key]=w.get("mapped_read",{}).get(key,w.get(key,"N/A"))
        for key in ("cache_bytes","draft_cache_slots"):
            f[key]=w.get("copies",{}).get(key,"N/A")
        rounds=0
        accepted="N/A"
        mode=w["speculation"]
        if mode=="dflash2":
            rounds=w["dflash2"]["rounds"]
            accepted=w["dflash2"]["accepted"]
        elif mode=="mtp-2":
            counts=w["mtp"]["accepted"]
            rounds=sum(counts)
            accepted=sum(i*n for i,n in enumerate(counts))
        # DFlash can end a pass on a matching prefix. A bonus output
        # per round is not guaranteed. Never add accepted to deliveries.
        if mode=="dflash2":
            counts=w["dflash2"]["accepted_prefix"]
            if sum(counts)!=rounds or sum(i*n for i,n in enumerate(counts))!=accepted:
                raise ValueError("inconsistent DFlash acceptance histogram")
        f.update(verification_rounds=rounds or "N/A",accepted_tokens=accepted,
                 delivered_after_first_per_round=(int(row["generated"])-1)/rounds if rounds else "N/A")
        for key in ("gpu_experts","mapped_triples","mapped_bytes","refreshed","refresh_s","gpu_allocated",
                    "peak_dxgi","peak_working_set","swaps","retained_pairs","prefill_ple_wait_s"):
            f[key]=w.get(key,"N/A")
        f.update(peak_local=w.get("peaks",{}).get("dxgi_local",f["peak_dxgi"]),
                 prefill_transfers=w.get("prefill_stream",{}).get("weight_bytes","N/A"),
                 placement_slots=w.get("copies",{}).get("capacity","N/A"),
                 placement_reused=w.get("copies",{}).get("reused","N/A"),
                 cache_slots=w.get("copies",{}).get("cache_slots","N/A"))
        for key in ("hits","fills","hit_bytes","written_bytes"):
            f["read_through_"+key]=w.get("window_cache",{}).get(key,"N/A")
        if "decode_hits" in w:
            f.update({k:w[k] for k in ("borrowed_slots","decode_promotions","decode_promotion_gb_per_tok",
                      "decode_mapped_gb_per_tok","decode_staged_bytes","decode_pageable_gb_per_tok")})
            f.update({"decode_"+k:v for k,v in w["decode_hits"].items()})
            f.update({"lookup_"+k:w.get("lookup",{}).get(k,"N/A") for k in ("proposed","accepted")})
        if plan.get("mode")=="dflash2":
            for key in ("width","weight_bytes","proposed","accepted","verified_rows","rounds",
                        "draft_s","verify_s","catchup_s","refresh_s","passes_by_width"):
                f["flash_"+key]=w["dflash2"].get(key,"N/A")
        if plan.get("mode")=="mtp-2":
            mtp=w["mtp"]
            for key in ("proposed","accepted","verified_rows","draft_s","verify_s","catchup_s","refresh_s"):
                f["mtp_"+key]=mtp.get(key,"N/A")
        # decode_turn clears counters at TTFT. Qwen4 has 40 layers,
        # 8 logical routes per layer on each subsequent forward.
        f["estimated_near_pct"] = (
            100 * (1 - w["mapped_triples"] / (40 * 8 * (w["generated"] - 1)))
            if w["speculation"]=="off" and "mapped_triples" in w and w["generated"] > 1 and w.get("rolling_experts") else "N/A"
        )
        f["startup_s"] = json.loads((source/(row["pair"]+row["side"])/"startup.json").read_bytes())["seconds"]
        metrics.append(f)
    comparisons = [(control,b) for b in variants]
    if "P" in variants and "A" in variants:
        comparisons.append(("P","A"))
    if "O" in variants and "A" in variants:
        comparisons.append(("A","O"))
    if "K" in variants and "H" in variants:
        comparisons.append(("K","H"))
        if "P" in variants and "A" in variants:
            comparisons.append(("A","H"))
    if "K" in variants and "A" in variants and "P" not in variants:
        comparisons.append(("A","K"))
    for a,b in comparisons:
        for task in dict.fromkeys(x["task"] for x in data):
            rows=[]
            for pair,order in enumerate(plan["order"],1):
                x,y=(index[(str(pair),task,s)] for s in (a,b))
                for key in ("prompt","generated","ctx","kv","cached","mode","input_sha256","request_sha256"):
                    if x[key]!=y[key]:
                        raise ValueError("configuration difference "+key)
                rows.append((x,y,order.index(a)<order.index(b)))
            for metric in ("prefill","decode","ttft","wall","p50_ms","p95_ms","p99_ms","placement"):
                if any("N/A" in (x[metric],y[metric]) for x,y,_ in rows):
                    continue
                tag=dict(control=a,candidate=b,task=task,metric=metric)
                values=[]
                for i,(x,y,ab) in enumerate(rows,1):
                    left,right=float(x[metric]),float(y[metric])
                    if left<=0:
                        raise ValueError(metric)
                    item=dict(tag,pair=i,order="AB" if ab else "BA",equal_ids=x["tokens_sha256"]==y["tokens_sha256"],
                              A=left,B=right,diff=right-left,pct=100*(right/left-1))
                    details.append(item)
                    values.append(item)
                result=dict(tag,n=len(rows),equal_ids=sum(v["equal_ids"] for v in values))
                for key in ("A","B","diff","pct"):
                    summarize(result,key,[v[key]for v in values])
                pcts = [v["pct"] for v in values]
                same_sign = min(pcts)>0 or max(pcts)<0
                clear = same_sign and abs(result["pct_median"]) > max(1,2*result["pct_mad"])
                result["consistent_delta"] = clear and len(rows)>=4 and result["equal_ids"]==len(rows)
                summary.append(result)
    diagnostics = []
    for i, order in enumerate(plan["order"], 1):
        for side in order:
            folder = source/(str(i) + side)
            sensors = [json.loads(line) for line in (folder/"sensors.jsonl").read_bytes().splitlines()]
            active = [v for v in sensors if (v.get("util") or 0) > 50]
            item = dict(pair=i, side=side, samples=len(sensors), busy_samples=len(active))
            for key in ("sclk_mhz","mclk_mhz","temp","power","mem_used","pcie_width"):
                values = [v[key] for v in active if v.get(key) is not None]
                if values:
                    summarize(item,key,values)
                else:
                    item.update({key+"_"+k:"N/A" for k in ("median","min","max","mad")})
            startup = (folder/"worker/worker.log").read_text(encoding="utf-8",errors="replace").splitlines()
            def component(label, field):
                value = next((v[len(label):] for v in startup if v.startswith(label)), "{}")
                return json.loads(value).get(field, "N/A")
            item.update(verify_s=component("GGUF verification ","verify_s"),
                        dense_load_s=component("Dense startup ","load_s"),
                        expert_load_probe_s=component("Startup timing ","load_and_probe_s"),
                        expert_upload_s=component("Startup weights ","elapsed_s"),
                        packed_kv=component("Kernel settings ","packed_kv"))
            diagnostics.append(item)
    save(output/"sensors.csv",diagnostics)
    save(output/"runs.csv",metrics)
    save(output/"pairs.csv",details)
    save(output/"summary.csv",summary)


def replay(log,out):
    groups={}
    for line in log.read_text(encoding="utf8").splitlines():
        for label in ("STEP","TILE"):
            if label+" {" in line:
                row=json.loads(line.split(label+" ",1)[1])
                key=(label,row["variant"],row.get("prefix",row.get("n")))
                groups.setdefault(key,[]).append(row)
    stages,outputs=[],[]
    for (label,variant,n),rows in groups.items():
        annotated=[]
        plain=[]
        for row in rows:
            if label=="STEP":
                outputs.append({k:v for k,v in row.items() if k!="kernels"})
            if row["kernels"]:
                costs=Counter()
                for name,us in row["kernels"]:
                    costs[name]+=us
                annotated.append(costs)
            elif not row["warm"]:
                plain.append(row["us"])
        total=median(sum(x.values()) for x in annotated)
        for stage in sorted(set().union(*annotated)):
            duration=[x[stage] for x in annotated]
            share=median(duration)/total
            record=dict(mode=variant,prefix=n,kind=label,stage=stage,n=len(duration),pct=100*share,
                        marked_total_us=total,unmarked_step_us=median(plain) if plain else "N/A")
            summarize(record,"us",duration)
            for speed in (10,25,50,100):
                record[f"e2e_pct_if_{speed}pct_faster"]=100*(1/(1-share*speed/(100+speed))-1)
            stages.append(record)
    save(out/"stages.csv",stages)
    save(out/"replay.csv",outputs)
    if len({(r["pos"],r["variant"]) for r in outputs}) != len(outputs):
        raise ValueError("duplicate replay position")
    ref={x["pos"]:x for x in outputs if x["variant"]==0}
    prefixes = {x["prefix"] for x in outputs}
    if prefixes not in ({2048,8192},{1024,2048,8192}):
        raise ValueError("missing prefixes")
    if any(len([x for x in outputs if x["variant"]==i and x["sha"]]) != 4*len(prefixes) for i in range(3)):
        raise ValueError("missing logit digests")
    if len(ref)!=40*len(prefixes) or len(outputs)!=3*len(ref):
        raise ValueError("missing replay rows")
    for row in outputs:
        if any(row[k]!=ref[row["pos"]][k] for k in ("input","token","sha","greedy")):
            raise ValueError("replay divergence")


if __name__=="__main__":
    mode,source,dest=sys.argv[1:]
    output=Path(dest)
    output.mkdir(parents=True,exist_ok=True)
    {"replay":replay,"compare":compare}[mode](Path(source),output)
