"""Independent timing/order checks on fixed IQ3 A/B/C experiments."""
import argparse
import itertools
from pathlib import Path
from statistics import median

from iqfix_series import ORDERS, PAIRS, TASKS, read
from report import write
from replay import sha


def validate(root,group):
    direct=group=="direct"
    d=root/("direct" if direct else "iqfix")
    out=d if direct else d/"reports"
    orders=ORDERS if group=="fixed" else ORDERS[:4]
    tasks=(["dev22","dev68"] if direct else [])+TASKS.split(",")
    raw=read(out/("speed-runs.csv" if direct else f"{group}-speed-runs.csv"))
    paired=read(out/("speed-pairs.csv" if direct else f"{group}-pairs.csv"))
    rows={}
    for r in raw:
        if r["task"] in ("session","warm"):
            continue
        k=(int(r["pair"]),r["variant"],r["task"])
        if k in rows:
            raise ValueError("duplicate raw result")
        rows[k]=r
    if set(rows)!=set(itertools.product(range(1,len(orders)+1),"ABC",tasks)):
        raise ValueError("review missing or extra observation")
    pairs={}
    for v in paired:
        k=int(v["pair"]),v["contrast"],v["task"]
        if k in pairs:
            raise ValueError("duplicate pair")
        pairs[k]=v
    if len(pairs)!=len(rows):
        raise ValueError("expected three paired contrasts")
    prior=0.
    check=[]
    for i,order in enumerate(orders,1):
        for arm in order:
            for task in tasks:
                r=rows[i,arm,task]
                if r["status"]!="recorded" or float(r["start_unix"])<=prior:
                    raise ValueError(f"order or invalid request at {r['run']} {task}")
                if r["cached"]!="0" or not r["tokens_sha256"] or r["mode"]!="mtp-2":
                    raise ValueError("unexpected cache, output or speculation")
                if task in ("rust","holdout") and (int(r["prompt"])<=65536 or r["finish"]!="stop"):
                    raise ValueError("incomplete long generation")
                if task=="holdout" and (r["exact"]!="True" or r["hits"]!="12" or r["total"]!="12"):
                    raise ValueError("holdout did not pass")
                prior=float(r["start_unix"])
                if sha(d/r["run"]/(task+".json"))!=r["result_sha256"]:
                    raise ValueError("modified raw result")
    for (a,b),task in itertools.product(PAIRS,tasks):
        counts={"AB":[],"BA":[]}
        ids=answers=accepts=lengths=0
        for i,order in enumerate(orders,1):
            x,y=rows[i,a,task],rows[i,b,task]
            p=pairs[i,a+b,task]
            label="AB" if order.index(a)<order.index(b) else "BA"
            if p["status"]!="recorded" or p["order"]!=label:
                raise ValueError("invalid paired result")
            for name in ("exe_sha256","input_sha256","request_sha256","profile","prompt","output_limit",
                         "round_id","gpu_experts","threads","kv_k","kv_v","ctx","tile","greedy","recorder_sha256"):
                if x[name] in ("","N/A") or x[name]!=y[name]:
                    raise ValueError("configuration mismatch "+name)
            for metric in ("prefill_tps","decode_tps","ttft_s","wall_s"):
                delta=100*(float(y[metric])/float(x[metric])-1)
                if abs(delta-float(p[metric+"_pct"]))>1e-8:
                    raise ValueError("paired delta mismatch "+metric)
            counts[label].append(float(p["prefill_tps_pct"]))
            ids+=x["tokens_sha256"]==y["tokens_sha256"]
            lengths+=x["delivered"]==y["delivered"]
            answers+=x["answer_sha256"]==y["answer_sha256"]
            accepts+=all(x[t]==y[t] for t in ("proposed","accepted","rounds","verified_rows"))
        if any(len(v)!=len(orders)//2 for v in counts.values()):
            raise ValueError("unequal block directions")
        l,r=counts["AB"],counts["BA"]
        overlap=max(min(l),min(r))<=min(max(l),max(r))
        flag="mixed" if min(l+r)<=0<=max(l+r) else "order sensitivity" if not overlap else "same direction"
        check.append(dict(group=group,contrast=a+b,task=task,n=len(orders),prompt=x["prompt"],greedy=x["greedy"],
                          same_ids=ids,same_answer=answers,same_length=lengths,same_mtp_counts=accepts,
                          AB_pct=median(l),BA_pct=median(r),prefill_pct=median(l+r),overlap=overlap,flag=flag))
    write(out/("speed-audit.csv" if direct else f"{group}-audit.csv"),check)
    for name in PAIRS:
        group_rows=[r for r in check if r["contrast"]==name]
        print(name,len(orders)*len(tasks),sum(r["same_ids"] for r in group_rows),
            sum(r["same_mtp_counts"] for r in group_rows),[(r["task"],round(r["prefill_pct"],2),r["flag"]) for r in group_rows])
    return check


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("--group",choices=["fixed","gs","direct"],default="fixed")
    args=ap.parse_args()
    validate(args.root,args.group)
