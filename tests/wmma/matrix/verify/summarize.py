"""Export time, resource, validation and pair evidence without pooling workloads."""
import csv
import json
from pathlib import Path
import statistics as st
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from report import delivered


def load(f):
    return json.loads(f.read_text(encoding="utf-8-sig"))


def write(f,rows):
    f.parent.mkdir(exist_ok=True,parents=True)
    with f.open("w",newline="",encoding="utf8") as stream:
        out=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        out.writeheader()
        for row in rows:
            out.writerow({k:v if v is not None else "N/A" for k,v in row.items()})


def row(d,task,r):
    m=r["worker"]
    mt=m["mtp"]
    arrival=delivered(r,"spud","Qwen4",True)
    end=r["start_unix"]+r["wall_s"]
    series=[json.loads(v) for v in (d/"sensors.jsonl").read_text().splitlines()]
    power=[v for v in series if r["start_unix"]<=v['unix']<=end]
    cache=m["window_cache"]
    copies=m["copies"]
    ready=load(d/"startup.json")["ready_s"]
    ok=not r["exclusions"]
    log=(d/"live/worker.log").read_text(encoding="utf8").splitlines()
    def settings(name):
        return next((json.loads(v[len(name):]) for v in log if v.startswith(name)),{})
    serve=settings("Serving settings ")
    kernels=settings("Kernel settings ")
    move=m.get("decode_move") or {}
    follow=m.get("idle_move") or {}
    rounds=sum(mt["accepted"])
    accept=sum(i*n for i,n in enumerate(mt["accepted"]))
    stream=m.get("prefill_stream",{})
    run=load(d/"run.json")
    return dict(arm=d.name[1:],pair=int(d.name[:1]),task=task,binary=r["exe_sha256"],
                flags=run["env"].get("SPUD_BENCH_MATRIX","off"),profile=r.get("profile_key"),
                prompt=m["prompt"],cached=m["cached"],generated=m["generated"],
                **arrival,engine_tps=m["decode_tps"],prefill_tps=r["prefill_tps"],wall_s=r["wall_s"],
                draft_s=mt["draft_s"],verify_s=mt["verify_s"],refresh_s=m["refresh_s"],
                placement_s=m["placement_s"],ple_wait_s=m["prefill_ple_wait_s"],
                prefill_bytes=stream.get("weight_bytes"),prefill_transfers=stream.get("transfers"),
                proposed=mt["proposed"],accepted=accept,rounds=rounds,accept_pct=100*accept/mt["proposed"],
                tokens_per_round=(arrival["delivered"]-1)/rounds,verified=mt["verified_rows"],
                restored=cache.get("restored",0),promotion=move.get("after_tokens"),swaps=move.get("swaps"),
                promotion_s=move.get("seconds"),mapped_at_promotion=move.get("mapped_bytes_before"),
                second_swaps=follow.get("swaps"),second_s=follow.get("seconds"),
                vocab=mt.get("vocab_policy"),shortlist=mt["shortlist_steps"],full=mt["full_steps"],
                paired_mmq=serve.get("paired_mmq"),packed_kv=kernels.get("packed_kv"),
                prefill_loan=kernels.get("prefill_loan"),workspace=settings("Prompt workspace ").get("tile"),
                hits=cache["hits"],fills=cache["fills"],written_bytes=cache["written_bytes"],
                hit_bytes=cache["hit_bytes"],mapped_bytes=m["mapped_bytes"],refreshed=m["refreshed"],
                cache_slots=copies["cache_slots"],capacity=copies["capacity"],cache_bytes=copies["cache_bytes"],
                upper_slots=copies.get("upper_slots",0),draft_slots=copies.get("draft_cache_slots",0),
                ranked_kv=copies.get("kv",0),
                gpu_experts=m["gpu_experts"],ctx=m["ctx"],kv=m["kv_k"]+"/"+m["kv_v"],
                tile=m["prefill_tile"],mode=m["speculation"],prompt_kernels=m["prompt_kernels"],
                gpu_allocated=m["gpu_allocated"],peak_dxgi=m["peak_dxgi"],min_dxgi_margin=m["min_dxgi_margin"],
                peak_working_set=m["peak_working_set"],startup_min_gbs=m["startup_min_gpu_gb_s"],
                ready_s=ready,ready_plus_ttft_s=ready+arrival["ttft_s"],sample_count=len(power),
                seeded=m.get("expert_history_seeded"),decode_seeded=m.get("decode_prior_seeded"),
                retained=m.get("retained_pairs"),reused=copies.get("reused"),initial_swaps=m.get("swaps"),
                **{k+"_"+suffix:fn((s[k] for s in power if s.get(k)!=None),default=None)
                   for k in ("temp","sclk_mhz","power") for suffix,fn in (("max",max),("min",min))},
                finish=r["finish"],input=r["input_sha256"],request=r["request_sha256"],
                output=r["tokens_sha256"],answer=r["answer_sha256"],valid=ok,errors="|".join(r["exclusions"]))


def compare(folder,out):
    plan=load(folder/"plan.json")
    if not (plan.get("complete") and plan["unchanged"]):
        raise ValueError("incomplete or changed profile")
    data={}
    tasks=[k for k,_,_ in load(folder/"inputs.json") if k!="warm"]
    for index,seq in enumerate(plan["order"],1):
        for side in seq:
            d=folder/(str(index)+side)
            for task in tasks:
                data[task,index,side]=row(d,task,load(d/(task+".json")))
    write(out/"runs.csv",list(data.values()))
    pairs=[]
    stats=[]
    first,*rest=plan["order"][0]
    comparisons=[(first,side) for side in rest]
    if plan["suite"]=="rust" and len(rest)>1:
        comparisons=[(control,rest[-1]) for control in plan["order"][0][:-1]]
    for task in tasks:
        for first,side in comparisons:
            for key in ("prefill_tps","decode_tps","ttft_s","wall_s","verify_s","draft_s","mapped_bytes",
                        "p95_ms","p99_ms","hits","fills","refreshed","prefill_bytes","refresh_s","placement_s",
                        "ready_s","ready_plus_ttft_s","initial_swaps"):
                av,bv,dv=[],[],[]
                for i,order in enumerate(plan["order"],1):
                    a,b=data[task,i,first],data[task,i,side]
                    if any(v[key] in (None,0) for v in (a,b)):
                        continue
                    same=all(a[k]==b[k] for k in ("output","answer","input","request","delivered","finish",
                             "vocab","paired_mmq","prefill_loan","workspace","packed_kv","tile","kv","ctx","mode",
                             "verified","proposed","accepted","shortlist","full","cached"))
                    if plan["suite"]=="rust":
                        same= same and all(a[k]==b[k] for k in ("profile","gpu_experts","prompt","generated"))
                        same= same and a["prompt"]==69999 and a["cached"]==0
                    ok=all(v["valid"] for v in (a,b)) and same
                    delta=100*(b[key]/a[key]-1)
                    pairs.append(dict(task=task,metric=key,control=first,candidate=side,index=i,
                                      order="/".join(order),a=a[key],b=b[key],delta_pct=delta,same=same,valid=ok))
                    av.append(a[key])
                    bv.append(b[key])
                    dv.append(delta)
                if not dv:
                    continue
                med=st.median(dv)
                mad=st.median(abs(x-med) for x in dv)
                decision="explore" if len(dv)<3 else "unclear"
                if len(dv)>=3 and abs(med)>max(1,2*mad) and min(dv)*max(dv)>0:
                    decision="up" if med>0 else "down"
                if not all(p["valid"] for p in pairs[-len(dv):]):
                    decision="invalid"
                stats.append(dict(task=task,metric=key,control=first,candidate=side,n=len(dv),
                     valid_n=sum(p["valid"] for p in pairs[-len(dv):]),
                     a=st.median(av),a_min=min(av),a_max=max(av),b=st.median(bv),b_min=min(bv),b_max=max(bv),
                     paired_pct=med,min_pct=min(dv),max_pct=max(dv),mad_pct=mad,decision=decision))
    if pairs:
        write(out/"pairs.csv",pairs)
        write(out/"summary.csv",stats)


if __name__=="__main__":
    compare(*map(Path,sys.argv[1:]))
