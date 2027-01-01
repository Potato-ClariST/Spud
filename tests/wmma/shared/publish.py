"""Recheck the shared-kernel experiment from the recorded inputs and worker logs.

CPU only. A missing B or ungraded holdout remains in the record. Never pool
a short run, a warm-up, a gate or a diagnostic with the full series.
"""
import argparse
import csv
import hashlib
import json
import math
import re
import struct
from pathlib import Path
from collections import defaultdict

from evaluate import ORDERS, load, matched, observations, sha, summarize, verify, write

NA = "N/A"
STARTUP = re.compile(r"^(?:Dense|NemoChonk) startup (\{.*\})$",re.M)
PLACEMENT = ("weights","vram_experts","mapped_embeddings","mapped_shadows",
             "shadow_bytes","cache_slots","gpu_allocated","draft_gpu","draft_reserved",
             "ctx","host_reserved","overhead","audit")


def check(ok,message):
    if not ok:
        raise ValueError(str(message))


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as fp:
        yield from csv.DictReader(fp)


def startup(path):
    log=path.read_text(encoding="utf8",errors="replace")
    entries=STARTUP.findall(log)
    check(len(entries)==1, f"unexpected startup count {path}")
    raw=json.loads(entries[0])
    check(raw["audit"] is True, "runtime audit missing")
    return {k:raw.get(k) for k in PLACEMENT}


def verification(path):
    logs=path.read_text(encoding="utf8",errors="replace").splitlines()
    records=[json.loads(v.removeprefix("GGUF verification ")) for v in logs
             if v.startswith("GGUF verification ")]
    check(len(records)==1,"missing weight verification "+str(path))
    return records[0]


def check_request(path,payload,row):
    """Independent ID, request and client arrival check. Never use wall time for decode."""
    raw=load(path/(row["task"]+".json"))
    ids=payload["ids"]
    assert_id=hashlib.sha256(struct.pack(f"<{len(ids)}I",*ids)).hexdigest()
    assert_body=hashlib.sha256(json.dumps(payload["body"]).encode()).hexdigest()
    check(row["input_sha256"]==assert_id and row["request_sha256"]==assert_body,"request digest")
    check(raw["worker"]["tokens_sha256"]==row["tokens_sha256"],"output digest")
    if row["task"]=="warm":
        return
    n=row["delivered"]
    events={int(k):v for k,v in raw["arrivals"].items()}
    check(n>1 and set(events)==set(range(1,n+1)), "incomplete arrival series")
    check(all(events[i+1]>=events[i] for i in range(1,n)), "arrival regression")
    check(events[1]==row["ttft_s"],"first token time")
    check(math.isclose((n-1)/(events[n]-events[1]),row["decode_tps"]),"decode time")
    if row["task"]=="holdout":
        from report import expected_answers, holdout
        grade=holdout.grade(raw["answer"],expected_answers(row["round_id"]))
        check(raw["score"]==grade,"holdout score mismatch")


def placement_record(series,job,a,reference):
    rec={k:a.get(k) for k in PLACEMENT if k not in ("weights","overhead")}
    rec.update({f"weight_{k}":v for k,v in a["weights"].items()})
    rec.update({f"overhead_{k}":v for k,v in a["overhead"].items()})
    return dict(series=series,run=job["label"],matches_gate=a==reference,**rec)


def fixed(folder, dest, tables):
    plan=load(dest/"plan.json")
    check(plan["stage"] in ("short","speed"),dest)
    name=folder.name+"/"+dest.name
    exe=verify(folder)
    model=plan["model"]
    gate_log=folder/(model+"-gate")/"gate-1-B/worker.log"
    baseline=plan.get("placement_control")
    ref=startup(dest/baseline/"live/worker.log" if baseline else gate_log)
    weight_ref=verification(gate_log)
    for path,digest in plan["fingerprints"].items():
        check(sha(path)==digest,"changed component "+path)
    weights=Path(plan["case"]["model"]).stat()
    check(plan["weight"]==[weights.st_size,weights.st_mtime_ns],"changed weights")
    check([j["side"] for j in plan["jobs"]]==list("".join(ORDERS)),name)
    rows=[]
    seen=set()
    data=load(dest/"requests.json")
    plan_sha=sha(dest/"plan.json")
    exe_sha=sha(exe)
    for job in plan["jobs"]:
        path=dest/job["label"]
        if not (path/"complete.json").is_file():
            if path.is_dir():
                tables["exclusions"].append(dict(series=name,run=job["label"],reason="incomplete session"))
            continue
        check(load(path/"complete.json")["plan"]==plan_sha,"changed plan")
        tasks=job.get("tasks",plan["tasks"])
        checked=load(path/"inputs.json")
        check(list(checked)==tasks and checked=={t:data[t] for t in tasks},"different requests")
        check(load(path/"run.json")["exe_sha256"]==exe_sha,"changed executable")
        actual=startup(path/"live/worker.log")
        weight=verification(path/"live/worker.log")
        for key in ("fingerprint","shards"):
            check(weight[key]==weight_ref[key],"GGUF changed")
        placement=placement_record(name,job,actual,ref)
        if baseline:
            placement["matches_fixed_control"]=placement.pop("matches_gate")
            placement["fixed_mib"]=plan["fixed_mib"]
            placement["original_mib"]=plan["original_mib"]
            check(load(path/"show.json")["settings"]["gpu_mib"]==plan["fixed_mib"],"budget drift")
        placement.update(gguf_fingerprint=weight["fingerprint"],shards=weight["shards"],
                         gguf_verify_s=weight["verify_s"],weight_size=weights.st_size,
                         plan_sha256=plan_sha)
        tables["placement"].append(placement)
        evidence=load(path/"evidence.json")
        check(not evidence["fallback"] and set(evidence["groups"])==set(job["enabled"]),path)
        # Normal speed runs log the first successful dispatch per symbol.
        # These counts are not the total number of GPU launches.
        if (path/"dispatch.csv").exists():
            for entry in read(path/"dispatch.csv"):
                entry["log_entries"]=entry.pop("calls")
                tables["dispatch"].append(dict(series=name,run=job["label"],**entry))
        measured=list(observations(path,plan,job))
        check([r["task"] for r in measured]==tasks,"missing task")
        for row in measured:
            check_request(path,checked[row["task"]],row)
            if actual!=ref:
                row["status"]="placement mismatch"
            check(row["result_sha256"] not in seen,"duplicate raw result")
            seen.add(row["result_sha256"])
            if row["status"]!="recorded":
                tables["exclusions"].append(dict(series=name,run=job["label"],task=row["task"],reason=row["status"]))
            rows.append(row)
    if not rows:
        return
    tables["runs"].extend(dict(series=name,**r) for r in rows)
    pairs=list(matched(rows))
    tables["pairs"].extend(dict(series=name,**r) for r in pairs)
    for r in summarize(pairs):
        # Four complete pairs are required for this experiment. Report
        # the numeric values even when direction or acceptance is unresolved.
        complete=r["valid"]==len(ORDERS) and (dest/"done.json").exists()
        if not complete:
            r["sign"]="insufficient"
        tables["summary"].append(dict(series=name,completed=complete,**r))


def gates(work,tables):
    for path in sorted(work.glob("s*/*/*/gate.json")):
        gate=load(path)
        run=path.parent.relative_to(work).as_posix()
        for test,values in (gate.get("changes_pct") or {}).items():
            repeat=(gate.get("repeat_pct") or {}).get(test,{})
            row=dict(run=run,task=test,decision=gate["decision"],threshold_pct=gate["threshold_pct"])
            for k,v in values.items():
                row[k+"_gain_pct"]=v
                row[k+"_repeat_gain_pct"]=repeat.get(k)
                row[k+"_a"]=gate["reference"]["tasks"][test][k]
                row[k+"_b"]=gate["candidate"]["tasks"][test][k]
            row.update(reference=gate["reference"]["exe_sha256"],candidate=gate["candidate"]["exe_sha256"],
                       profile=gate["candidate"]["profile_key"],input_sha256=gate["candidate"]["tasks"][test]["input"])
            tables["gates"].append(row)
        file=path.parent/"holdout.json"
        if file.exists():
            h=load(file)
            m=h["worker"]
            tables["gate-long"].append(dict(run=run,round_id=h["round"],prompt=m["prompt"],cached=m["cached"],
                generated=m["generated"],finish=h["finish"],**h["score"],exe_sha256=h["exe_sha256"],
                profile=h["profile_key"],answer_sha256=h["answer_sha256"],request_sha256=h["request_sha256"],
                wall_s=h["client_s"],decision=gate["decision"]))


def kv(folder,tables):
    for dest in sorted(folder.glob("kv*")):
        for log in [dest/"gate/worker.log",*dest.glob("?/live/worker.log")]:
            if not log.is_file():
                continue
            label=log.parent.name if log.parent.name=="gate" else log.parent.parent.name
            for index,line in enumerate(log.read_text(encoding="utf8",errors="replace").splitlines()):
                if not line.startswith("Startup bandwidth "):
                    continue
                info=json.loads(line.split(" ",2)[2])
                tables["kv-probes"].append(dict(series=dest.name,stage=label,line=index+1,
                    experts=info["gpu_experts"],tile=info["prefill_tile"],slow=info["slow_regions"],**info["gb_s"]))
        if (dest/"done.json").is_file():
            diag=load(dest/"done.json")
            for row in read(dest/"runs.csv"):
                tables["kv-diagnostic"].append(dict(series=dest.name,slow=diag["slow"],**row))

MICRO = ("iq05","iq06","iq07","iq08","proj01","proj02","proj04","proj05","proj06",
         "gqa-ops03","half02","half05","norm-chain01","norm-nano03","i801","i802","i803")


def micro(work,folder,tables):
    symbols={r["symbol"] for r in load(folder/"recipe.json")["rules"]}
    ids={v["sha256"] for v in load(folder/"images.json").values()}
    seen=set()
    for test in MICRO:
        base=work/test
        for row in read(base/"isa.csv"):
            k=row["kernel"]
            key=k,row["module_sha256"]
            if key in seen:
                continue
            seen.add(key)
            row.pop("module",None)
            tables["isa"].append(dict(series=test,s3_selected=k in symbols and key[1] in ids,**row))
        for idx,r in enumerate(read(base/"summary.csv"),2):
            kernel=r.get("kernel",r.get("variant",r.get("arm")))
            check(r.get("bitwise",r.get("all_checks_ok"))=="True" and r.get("guard_ok","True")=="True",
                  (test,idx,kernel))
            entry=dict(series=test,line=idx,case=r.get("case"),kernel=kernel,stage=r.get("stage"),
                timer=r.get("timer",r.get("clock","event_us" if test=="gqa-ops03" else "host_us")),
                T=r.get("t"),K=r.get("k"),rows=r.get("rows"),scope=r.get("scope"),
                packs=r.get("packs",r.get("kv_packs")),matrices=r.get("matrix_launches"),
                screen=r.get("screen",r.get("exploratory")),
                n=r.get("n",r.get("rounds")),median_us=r.get("b_us",r.get("us")),
                min_us=r.get("b_us_min",r.get("min_us")),max_us=r.get("b_us_max",r.get("max_us")),
                sd_us=r.get("b_us_sd",r.get("sd_us")),input_sha256=r.get("input_sha256",r.get("q_sha256")),
                weight_sha256=r.get("weight_sha256"),output_sha256=r.get("output_sha256"),
                module_sha256=r.get("module_sha256"),checked=True)
            ratio=next(k for k in ("speedup","vs_fp","vs_control") if k in r)
            for key in ("","_min","_max"):
                entry["ratio"+key]=r.get(ratio+key)
            for order in ("AB","BA"):
                pct=r.get(order+"_pct",NA)
                entry[order+"_ratio"]=(1+float(pct)/100 if pct!=NA else
                                      r.get(order+"_ratio",r.get(order+"_vs_fp")))
            tables["micro"].append(entry)
    check(symbols=={r["kernel"] for r in tables["isa"] if r["s3_selected"]},"incomplete ISA coverage")


def additional(work,tables):
    for series,base in (("guarded","guarded01/guarded"),("split","split-01")):
        for name in ("summary","pairs","isa"):
            for row in read(work/base/(name+".csv")):
                tables["attention-"+name].append(dict(series=series,**row))
        for row in read(work/("guarded01" if series=="guarded" else base)/"checks.csv"):
            tables["attention-checks"].append(dict(series=series,**row))
    tables["symbol-checks"].extend(read(work/"compare-images.csv"))


def components(work,tables):
    for tag in ("s2","s3","s4"):
        folder=work/tag
        if not (folder/"binary.csv").exists():
            continue
        verify(folder)
        for f in ("binary.csv","modules.csv"):
            for r in read(folder/f):
                tables["components"].append(dict(tag=tag,file=Path(r["Path"]).name,sha256=r["Hash"].lower()))


def publish(work,out):
    tables=defaultdict(list)
    folder=work/"s3"
    if (work/"excluded.csv").is_file():
        tables["exclusions"].extend(read(work/"excluded.csv"))
    gates(work,tables)
    kv(folder,tables)
    micro(work,folder,tables)
    additional(work,tables)
    components(work,tables)
    for tag in ("s3","s4"):
        for manifest in sorted((work/tag).glob("*/plan.json")):
            if load(manifest).get("stage") in ("speed","short"):
                fixed(work/tag,manifest.parent,tables)
    out.mkdir(exist_ok=True,parents=True)
    for label,table in tables.items():
        if table:
            write(out/(label+".csv"),table)
    print(" ".join(f"{label}={len(table)}" for label,table in tables.items()))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("dest",type=Path)
    a=parser.parse_args()
    publish(a.root.resolve()/"shared",a.dest)
