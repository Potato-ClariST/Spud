"""Export the original speed gate values separately from plain client comparisons."""
import json
from pathlib import Path
import sys

from stats import save


def load(path):
    return json.loads(path.read_bytes())


def record(source, task, data, gate, plan):
    w = data["worker"]
    if w["speculation"]=="ngram":
        speculative = w.get("lookup") or {}
    elif w["speculation"].startswith("mtp"):
        speculative = w.get("mtp") or {}
    elif w["speculation"]=="dflash2":
        speculative = w.get("dflash2") or {}
    else:
        speculative = {}
    score = data.get("score", {})
    changes = gate.get("changes_pct", {}).get(task, {})
    result = dict(source=source, task=task, mode=w["speculation"], profile=plan.get("profile","N/A"),
                  binary=plan["exe"], input_sha256=data.get("input_sha256","N/A"),
                  request_sha256=data["request_sha256"], answer_sha256=data.get("answer_sha256","N/A"),
                  finish=data["finish"], client_s=data["client_s"],
                  prefill_tps=data["timings"]["prefill_tps"], engine_decode_tps=data["timings"]["decode_tps"],
                  client_decode_tps=data.get("client_decode_tps","N/A"),
                  decision=gate.get("decision","N/A"), round=data.get("round","N/A"),
                  hits=score.get("hits","N/A"), total=score.get("total","N/A"),
                  exact=score.get("exact","N/A"),
                  client_ttft_s=data.get("client_ttft_s","N/A"),
                  retained_pairs=w.get("retained_pairs","N/A"),
                  read_hits=w.get("window_cache",{}).get("hits","N/A"),
                  read_fills=w.get("window_cache",{}).get("fills","N/A"),
                  packed_kv="--packed-kv" in plan["cmd"] if "cmd" in plan else "N/A")
    for key in ("prefill_tps","decode_tps","ttft_s"):
        result[key+"_gain_pct"] = changes.get(key, "N/A")
        result[key+"_repeat_pct"] = (gate.get("repeat_pct") or {}).get(task, {}).get(key, "N/A")
    for key in ("prompt","generated","cached","ctx","kv_k","kv_v","tokens_sha256","ttft_s","p95_ms",
                "mapped_triples","mapped_bytes","gpu_experts","gpu_allocated","peak_dxgi","peak_working_set"):
        result[key] = w.get(key,"N/A")
    for key in ("steps","draft_steps","proposed","accepted","verified_rows","draft_s","verify_s","catchup_s"):
        result[key] = speculative.get(key,"N/A")
    for field in ("borrowed_slots","decode_promotions","decode_mapped_gb_per_tok","decode_promotion_gb_per_tok"):
        result[field]=w.get(field,"N/A")
    counts = speculative.get("accepted")
    turns = sum(counts) if isinstance(counts,list) and counts else 0
    result["rounds_from_histogram"] = turns or "N/A"
    if not turns:
        turns=speculative.get("rounds",0)
    result["verification_rounds"]=turns or "N/A"
    for key in ("hit_bytes","written_bytes"):
        result["window_"+key]=w.get("window_cache",{}).get(key,"N/A")
    result["accepted_tokens"] = sum(i*n for i,n in enumerate(counts)) if isinstance(counts,list) else result["accepted"]
    result["generated_per_round"] = w["generated"]/turns if turns else "N/A"
    # Stop tokens are retained in the engine digest before rollback, but
    # never delivered. Only reconstruct endpoints from complete live events.
    raw=data.get("arrivals",{})
    n=len(raw)
    result["delivered"]=result["delivered_per_round"]="N/A"
    for level in (50,95,99):
        result[f"delivery_p{level}_ms"]="N/A"
    if n>1:
        if not (w["generated"]==n or (w["generated"]==n+1 and data["finish"]=="stop")):
            raise ValueError("unexplained missing events")
        stamps=[raw[str(i)] for i in range(1,n+1)]
        gaps=sorted(1000*(b-a) for a,b in zip(stamps,stamps[1:]))
        if gaps[0]<0 or stamps[-1]<=stamps[0]:
            raise ValueError("unordered token deliveries")
        result["delivered"]=n
        result["delivered_per_round"]=(n-1)/turns if turns else "N/A"
        result["client_ttft_s"]=stamps[0]
        result["client_decode_tps"]=(n-1)/(stamps[-1]-stamps[0])
        for level in (50,95,99):
            result[f"delivery_p{level}_ms"]=gaps[((n-1)*level+99)//100-1]
    for key in ("decode_mapped_gb_per_tok","decode_pageable_gb_per_tok","decode_staged_bytes",
                "prefill_staged_bytes","prefill_promotion_bytes","refreshed"):
        result[key] = w.get(key,"N/A")
    peaks=w.get("peaks",{})
    if "dxgi_local" in peaks:
        result["peak_dxgi"]=peaks["dxgi_local"]
    if "process_peak_working_set" in peaks:
        result["peak_working_set"]=peaks["process_peak_working_set"]
    for phase in ("prefill","decode"):
        counts=w.get(phase+"_hits") or {}
        for tier in ("vram","mapped","pageable"):
            result[phase+"_"+tier+"_routes"]=counts.get(tier,"N/A")
    return result


def records(folder):
    plan = load(folder/"plan.json")
    if not plan.get("unchanged"):
        raise ValueError(folder)
    if (folder/"quick").exists():
        gate = load(folder/"quick/gate.json")
        for task in gate["candidate"]["tasks"]:
            yield record(folder.name, task, load(folder/f"quick/{task}.json"), gate, plan)
            repeat=folder/f"quick/{task}-repeat.json"
            if repeat.exists():
                yield record(folder.name,task+"-repeat",load(repeat),gate,plan)
        source=folder/"quick"
    else:
        source = folder/"long" if (folder/"long").exists() else folder
    if (source/"holdout.json").exists():
        data = load(source/"holdout.json")
        if "input_sha256" not in data:
            from models import tokens, digest, sha
            from bench_long_holdout import archive, request
            cli = Path(plan["argv"][2])
            if sha(cli)!=plan["exe"]:
                raise ValueError("wrong tokenizer binary")
            body = request(archive(data["round"])[0],4096)
            from bench_spud_long import digest as request_digest
            if request_digest(json.dumps(body))!=data["request_sha256"]:
                raise ValueError("holdout request changed")
            ids = tokens(str(cli),plan["case"]["model"],body)
            if len(ids)!=data["worker"]["prompt"]:
                raise ValueError("holdout token count changed")
            data["input_sha256"] = digest(ids)
        yield record(folder.name, "holdout", data, {}, plan)


if __name__ == "__main__":
    save(Path(sys.argv[1]), [row for name in sys.argv[2:] for row in records(Path(name))])
