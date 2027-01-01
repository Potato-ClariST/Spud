"""Check cold-start experiments, export placement and routing evidence separately from timings."""
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"verify"))
from summarize import load, write


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def starts(root, export):
    result=[]
    routes=[]
    builds=[]
    for exe in [root.parent/"matrix-r3"/"cliI.exe",*sorted(root.glob("cli?.exe"))]:
        objects=sorted((exe.parent/("objects-"+exe.stem)).glob("*.hsaco"))
        builds.append(dict(name=exe.name,sha256=sha(exe),**{p.name:sha(p) for p in objects}))
    write(export/"binaries.csv",builds)
    for plan in sorted(root.glob("*/plan.json")):
        folder=plan.parent
        p=load(plan)
        if p.get("suite")!="restart" or not p.get("complete"):
            continue
        if not p["unchanged"]:
            raise ValueError("changed profile")
        reference={}
        for i,order in enumerate(p["order"]):
            if order!=p["order"][0][::1 if i%2==0 else -1]:
                raise ValueError("order drift")
            for arm in order:
                d=folder/(str(i+1)+arm)
                lines=(d/"live/worker.log").read_text(encoding="utf8").splitlines()
                def entries(label):
                    return [json.loads(s[len(label):]) for s in lines if s.startswith(label)]
                def field(label):
                    records=entries(label)
                    return records[-1] if records else {}
                startup=field("Expert preload ")
                weights=field("Startup weights ")
                cap=field("Startup capacity ")
                log=load(d/"run.json")
                stages=entries("Prompt slots ")
                decode=[s.split()[-1] for s in lines if s.startswith("Decode counts ")]
                if bool(startup)!=("--preload-experts" in log["serve_flags"]):
                    raise ValueError("inactive preload")
                for j,(name,body,ids) in enumerate(load(folder/"inputs.json")):
                    r=load(d/(name+".json"))
                    m=r["worker"]
                    signature=(r["request_sha256"],r["input_sha256"],r["tokens_sha256"],
                        r["answer_sha256"],r["profile_key"],r["exe_sha256"],m["ctx"],m["gpu_experts"],
                        m["kv_k"],m["kv_v"],m["prefill_tile"],m["configured_depth"],m["mtp"]["accepted"],
                        m["mtp"]["verified_rows"],m["mtp"]["proposed"],m["generated"],m["prompt"])
                    if (signature!=reference.setdefault(name,signature) or r["exclusions"] or
                        p["exe"].lower()!=r["exe_sha256"].lower() or m["cached"]!=0 or
                        m["prompt"]!=len(ids) or m["generated"]!=body["max_tokens"] or
                        m["configured_depth"]!="mtp-2" or m["stop_rollback"]):
                        raise ValueError("invalid cold pair "+str(d))
                    if j==0:
                        result.append(dict(group=folder.name,pair=i+1,arm=arm,first=name,
                            ready_s=load(d/"startup.json")["ready_s"],parallel=weights.get("parallel",False),
                            attempts=len(entries("Startup weights ")),prefill_tile=m["prefill_tile"],
                            resume=any(l.startswith("Expert resume:") for l in lines),
                            stamp=p.get("tile") if arm=="R" else None,
                            gpu_experts=m["gpu_experts"],ctx=m["ctx"],gpu_allocated=m["gpu_allocated"],
                            slots_changed=startup.get("changed"),permanent_bytes=startup.get("bytes"),
                            historical_routes=startup.get("historical_routes"),
                            prior_prefix_hits=startup.get("historical_hits_before"),
                            prior_selected_hits=startup.get("historical_hits_after"),
                            min_slots=min(startup.get("capacities",[None])),max_slots=max(startup.get("capacities",[None])),
                            counts_sha256=p["prior"] if m["expert_history_seeded"] else None,
                            decode_sha256=p.get("decode_prior") if "--preload-decode-rows" in log["serve_flags"] else None,
                            **cap,**{k:v for k,v in weights.items() if k!="parallel"}))
                    if stages:
                        stage=stages[j]
                        routes.append(dict(group=folder.name,pair=i+1,arm=arm,task=name,
                            permanent_pct=100*stage["resident"]/stage["routes"],**stage,
                            committed_sha256=decode[j],output_sha256=r["tokens_sha256"]))
    write(export/"startup.csv",result)
    if routes:
        write(export/"routes.csv",routes)


def gates(root,export):
    rows=[]
    for d in sorted([*root.glob("gate-*"), *root.glob("long-*")]):
        if not d.is_dir() or not (d/"plan.json").exists():
            continue
        plan=load(d/"plan.json")
        if not plan.get("unchanged"):
            continue
        for part in ("quick","long"):
            path=d/part
            if not (path/"worker.log").exists():
                continue
            lines=(path/"worker.log").read_text(encoding="utf8").splitlines()
            if not any(s.startswith("Expert preload {") for s in lines):
                raise ValueError("preload absent "+str(path))
            gate=load(path/"gate.json") if (path/"gate.json").exists() else {}
            for key in ("story","math","code","story-repeat","math-repeat","code-repeat","holdout"):
                if not (path/(key+".json")).exists():
                    continue
                item=load(path/(key+".json"))
                m=item["worker"]
                diff=gate.get("repeat_pct" if key.endswith("-repeat") else "changes_pct",{}).get(key.split("-")[0],{})
                old=root.parent/"matrix-r3"/("gate-I-"+d.name.split("-")[2])/"quick"/(key+".json")
                same=None
                if key in ("story","math","code") and old.exists():
                    same=all(item[k]==load(old)[k] for k in ("request_sha256","input_sha256","channels_sha256"))
                rows.append(dict(run=d.name,task=key,profile=item["profile_key"],exe=item["exe_sha256"],
                    request=item["request_sha256"],input=item.get("input_sha256"),answer=item.get("answer_sha256"),
                    output=m.get("tokens_sha256"),score=item.get("score"),round=item.get("round"),
                    channels=item.get("channels_sha256"),matches_r3=same,prefill_tps=item["timings"].get("prefill_tps"),
                    decision=gate.get("decision"),prefill_change=diff.get("prefill_tps"),
                    decode_change=diff.get("decode_tps"),ttft_reduction=diff.get("ttft_s"),
                    client_s=item["client_s"],**{k:m.get(k) for k in ("prompt","generated","cached",
                    "gpu_experts","ctx","kv_k","kv_v","ttft_s","decode_tps","p95_ms","mapped_bytes",
                    "gpu_allocated","peak_dxgi","peak_working_set","expert_history_seeded","stop_rollback")}))
    if rows:
        write(export/"gates.csv",rows)


if __name__=="__main__":
    raw,out=map(Path,sys.argv[1:])
    starts(raw,out)
    gates(raw,out)
    retries=[]
    for log in sorted(raw.glob("*/**/worker.log")):
        def entries(label):
            return [json.loads(s[len(label):]) for s in log.read_text(encoding="utf8").splitlines() if s.startswith(label)]
        probes=entries("Startup bandwidth ")
        if len(probes)<2:
            continue
        for i,data in enumerate(probes):
            retries.append(dict(log=log.relative_to(raw).as_posix(),attempt=i+1,count=data["gpu_experts"],
                tile=data["prefill_tile"],**{k:data["gb_s"].get(k) for k in
                    ("draft_gate","draft_up","draft_down","mapped_host")}))
    if retries:
        write(out/"reloads.csv",retries)
