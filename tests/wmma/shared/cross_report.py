"""Reconstruct the cross-engine comparison from trial inputs and raw client events."""
import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
import statistics as stat

import cross
import cross_repeat
import cross_probe
from cross import DECODER, STRATA, check, load, report, replay, sha

METRICS = ("prefill_tps", "decode_tps", "ttft_s", "wall_s", "p50_ms", "p95_ms", "p99_ms")
KEYS = ("model_key", "stage", "task", "pair")
MODES = {"muse": {"auto": "draft+suffix", "dflash": "dflash2", "off": "off", "spud": "off"},
         "nano": {"auto": "dmtp5", "spud": "ngram"},
         "iq3s": {"auto": "mtp+suffix", "dflash": "dflash2", "spud": "mtp-2"}}
MODES["q4"] = MODES["iq3s"]
ORD = ("story", "math", "code", "2k", "8k", "inventory", "rust", "holdout")


def nano_counters(row, log):
    """Match a single MTP_STATS to DONE. Preserve emitted independently of delivered."""
    if not row.get("done7"):
        row["verified"]="loaded; no verification counters" if row["mode"]=="dmtp5" else row["verified"]
        return
    stats=re.findall(
        r"MTP_STATS used=(\d+) accepted=(\d+) drafted=(\d+) cycles=(\d+) emitted=(\d+)"
        r"(?:\r?\n\[ncx\] spec: pred \d+/\d+ accepted, lookup (\d+)/(\d+) accepted, (\d+) tokens)?",log)
    candidates=[v for v in stats if int(v[1])==row["done6"] and int(v[2])==row["done7"]
                and int(v[4])+1==row["generated"] and (not v[7] or int(v[7])==row["generated"])]
    if len(candidates)!=1:
        return
    used,_,_,cycles,emitted,got,trials,_=candidates[0]
    row.update(mtp_used=int(used),rounds=int(cycles),emitted=int(emitted),
               delivered_per_round=int(emitted)/int(cycles) if int(cycles) else None)
    if trials:
        row.update(lookup_proposed=int(trials),lookup_accepted=int(got))


def check_events(raw, row):
    d = row["delivered"]
    if d is None or d < 2:
        return "missing delivery"
    times = {int(i):v for i,v in raw["arrivals"].items()}
    if row["engine"] == "strata":
        if replay.digest(raw["ids"]) != row["tokens_sha256"] or len(raw["ids"]) != raw["reported"]:
            return "output ID mismatch"
        if d+1 == raw["reported"] and row["finish"] == "stop":
            times.pop(d+1, None)
    elif raw["worker"]["tokens_sha256"] != row["tokens_sha256"]:
        return "output ID mismatch"
    if (set(times) != set(range(1,d+1)) or any(times[i+1]<times[i] for i in range(1,d))
            or times[d] > row["wall_s"] or times[d] <= times[1]):
        return "arrival sequence"
    if row.get("ttft_s") != times[1] or not math.isclose((d-1)/(times[d]-times[1]),row["decode_tps"]):
        return "client timing"
    for k in METRICS:
        if row.get(k) is None or row[k]<0 or not math.isfinite(row[k]):
            return "invalid "+k
    return None


@lru_cache(maxsize=4)
def reference(path):
    return load(path/"inputs.json")


def parse(folder, plan, job, failed_dense=False):
    info = load(folder/"run.json")
    engine = info.get("engine","strata")
    key,side = job["model"], job["side"]
    sub = plan["data"][key]
    prior = Path(sub["old"])
    src = load(Path(plan["specs"][key+"-"+side]))
    check((info["cmd"],info["exe_sha256"],info["cli_sha256"])==
          (src["cmd"],src["exe_sha256"],src["cli_sha256"]), "command "+folder.name)
    check(info.get("env")==src.get("env") and info["round"]==sub["round"],"settings")
    requests=load(folder/"inputs.json")
    check(requests=={n:reference(prior)[n] for n in job["tasks"]}, "inputs "+folder.name)
    report.TASKS=tuple(requests)
    rows=list(report.collect(folder,DECODER))
    if failed_dense:
        check(rows and rows[0]["task"]=="session", "missing technical error")
        rows=rows[1:]
    check([r["task"] for r in rows]==job["tasks"],"missing request")
    logpath=folder/("live/worker.log" if engine=="spud" else "worker.log")
    log=logpath.read_text(encoding="utf8", errors="replace")
    symbols=sorted(set(re.findall(r'(?:shared|pipeline) launched "([^"]+)"',log)))
    reused=sorted(set(re.findall(r'shared reused "([^"]+)"',log)))
    startup=next((json.loads(line[18:]) for line in reversed(log.splitlines())
                  if line.startswith("Startup bandwidth ")),{})
    ready = load(folder/"startup.json")
    info_line = ""
    if engine=="spud":
        current,base=(load(p/"show.json") for p in (folder,prior))
        check(all(current.get(k)==base.get(k) for k in ("profile_key","runtime","ple_digest",
                                                       "dflash_digest","speculation","settings")),
              "different snapshot "+folder.name)
    if engine=="strata":
        protocol=(folder/"protocol.log").read_text(encoding="utf8",errors="replace")
        info_line = next((s for s in protocol.splitlines() if s.startswith("INFO ")),"")
    sessions=dict(run=folder.name,model_key=key,engine=engine,side=side,stage=job["stage"],pair=job["pair"],
                  order=job["order"],unix=info["start_unix"],exe_sha256=info["exe_sha256"],
                  tokenizer_sha256=info["cli_sha256"],run_manifest_sha256=sha(folder/"run.json"),
                  tasks=len(requests),show_s=load(folder/"show-time.json")["elapsed_s"] if engine=="spud" else None,
                  startup_s=ready["ready_s"],session_s=load(folder/"elapsed.json")["seconds"],
                  sensors_sha256=sha(folder/"sensors.jsonl") if (folder/"sensors.jsonl").is_file() else None,
                  worker_log_sha256=sha(logpath),symbols=" ".join(symbols),reused=" ".join(reused),
                  slow_regions=startup.get("slow_regions"),scratch_gb_s=startup.get("gb_s",{}).get("scratch"),
                  worker_info=info_line)
    if engine=="spud":
        sessions.update(profile_key=current["profile_key"],ple_digest=current.get("ple_digest"),
                        profile_status=current["profile_status"])
    for r in rows:
        name=r["task"]
        payload=requests[name]
        body=payload["body"]
        raw=load(folder/(name+".json"))
        r.update(model_key=key,stage=job["stage"],order=job["order"],seed=body["seed"],
                 temperature=body["temperature"],top_k=body.get("top_k",1),top_p=body.get("top_p"),
                 result_sha256=sha(folder/(name+".json")),sent_direct_ids=engine=="strata")
        if engine=="spud":
            r.update(worker_greedy=raw["worker"].get("greedy"))
        if engine=="strata" and key=="nano":
            nano_counters(r,log)
        errors=[]
        if r["status"]!="recorded":
            errors.append(r["status"])
        if (r["input_sha256"]!=replay.digest(payload["ids"]) or r["prompt"]!=len(payload["ids"])
                or r["request_sha256"]!=hashlib.sha256(json.dumps(body).encode()).hexdigest()
                or r["output_limit"]!=body["max_tokens"] or r["cached"]!=0):
            errors.append("request or prefix")
        if r["mode"]!=MODES[key][side]:
            errors.append("runtime mode")
        if r.get("ctx")!=262144 or not all(r.get(k) in ("q8","int8","q8_0") for k in ("kv_k","kv_v")):
            errors.append("context or KV")
        if name!="warm" and engine=="spud" and key in ("iq3s","q4"):
            old=load(prior/(name+".json"))["worker"]
            if any(raw["worker"].get(k)!=old.get(k) for k in ("gpu_experts","prefill_tile","threads","greedy")):
                errors.append("runtime placement or sampling")
            if not symbols:
                errors.append("missing pipeline dispatch")
        if name!="warm" and (reason:=check_events(raw,r)):
            errors.append(reason)
        if name in ("2k","8k") and r["delivered"]!=128:
            errors.append("short greedy completion")
        r["status"]=", ".join(errors) or "recorded"
    return rows,sessions


def statistics(values):
    if len(values)<1:
        return {}
    mean=stat.mean(values)
    sd=stat.stdev(values) if len(values)>1 else None
    return dict(median=stat.median(values),low=min(values),high=max(values),sd=sd,
                cv_pct=sd/abs(mean)*100 if sd is not None and mean else None)


def verdict(group,metric,stats):
    if len(group)!=4 or group[0]["stage"]!="short":
        return "insufficient"
    if sorted(v["order"] for v in group)!=["AB","AB","BA","BA"]:
        return "order"
    changes=[r[metric+"_pct"] for r in group]
    if not (min(changes)>0 or max(changes)<0):
        return "mixed"
    effect=abs(stat.median(changes))
    cvs=[stats[k+"_cv_pct"] for k in ("strata","spud")]
    if None in cvs or effect<3 or effect<=max(cvs):
        return "noise"
    higher=metric.endswith("_tps")
    return "spud" if (changes[0]>0)==higher else "strata"

def pairwise(records):
    values=defaultdict(dict)
    for r in records:
        if r["task"]=="warm" or r.get("probe"):
            continue
        group=values[tuple(r[k] for k in KEYS)]
        check(r["side"] not in group, "duplicate run")
        group[r["side"]]=r
    for identity,by_side in values.items():
        b=by_side.get("spud")
        if not b:
            continue
        for side in STRATA[b["model_key"]]:
            a=by_side.get(side)
            if not a:
                continue
            check(all(a[k]==b[k] for k in ("prompt","input_sha256","request_sha256",
                                         "temperature","seed","output_limit","order")), identity)
            rec=dict(zip(KEYS,identity))
            rec.update(opponent=side,order=a["order"],strata_run=a["run"],spud_run=b["run"],
                       prompt=a["prompt"],input_sha256=a["input_sha256"],request_sha256=a["request_sha256"],
                       same_ids=a["tokens_sha256"]==b["tokens_sha256"],
                       same_length=a["delivered"]==b["delivered"],
                       valid=a["status"]==b["status"]=="recorded",
                       strata_status=a["status"], spud_status=b["status"])
            for field in ("delivered","generated","mode","accepted","proposed","verified","hits","total"):
                for tag,value in (("strata",a),("spud",b)):
                    rec[field+"_"+tag]=value.get(field)
            for field in METRICS:
                av,bv=a.get(field),b.get(field)
                rec.update({field+"_strata":av,field+"_spud":bv})
                if av is not None and bv is not None:
                    rec[field+"_diff"]=bv-av
                    rec[field+"_pct"]=100*(bv/av-1) if av else None
            yield rec


def annotate_usage(records, pairs):
    """One Spud request can support several comparisons but is still one run."""
    participants={(p[k+"_run"],p["task"]) for p in pairs if p["valid"]
                  for k in ("strata","spud")}
    for r in records:
        r["used_in_valid_pair"]=(r["run"],r["task"]) in participants


def summarize(pairs):
    groups=defaultdict(list)
    keys=["model_key","stage","opponent","task","prompt"]
    for r in pairs:
        groups[tuple(r[k] for k in keys)].append(r)
    for key,data in groups.items():
        for metric in METRICS:
            valid=[p for p in data if p["valid"] and p.get(metric+"_pct") is not None]
            out=dict(zip(keys,key))
            out.update(metric=metric,n=len(valid),attempted=len(data),
                       same_ids=sum(int(r["same_ids"]) for r in valid),
                       same_length=sum(int(r["same_length"]) for r in valid))
            for tag in ("strata","spud","diff","pct"):
                vals=[r[metric+"_"+tag] for r in valid]
                out.update({tag+"_"+k:v for k,v in statistics(vals).items()})
            for tag in ("strata","spud"):
                out["outputs_"+tag]=[r["delivered_"+tag] for r in valid]
                out["verified_"+tag]=[r["verified_"+tag] for r in valid]
            for order in ("AB","BA"):
                eligible=[v[metric+"_pct"] for v in valid if v["order"]==order]
                if eligible:
                    out[order+"_pct"]=stat.median(eligible)
            out["verdict"]=verdict(valid,metric,out)
            yield out


def provenance(lab, plan):
    root=lab.parents[1]
    for key, src in plan["specs"].items():
        job=load(Path(src))
        model, side=key.split("-",1)
        path=Path(plan["data"][model]["profile"])
        screen=Path(plan["data"][model]["old"])/"show.json"
        flags=job["cmd"][1:]
        clean=[Path(v).name if "/" in v or "\\" in v else v for v in flags]
        row=dict(model=model,side=side,executable=Path(job["cmd"][0]).name,
                 sha256=job["exe_sha256"],tokenizer=job["cli_sha256"],family=job["family"],
                 model_file=Path(job["model"]).name,arguments=json.dumps(clean),
                 request_set_sha256=sha(screen.parent/"inputs.json"),round=plan["data"][model]["round"],
                 plan_sha256=sha(lab/"schedule.json"), score_decoder_sha256=sha(DECODER))
        if side=="spud":
            row.update(settings=json.dumps(load(screen)["settings"],sort_keys=True),
                       profile_sha256=sha(path),env=json.dumps(job["env"],sort_keys=True))
        yield row


def recorded_assets(lab,plan):
    """Do not reread 100+ GiB of model data during measurement."""
    import csv
    def read(path):
        with path.open(encoding="utf-8-sig",newline="") as f:
            return list(csv.DictReader(f))
    root=lab.parents[1]
    original={(i["name"],int(i["size"])):i["sha256"] for i in read(root/"weights.csv")}
    special={int(i["trunk_bytes"]):i["trunk_sha256"] for i in read(root/"unsloth/v35-trunk.csv")}
    packed={str(Path(i["Path"]).resolve()):i["Hash"].lower() for label in
            ("pipeline/model-hash.csv","pipeline/q4/model-hash.csv") for i in read(root/label)}
    for filename,(size,stamp) in plan["assets"].items():
        p=Path(filename)
        digest=original.get((p.name,size)) or packed.get(filename)
        if p.name=="trunk.gguf":
            digest=special.get(size)
        yield dict(name=p.name,group=p.parent.name if p.name=="trunk.gguf" else None,
                   bytes=size,modified_ns=stamp,historical_sha256=digest,
                   extent_unchanged=cross.metadata(p)==[size,stamp])


def directory_assets(plan):
    """Hash multi-file data after measurement. These were not startup hashes."""
    entries=defaultdict(set)
    for key, source in plan["specs"].items():
        args=load(Path(source))["cmd"]
        for flag in ("--pack","--mtp"):
            if flag in args:
                folder=Path(args[args.index(flag)+1])
                check(folder.is_dir(), "missing input directory")
                entries[flag,folder].add(key)
    for (flag,folder),keys in entries.items():
        for p in sorted(folder.rglob("*")):
            if not p.is_file():
                continue
            size,stamp=cross.metadata(p)
            digest=sha(p)
            check(cross.metadata(p)==[size,stamp], "input changed during audit")
            yield dict(configurations=" ".join(sorted(keys)),argument=flag,
                       file=p.relative_to(folder).as_posix(),bytes=size,modified_ns=stamp,
                       predates_schedule=stamp<plan["created"]*1e9,post_run_sha256=digest)


def replacement_jobs(lab,plan,stamp):
    path=lab/"replacement.json"
    if not path.exists():
        return set()
    record=load(path)
    check(record["plan"]==stamp and record["limit"]==1,"replacement scope")
    check(record["rule_sha256"]==sha(cross_repeat.__file__),"changed technical rule")
    check(record["jobs"]==cross_repeat.candidates(lab,plan),"unplanned replacement")
    return {v["label"] for v in record["jobs"]}


def all_jobs(lab, plan, key):
    """Keep the entire old block in the audit, including discarded reference runs."""
    repeated=replacement_jobs(lab,plan,key)
    probes=[]
    if (lab/"probe.json").is_file():
        manifest=load(lab/"probe.json")
        check(manifest==cross_probe.manifest(lab,plan),"changed probe or scope")
        probes=manifest["jobs"]
    probed={j["label"] for j in probes}
    for j in plan["jobs"]:
        label=j["label"]
        yield j, "", label in repeated or label in probed, label in probed
    for j in plan["jobs"]:
        if j["label"] in repeated:
            yield j, "-replacement", False, False
    for j in probes:
        yield j, "-probe", False, True


def startup_checks(folder):
    """Show all attempts. Looking only at the last allocation hides a downgrade."""
    log=(folder/"live/worker.log").read_text(encoding="utf8",errors="replace")
    logs=[json.loads(line[18:]) for line in log.splitlines() if line.startswith("Startup bandwidth ")]
    for i,v in enumerate(logs,1):
        row=dict(run=folder.name,attempt=i,last=i==len(logs),gpu_experts=v["gpu_experts"],
                 prefill_tile=v["prefill_tile"],min_gpu_gb_s=v["min_gpu_gb_s"],
                 slow_regions=" ".join(v["slow_regions"]) or "none",elapsed_ms=v["elapsed_ms"])
        for k,rate in v["gb_s"].items():
            row[k+"_gb_s"]=rate
        yield row


def check_serial(sessions, rows):
    """Check observed timestamps, not just AB/BA strings from the plan."""
    previous=0
    requests=defaultdict(list)
    for row in rows:
        requests[row["run"]].append(row)
    for session in sessions:
        name=session["run"]
        start=session["unix"]
        check(start>=previous, "run order or session overlap "+name)
        end=start+session["session_s"]
        check(len(requests[name])==session["tasks"], "unaccounted request "+name)
        for row in requests[name]:
            check(start <= row["start_unix"] and row["wall_s"] >= 0, "request overlap "+name)
            start=row["start_unix"]+row["wall_s"]
        check(start<=end, "request outside session "+name)
        previous=end


def publish(lab,dest,final=False):
    dest.mkdir(parents=True,exist_ok=True)
    path=lab/"schedule.json"
    plan=load(path)
    cross.validate(plan)
    key=sha(path)
    tables=defaultdict(list)
    tables["versions"]=list(provenance(lab,plan))
    tables["weights"]=list(recorded_assets(lab,plan))
    unique=set()
    incomplete=0
    for job,suffix,removed,dense in all_jobs(lab,plan,key):
        name=job["label"]+suffix
        replacement=bool(suffix)
        failed_dense=removed and dense and job["side"]=="spud"
        completed=[]
        for folder in [lab/name,*sorted(lab.glob(name+"-retry*"))]:
            if (folder/"error.txt").is_file():
                error=(folder/"error.txt").read_text(encoding="utf8").strip().splitlines()[-1]
                tables["exclusions"].append(dict(run=folder.name,reason=error))
                # The original session is retained *only* in the technical exclusions.
                if failed_dense and folder.name==name and error==cross_probe.FAILURE:
                    completed.append(folder)
            elif (folder/"complete.json").exists():
                marker=load(folder/"complete.json")
                check(marker["plan"]==key, "schedule changed")
                if replacement and dense:
                    check(marker.get("probe")==cross_probe.PROBE, "missing probe")
                completed.append(folder)
        if not completed:
            incomplete+=1
            if final:
                tables["exclusions"].append(dict(run=name,reason="no complete session"))
            continue
        check(len(completed)==1, "duplicate session "+name)
        rows,session=parse(completed[0],plan,job,failed_dense)
        if dense and replacement:
            check(rows[-1]["task"]==cross_probe.PROBE and rows[-1]["status"]=="recorded",
                  "failed post-run check")
        session.update(replacement=replacement,removed=removed,post_probe=dense and replacement)
        tables["sessions"].append(session)
        if job["side"]=="spud" and job["model"] in ("iq3s","q4"):
            tables["startup-guards"].extend(startup_checks(completed[0]))
        for r in rows:
            probe=dense and replacement and r["task"]==cross_probe.PROBE
            r.update(replacement=replacement,removed=removed,probe=probe)
            if probe:
                r["status"]="dispatch probe after measurements (non-sample)"
            if removed and r["task"]!="warm" and r["status"]=="recorded":
                reason="missing dense group" if dense else "placement"
                r["status"]=f"technical exclusion of entire ordered block ({reason})"
            check(r["result_sha256"] not in unique, "duplicate measurement")
            unique.add(r["result_sha256"])
            tables["runs"].append(r)
            if r["status"]!="recorded":
                tables["exclusions"].append(dict(run=r["run"],task=r["task"],reason=r["status"]))
    if final and not incomplete:
        check_serial(tables["sessions"],tables["runs"])
    tables["pairs"]=list(pairwise(r for r in tables["runs"] if not r["removed"]))
    annotate_usage(tables["runs"],tables["pairs"])
    if any(r["removed"] for r in tables["runs"]):
        tables["excluded-pairs"]=list(pairwise(r for r in tables["runs"] if r["removed"]))
    tables["summary"]=list(summarize(tables["pairs"]))
    if final and not incomplete:
        tables["directory-assets"]=list(directory_assets(plan))
    if not tables["exclusions"]:
        (dest/"exclusions.csv").write_text("run,task,reason\n",encoding="utf8")
    for name,rows in tables.items():
        report.write(dest/(name+".csv"), rows)
    print("missing",incomplete,*(f"{k}={len(v)}" for k,v in tables.items()))
    for row in tables["exclusions"][:8]:
        print(row)
    if final and incomplete:
        raise SystemExit(1)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("trial",type=Path)
    ap.add_argument("output",type=Path)
    ap.add_argument("--final",action="store_true")
    args=ap.parse_args()
    publish(args.trial.resolve(),args.output.resolve(),args.final)
