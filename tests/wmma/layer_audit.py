"""Collect isolated speed-gate and teacher-forcing evidence, separate from timings."""
import argparse
import csv
import json
from collections import Counter, defaultdict
import re
from pathlib import Path

from report import load, sha, write


def startups(root):
    for lab,pattern in (("sharedpref","compare-speed-*"),("sharedpref","compare-repeat-*"),
                        ("overlap","layers-*"),("iqfix","fixed-speed-*"),("iqfix","gs-speed-*"),
                        ("direct","direct-speed-*")):
        for folder in sorted(p for p in (root/lab).glob(pattern) if p.is_dir()):
            log=folder/"live/worker.log"
            if not log.exists() or not (folder/"elapsed.json").exists():
                continue
            parts={}
            with log.open(encoding="utf8",errors="replace") as stream:
                for line in stream:
                    if line.startswith("Serving spud on "):
                        break
                    m=re.match(r"^(Startup (?:weights|timing|capacity|bandwidth)|Kernel settings|Serving settings) (\{.+\})$",line.rstrip())
                    if m:
                        parts[m[1]]=json.loads(m[2])
            warm=load(folder/"warm.json") if (folder/"warm.json").is_file() else {}
            weights=parts.get("Startup weights",{})
            timing=parts.get("Startup timing",{})
            capacity=parts.get("Startup capacity",{})
            kernels=parts.get("Kernel settings",{})
            cfg=parts.get("Serving settings",{})
            bw=parts.get("Startup bandwidth",{})
            yield dict(lab=lab,run=folder.name,log_sha256=sha(log),
                ready_s=load(folder/"startup.json").get("ready_s"),
                show_s=load(folder/"show-time.json").get("elapsed_s"),
                prepare_s=timing.get("prepare_s"),load_and_probe_s=timing.get("load_and_probe_s"),
                weight_load_s=weights.get("elapsed_s"),host_read_s=weights.get("host_read_s"),
                host_alloc_s=weights.get("host_alloc_s"),host_elapsed_s=weights.get("host_elapsed_s"),
                device_stage_s=weights.get("device_stage_s"),upload_copies=weights.get("upload_copies"),
                dxgi_margin=capacity.get("dxgi_margin"),gpu_experts=bw.get("gpu_experts"),
                prefill_tile=bw.get("prefill_tile"),rdna4=kernels.get("rdna4"),
                grouped=kernels.get("gpu_prompt_groups"),stream=kernels.get("stream_experts"),
                prompt16=kernels.get("prompt16"),speculation=cfg.get("speculation"),
                warm_prompt=warm.get("prompt"),warm_wall_s=warm.get("wall_s",warm.get("client_s")),
                probe_gb_s=json.dumps(bw.get("gb_s",{}),sort_keys=True))


def counts(lab,pattern):
    for folder in sorted(p for p in lab.glob(pattern) if p.is_dir()):
        raw=(folder/"live/worker.log").read_text(encoding="utf8",errors="replace")
        table=defaultdict(Counter)
        for line in raw.splitlines():
            m=re.search(r"i8-prefill geometry (\w+) (\d+) (\d+) .* (true|false)$",line.strip())
            if m:
                r=table[int(m[2])]
                flag="prepared" if m[4]=="true" else "other"
                r[flag]+=1
                r[flag+"_pairs"]+=int(m[3])
                r[flag+"_"+m[1]]+=1
            m=re.search(r'i8-prefill (early \w+|pack|reuse) tokens=(\d+)',line)
            if m:
                table[int(m[2])][m[1].split()[0]]+=1
            m=re.search(r'(fp16|i8)-prefill launched "([^"]+)" tokens=(\d+) pairs=(\d+)',line)
            if m:
                r=table[int(m[3])]
                r[m[1]+"_launches"]+=1
                r[m[1]+"_pairs"]+=int(m[4])
                r[m[2]]+=1
        for t,stats in sorted(table.items()):
            yield dict(run=folder.name,t=t,trace_sha256=sha(folder/"live/worker.log"),**stats)


def gates(root):
    for lab in ("sharedpref","overlap","iqfix","direct"):
        d=root/lab
        for out in sorted(p for p in d.glob("gate-*") if p.is_dir()):
            text=(out/"worker.log").read_text(encoding="utf8",errors="replace") if (out/"worker.log").is_file() else ""
            launched=" ".join(sorted(set(re.findall(r'fp16-prefill launched "([^"]+)"',text))))
            prepared=" ".join(sorted(set(re.findall(r'i8-prefill hit "([^"]+)"',text))))
            applied=re.findall(r"Loading (\d+) GPU experts",text)
            reloads=re.findall(r"Low DXGI margin \((\d+) MiB, reserve (\d+) MiB\)",text)
            counters=dict(requested=int(applied[0]) if applied else None,
                          loaded=int(applied[-1]) if applied else None,
                          low_margin_mib=int(reloads[-1][0]) if reloads else None)
            meta=load(out/"gate.json") if (out/"gate.json").exists() else {}
            base=dict(experiment=lab,variant=out.name.removeprefix("gate-"),**counters,
                      exec_sha256=sha(d/"spud-prefill.exe"),
                      decision=meta.get("decision","placement mismatch" if reloads else "failed"),
                      gains=" ".join(meta.get("gains",[])),regressions=" ".join(meta.get("regressions",[])))
            before=d/(out.name+"-before.json")
            after=d/(out.name+"-after.json") if lab=="sharedpref" else d/(out.name+"-reference.json")
            for key,path in (("before",before),("after",after)):
                base[key+"_sha256"]=sha(path) if path.exists() else None
            base.update(half_launched=launched,int8_prepared=prepared)
            found=False
            for file in sorted(out.glob("*.json")):
                if file.stem not in ("warm","story","math","code","story-repeat","math-repeat","code-repeat","holdout"):
                    continue
                r=load(file)
                m=r["worker"]
                found=True
                yield dict(base,task=file.stem,input_sha256=r.get("input_sha256"),result_sha256=sha(file),
                           profile_key=r.get("profile_key"),mode=m["speculation"],n=m["prompt"],cached=m["cached"],
                           generated=m["generated"],output_sha256=m.get("tokens_sha256"),
                           worker_ttft_s=m["ttft_s"],worker_decode_tps=r["timings"]["decode_tps"],
                           prefill_tps=r["timings"]["prefill_tps"],finish=r["finish"],round_id=r.get("round"),
                           exact=r.get("score",{}).get("exact"))
            if not found:
                yield dict(base,task="startup")


def teacher(d):
    folder=d/"teacher-grouped"
    defn=load(folder/"definition.json")
    expected={"full":0,"iq3s":8,"tail":32,"last":39,"compact":0}
    choice=load(d.parent/"iqfix"/"choice.json")
    if {f.stem[7:] for f in folder.glob("scores-*.json")}!={*expected,"base2","half"}:
        raise ValueError("incomplete scores")
    def evidence(key):
        text=(folder/(key+".log")).read_text(encoding="utf8",errors="replace")
        with (folder/(key+"-env.csv")).open(encoding="utf-8-sig") as src:
            env={r["Name"]:r["Value"] for r in csv.DictReader(src)}
        active=key in expected
        config=dict(SPUD_TRIAL_SERIAL="0",SPUD_I8_TRACE="1",SPUD_I8_PREFILL="iq3" if active else "off")
        if active:
            config.update(SPUD_I8_SCHEDULE="2",SPUD_I8_REUSE="1",SPUD_I8_MIN_PAIRS="1",
                          SPUD_I8_EARLY="1",SPUD_I8_DEFER="1",SPUD_I8_FROM_LAYER=str(expected[key]))
        if key=="compact":
            config["SPUD_I8_LAYOUT"]=str(choice["layout"])
        if key=="half":
            config.update(SPUD_FP16_IQ3_XXS=choice["xxs"],SPUD_FP16_IQ3_S=choice["s"])
        if (any(env.get(k)!=v for k,v in config.items()) or "1 passed" not in text
                or "Teacher-forced 510 logits with 248320 scores each, serial=false" not in text
                or "Grouped prefill, policy" not in text):
            raise ValueError("teacher policy "+key)
        hits=set(re.findall(r'i8-prefill hit "([^"]+)"',text))
        launches=re.findall(r'i8-prefill launched "([^"]+)" tokens=(\d+) pairs=(\d+)',text)
        expected_hits=({"iq_lut_10","iq_lut_12"} if key in ("full","compact") else {"iq_lut_12"}) if active else set()
        if hits!=expected_hits or {x[0] for x in launches}!=hits or any(int(x[1])!=256 for x in launches):
            raise ValueError("teacher dispatch "+key)
        n=sum(int(r[2]) for r in launches)
        halves=re.findall(r'fp16-prefill launched "([^"]+)" tokens=(\d+) pairs=(\d+)',text)
        chosen={"fp_"+choice["xxs"]+"_10","fp_"+choice["s"]+"_12"} if key=="half" else set()
        if {x[0] for x in halves}!=chosen or any(int(x[1])!=256 for x in halves):
            raise ValueError("FP16 teacher dispatch "+key)
        target=2*256*8*{"full":24,"iq3s":16,"tail":8,"last":1,"compact":24}.get(key,0)
        if n>target:
            raise ValueError("repeated rows")
        return dict(hits=" ".join(sorted(hits)),launches=len(launches),rows=n,planned=target,
                    half_hits=" ".join(sorted(chosen)),half_launches=len(halves),half_rows=sum(int(r[2]) for r in halves),
                    packs=text.count("i8-prefill pack tokens="),reuses=text.count("i8-prefill reuse tokens="))
    evidence("base")
    for path in sorted(folder.glob("scores-*.json")):
        key=path.stem.removeprefix("scores-")
        s=load(path)
        routes=s["routing"]
        if s["targets"]!=510 or s["vocab"]!=248320:
            raise ValueError(path.name)
        row=dict(variant=key,targets=s["targets"],vocab=s["vocab"],**evidence(key),
                 token_sha256=defn["token_sha256"],test_sha256=sha(d/"spud-grouped.exe"),
                 logits_a=s["reference_sha256"],logits_b=s["trial_sha256"],nonfinite=s["nonfinite"],
                 routing_top1=routes["top1"],routing_set=routes["exact_set"],routing_overlap=routes["mean_overlap"],
                 routing_order=routes["exact_order"],routes_a=routes["reference_sha256"],routes_b=routes["trial_sha256"])
        if not s["nonfinite"]:
            row.update(ppl_fp=s["reference_ppl"],ppl=s["trial_ppl"],
                       ppl_pct=(s["trial_ppl"]/s["reference_ppl"]-1)*100)
            for name in ("max_abs","rel_l2","cosine","kl","top1","top5_overlap"):
                row.update({name+"_"+k:v for k,v in s[name].items()})
        yield row


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    root=p.parse_args().root
    out=root/"overlap"
    write(out/"prefill-startups.csv",list(startups(root)))
    write(out/"gate-records.csv",list(gates(root)))
    if (out/"teacher-grouped"/"definition.json").exists():
        write(out/"teacher.csv",list(teacher(out)))
    write(out/"trace-counts.csv",list(counts(out,"compare-trace-*")))
    out=root/"iqfix"
    if out.exists():
        write(out/"trace-counts.csv",list(counts(out,"fixed-trace-*")))
