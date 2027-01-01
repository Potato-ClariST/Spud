"""One untimed replay of arm C. Audit all launches, including repeated long tiles."""
import argparse
from collections import Counter
import re
from pathlib import Path
import threading
import time

from direct_runs import TASKS, ROUND, configure, launches
from profile_shared import profile
from replay import load, monitor, save, sha, spud
from shared_results import write


def repeat(d, src, out, arm="C", *, costs=False):
    if not (d/"speed-done.txt").exists():
        raise ValueError("complete the paired matrix first")
    case=load(src/"run.json")
    if case["tasks"]!=list(TASKS) or case["round"]!=ROUND:
        raise ValueError("changed inputs")
    env=configure(d,arm,not costs)
    expected=case["env"] if costs else dict(case["env"],SPUD_I8_TRACE="1")
    if expected!=env or sha(case["cmd"][0])!=case["exe_sha256"]:
        raise ValueError("wrong binary or flags")
    data=load(src/"inputs.json")
    if costs:
        case["serve_flags"]=[*case.get("serve_flags",[]),"--prefill-costs"]
        case["tasks"]=[k for k in TASKS if k not in ("rust","holdout")]
        data={k:data[k] for k in case["tasks"]}
    request=[(key,data[key]["body"],data[key]["ids"]) for key in case["tasks"]]
    out.mkdir()
    save(out/"inputs.json",data)
    save(out/"run.json",dict(case,env=env,start_unix=time.time(),recorder_sha256=sha(__file__),
                              input_file_sha256=sha(src/"inputs.json"),reference=src.name,
                              stage="costs" if costs else "trace"))
    stop=threading.Event()
    telemetry=Path(load(d.parent/"v35.json")["telemetry"])
    worker=threading.Thread(target=monitor,args=(stop,telemetry,out),daemon=True)
    start=time.time()
    worker.start()
    try:
        spud(case["cmd"],out,request,case,ROUND)
    finally:
        stop.set()
        worker.join(5)
        save(out/"elapsed.json",dict(seconds=time.time()-start))


def inspect(text, prompt, limits):
    panels=Counter()
    calls=Counter()
    for kernel,t,pairs in launches(text):
        panels[t,kernel]+=pairs
        calls[t,kernel]+=1
    tiles=sorted({t for t,_ in panels})
    done=0
    q8_pairs=0
    q8_launches=0
    packs=0
    parts=[]
    for t in tiles:
        expected={"extra_skip_7":16, "extra_down_fast_7":16, "extra_down_fast_12":8,
                  "extra_down_skip_4":16}
        selected=[]
        if not 128<=t<=8192:
            raise ValueError("unexpected tile")
        count,rem=divmod(panels[t,"extra_skip_7"],t*8*16)
        if rem or count<1:
            raise ValueError("missing or incomplete IQ4 group")
        for code,layers,key,short in (("10",8,"SPUD_I8_DIRECT_MAX","XXS"),
                                      ("12",16,"SPUD_I8_DIRECT_S_MAX","S")):
            prefix="fp_fast_"
            if t<=int(limits[key]):
                prefix="input_fast_"
                packs+=layers*count
                q8_pairs+=panels[t,prefix+code]
                q8_launches+=calls[t,prefix+code]
                selected.append(short)
            expected[prefix+code]=layers
        if {k:v for (n,k),v in panels.items() if n==t}!={k:t*8*count*l for k,l in expected.items()}:
            raise ValueError(("incomplete layer coverage",t))
        done+=count*t
        parts.append(f"{count}x{t} "+("+".join(selected) or "FP16"))
    reuse=text.count("i8-prefill reuse ")
    if packs!=text.count("i8-prefill pack ") or reuse+packs!=q8_launches or "direct fallback" in text:
        raise ValueError("unexpected pack, reuse or fallback")
    if (prompt>128 and done!=prompt-1) or (prompt<=128 and done):
        raise ValueError(("rows left over",prompt,done))
    return dict(tiles=" / ".join(parts),observed_rows=done,iq3_pairs=done*8*24,
                direct_pairs=q8_pairs,pack=packs,reuse=reuse,direct_launches=q8_launches)


def check(src,out):
    info=load(out/"run.json")
    log=out/"live/worker.log"
    identity=sha(log)
    blocks=re.split(r"(?m)(?=^Prompt \d+, cached )",log.read_text(encoding="utf8",errors="replace"))[1:]
    if len(blocks)!=len(info["tasks"]):
        raise ValueError("trace incomplete")
    rows=[]
    for name,part in zip(info["tasks"],blocks):
        current=load(out/(name+".json"))
        reference=load(src/(name+".json"))
        if int(part.split(",")[0].split()[1])!=reference["prompt"] or current["cached"] or current["exclusions"]:
            raise ValueError("wrong prompt, cache hit or exclusions")
        for k in ("prompt","input_sha256","request_sha256","exe_sha256","profile_key","output_limit"):
            if current[k]!=reference[k]:
                raise ValueError((name,k))
        row=dict(task=name,prompt=current["prompt"],**inspect(part,current["prompt"],info["env"]),
                 same_ids=current["tokens_sha256"]==reference["tokens_sha256"],
                 input_sha256=current["input_sha256"],log_sha256=identity)
        print(name,row["tiles"],row["pack"],row["reuse"],row["same_ids"])
        rows.append(row)
    return rows


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("--report",action="store_true")
    ap.add_argument("--costs",action="store_true",help="Three independent launches with GPU timing only")
    args=ap.parse_args()
    d=args.root.resolve()/"direct"
    if args.costs:
        for arm in "ABC":
            src=d/("direct-speed-1-"+arm)
            out=d/("direct-costs-1-"+arm)
            if not args.report:
                repeat(d,src,out,arm,costs=True)
            for name in load(out/"run.json")["tasks"]:
                a,b=(load(dir_/(name+".json")) for dir_ in (src,out))
                if any(a[k]!=b[k] for k in ("input_sha256","request_sha256","exe_sha256","profile_key","prompt")):
                    raise ValueError(("unmatched profile",arm,name))
        for tag,rows in zip(("groups","kernels"),profile(d,"direct","ABC")):
            write(d/("direct-profile-"+tag+".csv"),rows)
        raise SystemExit(0)
    src=d/"direct-speed-1-C"
    out=d/"full-trace-C"
    if not args.report:
        repeat(d,src,out)
    rows=check(src,out)
    if len(rows)!=len(TASKS):
        raise ValueError("check long traces")
    write(d/"full-trace.csv",rows)
