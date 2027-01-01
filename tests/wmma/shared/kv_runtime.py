"""Exercise the shared Q8_0 K/V projection for an existing Q8_0 draft profile."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import time

from evaluate import configure,digest,invoke,load,q4,save,sha,verify,write


def run(root,tag,name,fixed=False):
    folder=root/"shared"/tag
    exe=verify(folder)
    dest=folder/name
    dest.mkdir()
    config=load(root/"v35.json")
    src=root/"v35-local-short-v35-iq3s-q8-base"
    reference=load(src/"run.json")
    case={k:reference[k] for k in ("model","cmd","engine","family","expected_mode","profile","token_events","serve_flags","cli_sha256")}
    if case["cli_sha256"]!=sha(config["cli"]) or case["expected_mode"]!="dflash2":
        raise ValueError("reference mismatch")
    local=root/"private"
    cfg={"SPUD_SHARED":"kvpair","SPUD_I8_PREFILL":"off"}
    configure(cfg,local)
    if case["serve_flags"]!=["--gpu-sampling"]:
        raise ValueError("review worker flags")
    if fixed:
        # --check-bandwidth is a worker diagnostic. Keep the DXGI guard
        # and all residency readings. Never run the gate with this flag.
        case["serve_flags"]=[*case["serve_flags"],"--check-bandwidth"]
        key=load(src/"show.json")["profile_key"]
        profile=local/"Spud/profiles/v2"/(key+".json")
        save(dest/"plan.json",dict(case=case,exe_sha256=sha(exe),profile_sha256=sha(profile),
             inputs_sha256=sha(src/"inputs.json"),stage="fixed-diagnostic",start=time.time(),
             gate=False,env=cfg,driver_sha256=sha(__file__)))
        replay(config,src,dest,case,local,exe,cfg,load(folder/"recipe.json"))
        return
    state=dest/"reference.json"
    seed=[sys.executable,"-B","tests/speed_gate.py","--state",str(state),"--quick",str(src),
          "--holdout",str(root/"v35-local-long-v35-iq3s-q8-base/holdout.json")]
    subprocess.run(seed,check=True)
    profile=local/"Spud/profiles/v2"/(load(state)["profile_key"]+".json")
    gate=dest/"gate"
    # The gate normally passes identical flags to optimize --show and serve.
    # GPU sampling is a worker-only flag. Preserve the reference worker's
    # sampling settings and leave both gate and tokenizer untouched.
    adapter=('import sys;sys.path.insert(0,"tests");import bench_long_tasks as t;'
             'serve=t.command;t.command=lambda *a:[*serve(*a),"--gpu-sampling"];'
             'from pathlib import Path;t.run(Path(sys.argv[1]),Path(sys.argv[2]),"Qwen4",'
             'Path(sys.argv[3]),"spud",sys.argv[5:],gate=Path(sys.argv[4]))')
    cmd=[sys.executable,"-B","-u","-c",adapter,str(exe),case["model"],str(gate),str(state),*case["cmd"][6:]]
    save(dest/"plan.json",dict(cmd=cmd,seed=seed,exe_sha256=sha(exe),env=cfg,ref_sha256=sha(state),profile_sha256=sha(profile),
                               stage="diagnostic",start=time.time(),serve_flags=case["serve_flags"]))
    monitor=dest/"monitor"
    monitor.mkdir()
    with (dest/"gate.log").open("xb") as log,q4.sensors(config,monitor):
        rc=subprocess.run(cmd,stdout=log,stderr=log).returncode
    recipe=load(folder/"recipe.json")
    if rc:
        raise ValueError("review KV speed gate")
    decision=load(gate/"gate.json")["decision"]
    if decision not in ("skip","advanced"):
        raise ValueError(decision)
    print("gate",decision,digest(gate,recipe,dict(enabled=["kvpair"])),flush=True)
    replay(config,src,dest,case,local,exe,cfg,recipe)


def trace_calls(logs):
    """Keep request boundaries so a warm-up hit cannot stand in for real work."""
    counts=[]
    active=None
    for line in logs:
        if line.startswith("Prompt "):
            if active is not None:
                raise ValueError("overlapping prompts")
            active=dict(prompt=int(line.split()[1].rstrip(",")),batches=[])
        elif line.startswith('shared launched "si8p_short"'):
            if active is None:
                raise ValueError("KV call outside request")
            active["batches"].append(int(re.search(r" t=(\d+) ",line).group(1)))
        elif line.startswith("Metrics ") and active is not None:
            counts.append(active)
            active=None
    if active is not None:
        raise ValueError("missing metrics")
    return counts


def replay(config,src,dest,case,local,exe,cfg,recipe):
    data=load(src/"inputs.json")
    data={k:data[k] for k in ("warm","2k","8k")}
    placement=("gpu_experts","prefill_tile","gpu_sampling","ctx","kv_k","kv_v","threads","greedy")
    reports=[]
    rows=[]
    for side in ("A","B"):
        env=dict(cfg,SPUD_SHARED="off" if side=="A" else "kvpair",SPUD_SHARED_TRACE="1")
        out=dest/side
        sample=invoke(out,config,case,env,local,exe,data,0,"trace",variant=side,pair=1,side=side,order="AB")
        status=digest(out,recipe,dict(enabled=[] if side=="A" else ["kvpair"]))
        if load(out/"show.json")["profile_key"]!=load(src/"show.json")["profile_key"]:
            raise ValueError("profile mismatch")
        if status["missing"]:
            raise ValueError("paired KV not launched")
        logs=(out/"live/worker.log").read_text(encoding="utf8").splitlines()
        checks=[json.loads(x.removeprefix("Startup bandwidth ")) for x in logs if x.startswith("Startup bandwidth ")]
        if not checks:
            raise ValueError("missing bandwidth probe")
        scans=[json.loads(x.removeprefix("Startup residency ")) for x in logs if x.startswith("Startup residency ")]
        if "--check-bandwidth" in case["serve_flags"] and not scans:
            raise ValueError("missing residency scan")
        reports.append(dict(side=side,checks=checks,scans=scans))
        save(dest/"bandwidth.json",reports)
        counts=trace_calls(logs)
        save(out/"kv-calls.json",counts)
        for row,trace in zip(sample,counts,strict=True):
            w=load(out/(row["task"]+".json"))["worker"]
            expected=load(src/(row["task"]+".json"))["worker"]
            if any(w.get(k)!=expected.get(k) for k in placement):
                raise ValueError("placement mismatch")
            calls=len(trace["batches"])
            if trace["prompt"]!=w["prompt"] or (side=="B")!=bool(calls) or calls%5:
                raise ValueError("unexpected per-request KV dispatch")
            row.update(slow_regions=checks[-1]["slow_regions"],scratch_gbs=checks[-1]["gb_s"].get("scratch"),
                       slow_bytes=scans[-1].get("slow_bytes") if scans else None,
                       stage="diagnostic",greedy=w.get("greedy"),paired_kv_calls=calls)
            if row["status"]!="recorded" or row["cached"] or row["prompt"]!=len(data[row["task"]]["ids"]):
                raise ValueError("invalid runtime attempt")
            if row["task"]!="warm" and (row["mode"]!="dflash2" or row["verified"]!="nonzero counters"):
                raise ValueError("speculation not confirmed")
            rows.append(row)
    write(dest/"runs.csv",rows)
    for a,b in zip(rows[:3],rows[3:],strict=True):
        print(a["task"],a["tokens_sha256"]==b["tokens_sha256"],a.get("proposed"),b.get("proposed"),
              a.get("accepted"),b.get("accepted"),flush=True)
    slow=any(r["checks"][-1]["slow_regions"] or any(v["slow_bytes"] for v in r["scans"]) for r in reports)
    save(dest/"done.json",dict(end=time.time(),slow=slow))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("tag")
    parser.add_argument("label")
    parser.add_argument("--fixed-diagnostic",action="store_true",
                        help="Probe both arms at original placement only. No speed gate or baseline update.")
    args=parser.parse_args()
    run(args.root.resolve(),args.tag,args.label,args.fixed_diagnostic)
