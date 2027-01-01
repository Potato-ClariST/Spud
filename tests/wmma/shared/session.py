"""Profiles, prompts and recording for cross-architecture kernel experiments."""
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"pipeline"))
import series
import q4
from series import measure, load, sha, write
from replay import save, spud, prompts
import report

DENSE = ("muse","nano")
SHORT = ("warm","story","math","code","2k","8k")


def environment(root, model):
    """Reuse each optimizer's original private state, including its placement."""
    reference = root/"pipeline"
    cfg = load(root/"v35.json")
    local = root/"private"
    env = {}
    if model in DENSE:
        case = load(root/"formal.json")["cases"][f"r1-b-{model}-auto"]
        gate = root/"short-gate"/(model+".json")
        env["SPUD_I8_PREFILL"]="off"
    elif model=="iq3":
        case = load(reference/"p3/recheck/speed-1-F/run.json")
        env = case["env"]
        gate = root/"direct/gate-B-before.json"
    elif model=="q4":
        case = load(reference/"q4/speed/speed-1-F/run.json")
        env = case["env"]
        gate = reference/"q4/state-A.json"
        local = gate.parent/"private"
    else:
        raise ValueError(model)
    state=load(gate)
    profile = local/"Spud/profiles/v2"/(state["profile_key"]+".json")
    if not profile.is_file() or state["model"]!=Path(case["model"]).name or case["cmd"][5]!=case["model"]:
        raise ValueError("profile or weights mismatch")
    fields=("cmd","model","family","engine","profile","expected_mode")
    base={k:case[k] for k in fields}
    base.update(tune=False, token_events=True, cli_sha256=sha(cfg["cli"]))
    return cfg, base, env, gate, profile, local


def configure(env,local):
    for key in list(os.environ):
        if key.startswith("SPUD_"):
            del os.environ[key]
    os.environ.update(env, LOCALAPPDATA=str(local))


def requests(cfg, case, tasks, round_id):
    return {k:dict(body=body,ids=ids) for k,body,ids in prompts(cfg["cli"],case["model"],tasks,round_id)}


def invoke(out, cfg, base, env, local, exe, data, round_id, stage, **job):
    configure(env,local)
    out.mkdir(parents=True)
    save(out/"inputs.json",data)
    inputs=[(name, v["body"], v["ids"]) for name,v in data.items()]
    cmd=[str(exe),*base["cmd"][1:]]
    info=dict(base,cmd=cmd,env=env,recorder_sha256=sha(__file__),start_unix=time.time(),tasks=list(data),
              exe_sha256=sha(exe),round=round_id,stage=stage,**job)
    if stage=="costs":
        info["serve_flags"]=["--prefill-costs"]
    save(out/"run.json",info)
    with q4.sensors(cfg,out):
        try:
            spud(cmd,out,inputs,info,round_id)
        finally:
            save(out/"elapsed.json",dict(seconds=time.time()-info["start_unix"]))
    report.TASKS=tuple(data)
    rows=list(report.collect(out,None))
    write(out/"observations.csv",rows)
    return rows


def probe(root, model, label, stage):
    series.verify(root/"pipeline/p3")
    cfg,base,env,gate,profile,local=environment(root,model)
    exe=root/"pipeline/p3/spud-pipeline.exe"
    out=root/"shared"/label
    data=requests(cfg,base,("warm","2k","8k"),18)
    save(out.with_suffix(".json"),dict(profile_sha256=sha(profile),gate_sha256=sha(gate)))
    rows=invoke(out,cfg,base,env,local,exe,data,18,stage,variant="P3",pair=1)
    print(model,[(x["task"],x["status"],x["prompt"],x["prefill_tps"]) for x in rows])


if __name__=="__main__":
    probe(Path(sys.argv[1]).resolve(),*sys.argv[2:])
