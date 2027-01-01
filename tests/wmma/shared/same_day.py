"""Bootstrap an isolated, same-day control when the model template date rolls."""
from pathlib import Path
import sys
import subprocess
import time

from evaluate import configure, digest, environment, gate_run, load, q4, save, sha, verify


def compare(root,tag):
    base=root/"shared"/tag
    cfg,case,env,old,profile,local=environment(root,"muse")
    exe=verify(base)
    diff=load(root/"shared/muse-date-proof.json")
    if len(diff)!=3 or not all(v["matches_today"] and v["matches_yesterday"] for v in diff):
        raise ValueError("review input drift")
    dest=base/"muse-same-day"
    dest.mkdir()
    out=dest/"gate-A"
    state=dest/"reference.json"
    settings=dict(env,SPUD_SHARED="off",SPUD_SHARED_REUSE="0")
    configure(settings,local)
    cmd=[sys.executable,"-B","-u","tests/bench_long_tasks.py","--engine","spud","--family",case["family"],
         "--cli",str(exe),"--model",case["model"],"--gate",str(state),"--out",str(out),"--",
         "--environment",case["cmd"][7],"--trust-verified"]
    job=dict(enabled=["iq","rms"],settings=dict(env,SPUD_SHARED="iq,rms",SPUD_SHARED_REUSE="0"))
    plan=dict(cmd=cmd,exe=str(exe),exe_sha256=sha(exe),start=time.time(),case=case,local=str(local),gate=str(state),
              control=settings,job=job,prior_sha256=sha(old),profile_sha256=sha(profile),proof=diff)
    save(dest/"plan.json",plan)
    diag=dest/"gate-A.diag"
    diag.mkdir()
    with (dest/"gate-A.log").open("xb") as log,q4.sensors(cfg,diag):
        subprocess.run(cmd,stdout=log,stderr=log,check=True)
    recipe=load(base/"recipe.json")
    digest(out,recipe,dict(enabled=[]))
    if load(out/"gate.json")["decision"]!="advanced":
        raise ValueError("control failed")
    for rec in diff:
        if rec["current"]!=load(state)["tasks"][rec["task"]]["input"]:
            raise ValueError("new calendar day")
    assert sha(old)==plan["prior_sha256"] and sha(profile)==plan["profile_sha256"]
    verify(base)
    gate_run(dest/"gate-B",plan,job,cfg)
    status=digest(dest/"gate-B",recipe,job)
    if status["missing"]:
        raise ValueError(status)
    save(dest/"done.json",dict(elapsed=time.time()-plan["start"],state=sha(state)))


if __name__=="__main__":
    compare(Path(sys.argv[1]).resolve(),sys.argv[2])
