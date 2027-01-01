"""Run the project's gate against the most recent validated isolated reference."""
from pathlib import Path
import sys
import time

from evaluate import digest, environment, gate_run, load, save, sha, verify


def run(root,tag,model,selection,source):
    base=root/"shared"/tag
    cfg,case,env,original,profile,local=environment(root,model)
    exe=verify(base)
    dest=base/(model+"-gate")
    ref=source.resolve()
    if not ref.is_relative_to((root/"shared").resolve()) or load(ref)["profile_key"]!=load(original)["profile_key"]:
        raise ValueError("unexpected gate state")
    dest.mkdir()
    jobs=dict(enabled=selection,settings=dict(env,SPUD_SHARED=",".join(selection),SPUD_SHARED_REUSE="0"))
    plan=dict(exe=str(exe),exe_sha256=sha(exe),case=case,local=str(local),gate=str(ref),gate_sha256=sha(ref),
              profile_sha256=sha(profile),job=jobs,start=time.time())
    save(dest/"plan.json",plan)
    gate_run(dest/"gate-1-B",plan,jobs,cfg)
    status=digest(dest/"gate-1-B",load(base/"recipe.json"),jobs)
    if status["missing"]:
        raise ValueError(status)
    save(dest/"done.json",dict(elapsed=time.time()-plan["start"],unchanged=sha(ref)==plan["gate_sha256"]))


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),sys.argv[2],sys.argv[3],sys.argv[4].split(","),Path(sys.argv[5]))
