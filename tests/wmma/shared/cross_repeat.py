"""One replacement of a full ordered block if Spud's placement guard changed it.

Run only after the original serial schedule has ended. Never select by speed,
answer, output length, acceptance rate, or previous paired difference.
"""
from pathlib import Path
import argparse
import time
import traceback

from cross import check, execute, load, save, sha, validate

REASON = "live expert count mismatch"


def mismatch(folder, job):
    if job["side"]!="spud" or job["model"] not in ("iq3s","q4"):
        return False
    if not (folder/"complete.json").is_file():
        return False
    return any(load(folder/(t+".json")).get("mode_error")==REASON
               for t in job["tasks"] if t!="warm")


def key(job):
    return job["stage"],job["pair"],job["model"]


def candidates(lab, plan):
    failed={key(j) for j in plan["jobs"] if mismatch(lab/j["label"],j)}
    return [j for j in plan["jobs"] if key(j) in failed]


def run(root, name):
    lab=root/"shared"/name
    schedule=lab/"schedule.json"
    stamp=sha(schedule)
    plan=load(schedule)
    validate(plan)
    check("finished 60" in (lab/"series.log").read_text(encoding="utf-8-sig").splitlines()[-1],
          "initial series still active")
    jobs=candidates(lab,plan)
    manifest=lab/"replacement.json"
    check(not manifest.exists(),"replacement already scheduled")
    save(manifest,dict(plan=stamp,reason=REASON,created=time.time(),jobs=jobs,
                       rule_sha256=sha(__file__),limit=1))
    for j in jobs:
        validate(plan)
        out=lab/(j["label"]+"-replacement")
        check(not out.exists(),out)
        try:
            execute(root,lab,plan,j,out)
            save(out/"complete.json",dict(plan=stamp,done=time.time(),label=j["label"]))
        except Exception:
            out.mkdir(exist_ok=True)
            (out/"error.txt").write_text(traceback.format_exc(),encoding="utf8")
            traceback.print_exc()
    print(time.strftime("%X"),"finished replacements",len(jobs),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("name")
    a=parser.parse_args()
    run(a.root.resolve(),a.name)
