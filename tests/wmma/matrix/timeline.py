"""Replay inventory. Times are overlapping phase clocks, never summed as elapsed time."""
from pathlib import Path
import hashlib
import json
import re
import sys
from stats import save


def load(file):
    return json.loads(file.read_bytes())


def sha(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def builds(folder):
    archives = [*folder.glob("cli*.exe"), *folder.glob("probe*.exe")]
    for f in sorted(archives, key=lambda p:p.stat().st_mtime):
        data = [json.loads(line) for line in f.with_suffix(".jsonl").read_bytes().splitlines()]
        artifact = next(x for x in data if x["reason"]=="compiler-artifact" and
                        x["target"]["name"]=="spud" and x.get("executable"))
        log = f.with_suffix(".log").read_text()
        time = re.search(r"Finished .* in (?:(\d+)m )?([\d.]+)s",log)
        record = dict(binary=f.name, sha256=sha(f), features=",".join(artifact["features"]),
                      build_s=(float(time[1] or 0)*60+float(time[2])) if time else "N/A")
        for unit in ("kernels","quants","mmq","gqa16","vision"):
            p = folder/("objects-"+f.stem)/(unit+".hsaco")
            record[unit+"_sha256"] = sha(p) if p.exists() else "N/A"
        yield record


def sessions(folder):
    plans = [load(p) | dict(name=p.parent.name) for p in folder.glob("*/plan.json")]
    for plan in sorted(plans,key=lambda x:x.get("start",0)):
        case = folder/plan["name"]
        start = plan.get("start")
        elapsed = plan["end"]-start if start and "end" in plan else "N/A"
        startups = [load(p)["seconds"] for p in case.glob("*/startup.json")]
        yield dict(name=case.name, start_s=start, elapsed_s=elapsed,
                   cold_workers=len(startups) if startups else "N/A",
                   startup_total_s=sum(startups) if startups else "N/A",
                   script_completed=plan.get("completed",plan.get("ok","N/A")),
                   process_codes=",".join(str(x.get("rc","N/A")) for x in plan.get("runs",[])) or "N/A",
                   inputs_unchanged=plan.get("unchanged","N/A"))


def validation(folder):
    for path in sorted(folder.glob("*.log")):
        if not path.name.startswith(("operators-","placement-","sweep-","cpu","format-","replay-")):
            continue
        tests = re.search(r"test result: (ok|FAILED)\. (\d+) passed; (\d+) failed; "
                          r"(\d+) ignored;.*?finished in ([\d.]+)s", path.read_text(errors="replace"))
        if tests:
            yield dict(log=path.name,state=tests[1],passed=tests[2],failed=tests[3],
                       ignored=tests[4],seconds=tests[5])


if __name__ == "__main__":
    folder, out = map(Path,sys.argv[1:])
    save(out/"builds.csv",list(builds(folder)))
    save(out/"sessions.csv",list(sessions(folder)))
    rows=list(validation(folder))
    if rows:
        save(out/"validation.csv",rows)
