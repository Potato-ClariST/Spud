"""Export only recorded spans. Loads are included in the corresponding model run."""
from pathlib import Path
from datetime import datetime, timezone
from statistics import median
import hashlib
import json
import re
import sys

from stats import save


def elapsed(source):
    for folder in sorted(source.iterdir()):
        if not folder.is_dir():
            continue
        plan=next((folder/x for x in ("plan.json","manifest.json") if (folder/x).is_file()),None)
        if not plan:
            continue
        v=json.loads(plan.read_bytes())
        if not isinstance(v,dict) or not v.get("start"):
            continue
        start,end=v["start"],v.get("end")
        group=("validation" if folder.name.startswith(("gate-","long-")) else
               "placement" if folder.name.startswith("opt") else
               "inference" if "arms" in v else "operator")
        loads=[json.loads(p.read_bytes())["seconds"] for p in folder.glob("*/startup.json")]
        if v.get("loaded"):
            loads.append(v["loaded"]-start)
        yield group,folder.name,start,end,loads,v.get("completed",v.get("rc","N/A")),v.get("unchanged","N/A")
    for log in sorted(source.glob("*.log")):
        if log.stem.startswith("r1-"):
            continue
        text=log.read_text(encoding="utf8",errors="replace")
        cargo=re.search(r"Finished .* profile .* in (?:(\d+)m )?([\d.]+)s",text)
        test=re.search(r"test result: (\w+).*finished in ([\d.]+)s",text)
        if cargo:
            seconds=int(cargo[1] or 0)*60+float(cargo[2])
            kind,status="cargo","ok"
        elif test:
            seconds=float(test[2])
            kind,status="rust-test",test[1]
        else:
            continue
        end=log.stat().st_mtime
        yield kind,log.stem,end-seconds,end,[],status,"N/A"


def utc(v):
    return datetime.fromtimestamp(v,timezone.utc).isoformat(timespec="milliseconds") if v else "N/A"


def configurations(source):
    for plan in sorted(source.glob("*/plan.json")):
        data=json.loads(plan.read_bytes())
        if not isinstance(data,dict) or not data.get("arms"):
            continue
        for tag,arm in data["arms"].items():
            cmd=arm["cmd"]
            # Keep local paths in ignored run files. No private model roots
            # or literal prompts are required for the public comparison.
            def value(k):
                return cmd[cmd.index(k)+1] if k in cmd else "N/A"
            yield dict(run=plan.parent.name,side=tag,exe=Path(cmd[0]).name,sha256=arm["sha"],
                       matrix=arm["env"].get("SPUD_BENCH_MATRIX","N/A"),
                       mode_requested=data["mode"],model=Path(value("--model")).name,
                       draft=Path(value("--dflash2")).name if "--dflash2" in cmd else "N/A",
                       profile_used="--no-profile" not in cmd,guard_sha256=data.get("profile","N/A"),
                       fixed_experts=value("--gpu-experts"),fixed_mib=value("--gpu-mib"),
                       fixed_ctx=value("--ctx"),fixed_prefill=value("--prefill-chunk"),
                       packed_requested="--packed-kv" in cmd,window_requested="--window-cache=true" in cmd,
                       tasks=" ".join(data["tasks"]),complete=data.get("completed",False),
                       plan_sha256=hashlib.sha256(plan.read_bytes()).hexdigest())


def main(source,out):
    rows=[]
    for kind,key,start,end,loads,state,stable in sorted(elapsed(source),key=lambda r:r[2]):
        rows.append(dict(group=kind,name=key,start_utc=utc(start),end_utc=utc(end),
                         seconds=round(end-start,3) if end else "N/A",
                         loads=len(loads),startup_total_s=round(sum(loads),3) if loads else "N/A",
                         startup_median_s=round(median(loads),3) if loads else "N/A",
                         completion_or_rc=state,unchanged=stable))
    save(out/"timing.csv",rows)
    save(out/"configurations.csv",list(configurations(source)))
    artifacts=[]
    for file in sorted([*source.glob("*.exe"),*source.glob("objects-*/*.hsaco")]):
        with file.open("rb") as f:
            digest=hashlib.file_digest(f,"sha256").hexdigest()
        artifacts.append(dict(name=file.relative_to(source).as_posix(),size=file.stat().st_size,sha256=digest))
    save(out/"binaries.csv",artifacts)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
