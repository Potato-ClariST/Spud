"""Rerun an immutable reference once. Retain cold loads and compare delivered IDs."""
import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"pipeline"))
import series
from series import measure, load, sha, write


def drift(root, name):
    ref = root/"pipeline/p3"
    series.verify(ref)
    measure.check(root)
    prev = ref/"recheck/speed-1-F"
    policy = load(prev/"run.json")
    case, requests, cfg = measure.prepare(root, measure.FORMAL, policy["round"])
    exe = ref/"spud-pipeline.exe"
    assert sha(exe) == policy["exe_sha256"]
    out = root/"shared"/name
    rows = measure.run(root,out,case,requests,cfg,policy["round"],policy["env"],exe,"drift",
                       dict(variant="P3",require=policy["require"]))
    all_prev = [series.read(f/"observations.csv") for f in sorted((ref/"recheck").glob("speed-*-F"))]
    for row in rows:
        points = [v for items in all_prev for v in items if v["task"] == row["task"] and v["status"] == "recorded"]
        assert points and row["status"] == "recorded"
        row["same_ids"] = all(v["tokens_sha256"] == row["tokens_sha256"] for v in points)
        row["prior_n"] = len(points)
        row["prior_tps"] = median(float(v["prefill_tps"]) for v in points)
        row["delta_pct"] = 100*(row["prefill_tps"]/row["prior_tps"]-1)
    write(out/"changes.csv",rows)
    print([(x["task"],x["same_ids"],round(x["delta_pct"],2)) for x in rows],flush=True)


if __name__=="__main__":
    drift(Path(sys.argv[1]).resolve(),sys.argv[2])
