"""Match replica update points with observed client intervals. No device-counter assumptions."""
from pathlib import Path
import json
import csv
import sys
from statistics import median
from stats import save


def intervals(source):
    for run in csv.DictReader((source/"rows.csv").open()):
        d = source/(run["pair"]+run["side"])
        body = json.loads((d/(run["task"]+".json")).read_bytes())
        w = body["worker"]
        t = body["arrivals"]
        n = int(w["generated"])
        gaps = {i:1000*(t[str(i+1)]-t[str(i)]) for i in range(1,n)}
        if len(gaps) != 127 or w["cached"] or w["speculation"]!="off":
            raise ValueError(run)
        pair = dict(pair=run["pair"],side=run["side"],task=run["task"],
                    max_ms=max(gaps.values()), max_after=max(gaps,key=gaps.get),
                    after_16_ms=gaps[16], after_64_ms=gaps[64],
                    first_burst_ms=sum(gaps[i] for i in range(16,32)),
                    second_burst_ms=sum(gaps[i] for i in range(64,80)),
                    mapped_mib=w["mapped_bytes"]/2**20, refresh_count=w["refreshed"],
                    host_refresh_ms=1000*w["refresh_s"], physical_swaps=w["swaps"],
                    retained=w.get("retained_pairs","N/A"), margin_mib=w["min_dxgi_margin"]/2**20)
        yield pair


if __name__ == "__main__":
    folder, out = map(Path,sys.argv[1:])
    rows = list(intervals(folder))
    save(out,rows)
    for side in dict.fromkeys(r["side"] for r in rows):
        for task in dict.fromkeys(r["task"] for r in rows):
            series = [x for x in rows if x["side"]==side and x["task"]==task]
            print(side,task,*(round(median(x[key] for x in series),2)
                        for key in ("max_ms","after_16_ms","after_64_ms","mapped_mib","margin_mib")))
