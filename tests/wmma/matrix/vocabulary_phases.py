"""SSE timing and optional matched-prefix MTP attribution for natural completions."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def require(condition, error):
    if not condition:
        raise ValueError(error)


def spans(row):
    # The server emits the delta *before* that token's progress event.
    # A delta is a visible boundary, not an internal model state.
    phase = row["phase"]
    reasoning = phase["last_reasoning_content"][0]+1
    visible = phase["content"][0]+1
    end = row["delivered"]
    require(128 < reasoning < visible < end, "missing reasoning or visible boundary")
    return {"early": (1,128), "reasoning": (1,reasoning), "visible": (visible,end),
            "all": (1,end)}


def windows(segment, row, traced):
    w = row["worker"]
    m = w["mtp"]
    require(traced["worker"]["tokens_sha256"] == w["tokens_sha256"] and
            traced["worker"]["mtp"]["accepted"] == m["accepted"] and
            traced["worker"]["mtp"]["unavailable"] == m["unavailable"], "trace drift")
    groups = []
    for line in segment.splitlines():
        if line.startswith("Vocab audit "):
            _, _, slot, verdict = line.split()
            if slot == "0":
                groups.append([])
            require(len(groups[-1]) == int(slot), "missing position")
            groups[-1].append(verdict.startswith("accept_"))
    require(len(groups) == m["first_proposed"] == m["second_proposed"], "not all two-token windows")
    hist = [0,0,0]
    start = 2
    result = []
    for group in groups:
        require(group in ([False],[True,False],[True,True]), "partial or terminal draft")
        hits = sum(group)
        hist[hits] += 1
        result.append((start,start+hits,hits))
        start += 1+hits
    require(hist == m["accepted"] and start == w["generated"]+1, "round alignment")
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    p.add_argument("--audit",type=Path)
    a = p.parse_args()
    plan = load(a.run/"plan.json")
    tasks = list(load(a.run/"inputs.json"))
    rows = []
    for arm in plan["order"][0]:
        trace = a.audit / arm if a.audit else None
        if trace and trace.is_dir():
            log = (trace/"worker/worker.log").read_text(encoding="utf8",errors="replace")
            parts = log.split("\nMetrics ")
            require(len(parts)==len(tasks)+1, "incomplete trace")
        else:
            parts = None
        for at,task in enumerate(tasks):
            if task=="warm":
                continue
            group = [load(a.run/f"{i+1}-{arm}"/(task+".json")) for i in range(len(plan["order"]))]
            require(all(d["finish"]=="stop" and d["worker"]["cached"]==0 and
                        d["worker"]["generated"]==d["delivered"]+1 and
                        d["worker"]["mtp"]["observed_tokens"]==d["delivered"] and
                        d["worker"]["tokens_sha256"]==group[0]["worker"]["tokens_sha256"]
                        and spans(d)==spans(group[0]) for d in group), "completion drift")
            verified = windows(parts[at],group[0],load(trace/(task+".json"))) if parts else None
            for name,(first,last) in spans(group[0]).items():
                speeds = [(last-first)/(d["arrivals"][str(last)]-d["arrivals"][str(first)]) for d in group]
                # Whole-request engine counters include the final stop window,
                # but only delivered, nonterminal events determine speed.
                hits = [n for l,r,n in verified if name=="all" or first<=l and r<=last] if verified else []
                # No window straddling a phase boundary is attributed to either side.
                rows.append(dict(arm=arm,task=task,phase=name,first=first,last=last,
                    tps=round(median(speeds),3),minimum=round(min(speeds),3),maximum=round(max(speeds),3),
                    accepted=sum(hits) if hits else "N/A",proposed=2*len(hits) if hits else "N/A",
                    acceptance_pct=round(50*sum(hits)/len(hits),3) if hits else "N/A"))
    with (a.run/"phases.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
