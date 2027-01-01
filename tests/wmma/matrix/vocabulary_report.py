"""Reduce complete vocabulary blocks only. Repetitions are timings, not new quality samples."""
import csv
import json
from pathlib import Path
import statistics as st
import sys


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, rows):
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)


def reduce_run(root):
    plan = load(root/"plan.json")
    tasks = [task for task in load(root/"inputs.json") if task != "warm"]
    raw = list(csv.DictReader((root/"rows.csv").open()))
    by_key = {(int(r["pair"]), r["side"], r["task"]): r for r in raw}
    order = plan["order"]
    arms = order[0]
    keys = {(i, arm, task) for i, block in enumerate(order, 1) for arm in block for task in tasks}
    if len(by_key) != len(raw) or set(by_key) != keys or "adaptive" not in arms:
        raise ValueError("missing blocks, duplicate samples or no Adaptive control")
    pairs = range(1, len(order)+1)
    results = []
    for task in tasks:
        control = [by_key[i, "adaptive", task] for i in pairs]
        for arm in arms:
            group = [by_key[i, arm, task] for i in pairs]
            def values(k):
                return [float(r[k]) for r in group]
            def median(k):
                return st.median(values(k))
            if len({(r["input_hash"], r["output"], r["cached"]) for r in group+control}) != 1:
                raise ValueError("different inputs, lengths, or cache")
            same = len({r["output_hash"] for r in group+control}) == 1
            tps = values("decode")
            deltas = [100*(v/float(b["decode"])-1) for v, b in zip(tps, control)]
            pct = [v-float(b["pct"]) for v, b in zip(values("pct"), control)]
            mid = st.median(deltas)
            mad = st.median(abs(d-mid) for d in deltas)
            valid = same and len(order) >= 3 and abs(mid) > max(1, 2*mad) and min(d*mid for d in deltas) > 0
            result = ("faster" if mid > 0 else "slower") if valid else "unresolved"
            if arm == "adaptive":
                result = "control"
            samples = [load(root/f"{i}-{arm}"/(task+".json"))["worker"] for i in pairs]
            mtp = [w["mtp"] for w in samples]
            cache = [w["window_cache"] for w in samples]
            row = dict(task=task, arm=arm, n=len(group), same_ids=same, result=result,
                       prompt=median("input"), output=median("output"), tok_s=st.median(tps),
                       low=min(tps), high=max(tps), sd=st.pstdev(tps), delta_pct=mid, mad_pct=mad,
                       paired_pct=" ".join(f"{d:.3f}" for d in deltas),
                       accepted=median("accepted"), proposed=median("proposed"),
                       acceptance_pct=median("pct"), delta_pp=st.median(pct),
                       first_pct=100*median("first")/median("first_n"),
                       conditional_second_pct=100*median("second")/median("second_n"),
                       absent1=median("absent1"), absent2=median("absent2"),
                       delivered_per_window=median("per_window"),
                       draft_ms=1000*median("draft"), verify_ms=1000*median("verify"),
                       catchup_ms=1000*median("catchup"), steps=median("steps"),
                       indexed=median("indexed"), prefill=median("prefill"),
                       ttft_ms=1000*median("ttft"), wall=median("wall"),
                       **{k: median(k) for k in ("p50_ms", "p95_ms", "p99_ms")},
                       **{k: st.median(w[k] for w in samples) for k in
                          ("mapped_bytes", "gpu_allocated", "peak_dxgi", "peak_working_set")},
                       **{k: st.median(c[k] for c in cache) for k in ("hits","fills","written_bytes")},
                       **{k: (st.median(m["composition"][k] for m in mtp)
                              if all("composition" in m for m in mtp) else "N/A")
                          for k in ("core", "code", "syntax", "required", "context", "bytes", "uploads")})
            results.append({k: round(v, 5) if isinstance(v, float) else v for k,v in row.items()})
            print(task, arm, f'{row["tok_s"]:.2f} {mid:+.2f}% {row["acceptance_pct"]:.2f}% '
                  f'{row["delta_pp"]:+.2f}pp {result} IDs={same}')
    write(root/"summary.csv", results)


if __name__ == "__main__":
    for path in sys.argv[1:]:
        reduce_run(Path(path))
