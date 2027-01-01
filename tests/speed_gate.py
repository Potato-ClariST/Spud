"""Per-model cumulative speed check. Only a successful independent long answer advances the reference."""
import argparse
import json
import math
from pathlib import Path

from muse.serve import require
from quick_tasks import LIMIT, TASKS

METRICS = ("prefill_tps", "decode_tps", "ttft_s")
THRESHOLD = 10


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(obj, indent=2), encoding="utf8")
    temp.replace(path)


def sample(row):
    m = row["worker"]
    require(1024 <= m["prompt"] <= 4096 and m["generated"] == row["output_limit"] == LIMIT and m["cached"] == 0,
            "invalid quick sample")
    stats = dict(prefill_tps=row["timings"]["prefill_tps"], decode_tps=row["timings"]["decode_tps"],
                 ttft_s=m["ttft_s"])
    require(all(v is not None and math.isfinite(v) and v > 0 for v in stats.values()), "invalid speed")
    return dict(input=row["input_sha256"], request=row["request_sha256"], **stats)


def summary(rows):
    first = rows[TASKS[0]]
    identity = {k: first[k] for k in ("model", "profile_key", "exe_sha256")}
    for name in TASKS:
        require(all(rows[name][k] == v for k, v in identity.items()), "mixed quick runs")
    return dict(**identity, tasks={t: sample(rows[t]) for t in TASKS})


def validated(current, long_result):
    m = long_result["worker"]
    require(all(current[k] == long_result[k] for k in ("model", "profile_key", "exe_sha256")),
            "long result does not match executable, model or profile")
    require(m["prompt"] > 65536 and m["cached"] == 0 and long_result["finish"] == "stop"
            and long_result["score"]["exact"] and long_result["round"] > 0, "unverified reference")
    return dict(**current, round=long_result["round"])


def changes(old, new):
    require(old["input"] == new["input"] and old["request"] == new["request"], "quick input changed")
    return {k: (new[k]-old[k])*100/old[k] * (-1 if k == "ttft_s" else 1) for k in METRICS}


def direction(pct):
    if abs(pct) < THRESHOLD and not math.isclose(abs(pct), THRESHOLD, abs_tol=1e-10, rel_tol=0):
        return 0
    return 1 if pct > 0 else -1


def evaluate(state, out, rows, repeat, verify):
    current = summary(rows)
    ref = load(state) if state.exists() else None
    report = dict(threshold_pct=THRESHOLD, reference=ref, candidate=current, changes_pct={},
                  repeat_pct={}, gains=[], regressions=[])

    def log(decision):
        report["decision"] = decision
        save(out / "gate.json", report)
        print("speed gate", decision, report["gains"], report["regressions"], flush=True)

    if ref:
        require(all(ref[k] == current[k] for k in ("model", "profile_key")), "wrong reference profile")
        for name in TASKS:
            base = ref["tasks"][name]
            report["changes_pct"][name] = changes(base, current["tasks"][name])
        for name, delta in report["changes_pct"].items():
            if not any(direction(v) for v in delta.values()):
                continue
            second = report["repeat_pct"][name] = changes(ref["tasks"][name], sample(repeat(name)))
            for key in METRICS:
                if direction(delta[key]) == direction(second[key]) != 0:
                    group = "gains" if delta[key] > 0 else "regressions"
                    report[group].append(f"{name}.{key}")
        if report["regressions"]:
            log("regression")
            raise ValueError("confirmed regression, retained last verified reference")
        if not report["gains"]:
            log("skip")
            return
    round_id = ref["round"] + 1 if ref else 1
    log("validating")
    try:
        holdout = verify(round_id)
        require(holdout["round"] == round_id, "wrong holdout round")
        updated = validated(current, holdout)
    except Exception:
        log("failed")
        raise
    save(state, updated)
    log("advanced")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Seed from an existing measured and verified build.")
    for key in ("state", "quick", "holdout"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    require(not args.state.exists(), "reference already exists")
    rows = {t: load(args.quick / (t + ".json")) for t in TASKS}
    save(args.state, validated(summary(rows), load(args.holdout)))
