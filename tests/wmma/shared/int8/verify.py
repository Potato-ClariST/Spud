"""Read-only CPU audit of local INT8 replay folders. No HIP or engine imports."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median


def require(ok, detail):
    if not ok:
        raise ValueError(str(detail))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def table(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def audit(folder):
    plan = json.loads((folder / "plan.json").read_text(encoding="utf8"))
    bank = "arms" in plan
    driver = "kv_reuse.py" if bank else "bench.py"
    require(sha(Path(__file__).with_name(driver)) == plan["driver_sha256"], "changed replay driver")
    require(sha(Path(__file__).with_name("spec.py")) == plan["spec_sha256"], "changed specification")
    if bank:
        require(sha(Path(__file__).with_name("bench.py")) == plan["bench_sha256"], "changed helper")
    objects = {}
    for row in table(folder / "isa.csv"):
        for ext, key in ((".hsaco", "module_sha256"), (".notes", "notes_sha256"), (".isa", "isa_sha256")):
            if row[key] == "N/A":
                continue
            path = Path(row["module"]).with_suffix(ext)
            if path not in objects:
                objects[path] = sha(path)
            require(objects[path] == row[key], ("changed code object or sidecar", path))
    rounds = plan["rounds"]
    expected = {}
    for case in plan["cases"]:
        key = (case.get("case", "context"), case["t"])
        arms = plan["arms"] if bank else case["geometry"]
        stages = plan["scopes"] if bank else ["matrix"]
        if not bank and "--include-pack" in plan["argv"] and not case["gain_sha256"]:
            stages.append("pack_matrix")
        for stage in stages:
            require(key + (stage,) not in expected, ("duplicate case", key))
            expected[key + (stage,)] = ("stock" if bank else case["control"], set(arms))
    clocks = ("host_us", "event_us") if bank else ("host_us",)
    timings = defaultdict(dict)
    hashes = {}
    first = set()
    with (folder / "runs.jsonl").open(encoding="utf8") as f:
        for lineno, line in enumerate(f, 1):
            row = json.loads(line)
            phase = row["phase"]
            if phase == "prepare":
                continue
            require(phase in ("first_use", "paired") and row["status"] == "recorded"
                    and row["guard_ok"] and row["bitwise"] and not row.get("changed"),
                    ("failed or incomplete record", lineno))
            shape = (row.get("case", "context"), row["t"])
            sig = tuple(row[k] for k in ("input_sha256", "packed_sha256", "output_sha256"))
            require(hashes.setdefault(shape, sig) == sig, ("input, activation or output changed", lineno))
            arm = row["arm" if bank else "kernel"]
            key = shape + (row["stage"],)
            validation = (shape, row["stage"] if bank else "validation", arm)
            if phase == "first_use":
                require(validation not in first, ("duplicate validation", lineno))
                first.add(validation)
                continue
            require(validation in first, ("missing first use", lineno))
            timing, trial = row["timing"], row["trial"]
            require(len(timing["times"]) == 3 and timing["repeat"] == plan["repeat"]
                    and all(math.isfinite(t[c]) and t[c] > 0
                            for t in timing["times"] for c in clocks), ("invalid timing", lineno))
            group = timings[key].setdefault(trial, {})
            require(1 <= trial <= rounds and arm not in group, ("duplicate or invalid trial", lineno))
            require(row["position"] == len(group) + 1, ("order", lineno))
            group[arm] = row
    require(set(timings) == set(expected), "plan and recorded conditions differ")
    summary = {}
    for row in table(folder / "summary.csv"):
        key = (row.get("case", "context"), int(row["t"]), row["stage"])
        label = key, row["arm" if bank else "kernel"], row.get("clock", "host_us")
        require(label not in summary, ("duplicate summary", label))
        summary[label] = row
    comparisons = 0
    for key, (control, arms) in expected.items():
        groups = timings[key]
        require(len(groups) == rounds and all(set(g) == arms for g in groups.values()), ("missing arm", key))
        for arm in arms:
            trials = [groups[i] for i in range(1, rounds + 1)]
            rows = [g[arm] for g in trials]
            if arm != control:
                directions = ["AB" if g[control]["position"] < g[arm]["position"] else "BA" for g in trials]
                require(directions == [r["order"] for r in rows], ("wrong direction", arm))
                if rounds > 1:
                    require(directions.count("AB") == rounds // 2, ("unbalanced pairs", arm))
                comparisons += rounds
            for clock in clocks:
                def value(row):
                    return median(t[clock] for t in row["timing"]["times"])
                times = [value(r) for r in rows]
                rel = [value(g[control]) / value(g[arm]) for g in trials]
                delta = [value(g[arm]) - value(g[control]) for g in trials]
                record = summary.pop((key, arm, clock))
                for field, original in (("trials_us", times), ("paired_ratios", rel), ("paired_delta_us", delta)):
                    require(json.loads(record[field]) == original, (arm, clock, field))
                for field, original in (("us", median(times)), ("vs_control", median(rel)),
                                        ("delta_us", median(delta)), ("min_us", min(times)),
                                        ("max_us", max(times)), ("rounds", rounds)):
                    require(float(record[field]) == original, (arm, clock, field))
    require(not summary, "unexpected summary rows")
    return dict(folder=str(folder), shapes=len(hashes), scopes=len(expected), rounds=rounds,
                candidate_control_pairs=comparisons, status="consistent")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="+")
    for directory in parser.parse_args().folder:
        print(json.dumps(audit(directory)))
