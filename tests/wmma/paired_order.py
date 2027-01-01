"""Audit the registered six-block FP16 control experiment from two CSVs.

AB_pct and BA_pct are medians of 100*(B/A-1), grouped by actual start time.
abs_gap_pp is the absolute difference between those medians, in percentage
points. gap_over_abs_median divides that gap by abs(pct_median). Intersecting
closed min/max ranges count as overlap. These are descriptive statistics.
"""
import argparse
import csv
from collections import defaultdict
from itertools import product
import json
import math
from pathlib import Path
from statistics import median
import sys

VARIANTS = ("full", "iq3s", "tail", "last")
TASKS = ("story", "math", "code", "2k", "8k", "rust", "holdout")
BLOCKS = range(1, 7)
COLD = ("ready_s", "session_s", "show_s", "load_s")
PRIMARY = ("prefill_tps", "decode_tps", "ttft_s", "wall_s")
EMPTY = (None, "", "N/A")


def number(value):
    if value in EMPTY:
        return None
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"non-finite value {value!r}")
    return result


def encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        data = csv.DictReader(src)
        fields = data.fieldnames or []
        rows = list(data)
    if not rows or len(set(fields)) != len(fields) or any(None in r or None in r.values() for r in rows):
        raise ValueError(f"empty, duplicate headers or truncated input in {path}")
    return fields, rows


def write(path, rows):
    with path.open("w", newline="", encoding="utf8") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: "N/A" if v in EMPTY else v for k, v in row.items()})


def index(rows):
    by_key = {}
    for row in rows:
        if row["task"] in ("warm", "session"):
            continue
        key = row["variant"], row["task"], int(row["pair"])
        if key in by_key:
            raise ValueError(f"duplicate observation {key}")
        by_key[key] = row
    return by_key


def launches(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["run"]].append(row)
    for name, group in groups.items():
        launch = {"run": name}
        errors = []
        for field in ("variant", "pair", "side", "order", *COLD):
            values = {r.get(field) for r in group if r.get(field) not in EMPTY}
            if field in COLD:
                values = {number(x) for x in values}
            if len(values) > 1:
                errors.append("inconsistent " + field)
            launch[field] = next(iter(values)) if len(values) == 1 else None
        starts = [number(r["start_unix"]) for r in group if r.get("start_unix") not in EMPTY]
        tasks = [r["task"] for r in group if r["task"] not in ("warm", "session")]
        if sorted(tasks) != sorted(TASKS):
            errors.append("incomplete tasks")
        errors.extend(r["status"] for r in group if r["task"] == "session")
        launch.update(first_request_unix=min(starts, default=None), last_request_unix=max(starts, default=None),
                      tasks=len(tasks), recorded=sum(r["status"] == "recorded" for r in group if r["task"] in TASKS),
                      status=", ".join(errors) if errors else "recorded")
        yield launch


def inspect_pair(block, pair, a, b):
    expected = "AB" if block % 2 else "BA"
    first = number(a.get("start_unix")) if a else None
    second = number(b.get("start_unix")) if b else None
    actual = None
    if first is not None and second is not None:
        actual = "AB" if first < second else "BA" if first > second else "tie"
    result = dict(expected=expected, actual=actual, a_start=first, b_start=second,
                  order_ok=bool(actual == expected and all(r and r.get("order") == expected for r in (pair, a, b))))
    errors = []
    if not pair or not a or not b:
        errors.append("missing pair or launch")
    if not result["order_ok"]:
        errors.append("order or timestamp")
    for name, row in (("pair", pair), ("FP16", a), ("INT8", b)):
        if row and row["status"] != "recorded":
            errors.append(name + " " + row["status"])
    if pair and a and b:
        if a["side"] != "A" or b["side"] != "B" or a["run"] == b["run"]:
            errors.append("arm")
        for field in ("greedy", "input_sha256", "request_sha256", "prompt", "output_limit", "profile",
                      "round_id", "model", "exe_sha256", "cli_sha256", "recorder_sha256", "token_events"):
            if a.get(field) in EMPTY or a.get(field) != b.get(field):
                errors.append(field)
        if any(row.get("tokens_sha256") in EMPTY for row in (a,b)):
            errors.append("missing output digest")
        elif pair.get("same_ids") != str(a["tokens_sha256"] == b["tokens_sha256"]):
            errors.append("ID flag")
        if pair.get("same_length") != str(a.get("delivered") == b.get("delivered")):
            errors.append("length flag")
        if any(number(r.get("cached")) != 0 for r in (a,b)):
            errors.append("prefix")
        if pair["task"] in ("rust", "holdout") and any(r.get("finish") != "stop" for r in (a,b)):
            errors.append("incomplete long response")
        if pair["task"] == "holdout" and any(r.get("exact") != "True" or (number(r.get("prompt")) or 0) <= 65536
                                                for r in (a,b)):
            errors.append("unverified holdout")
        if actual in ("AB","BA"):
            early = a if actual == "AB" else b
            if (number(early.get("wall_s")) or 0) > abs(second - first):
                errors.append("overlapping requests")
    result["errors"] = errors
    return result


def measure(metric, pair, a, b):
    x, y = number(a.get(metric)), number(b.get(metric))
    if x is None or y is None:
        return None, "missing metric"
    if x == 0:
        return None, "zero denominator"
    pct = 100 * (y / x - 1)
    for suffix, value in (("a", x), ("b", y), ("diff", y-x), ("pct", pct)):
        if number(pair.get(metric + "_" + suffix)) != value:
            return None, "paired CSV disagrees with raw " + suffix
    return pct, None


def describe(variant, task, metric, blocks, preview):
    values, exclusions, actual, starts = {}, {}, {}, {}
    groups = {"AB": [], "BA": []}
    ids = lengths = order_ok = matched = 0
    greedy = set()
    for i, pair, a, b, check in blocks:
        starts[i] = [check["a_start"], check["b_start"]]
        actual[i] = check["actual"]
        order_ok += check["order_ok"]
        if check["errors"]:
            exclusions[i] = check["errors"]
            continue
        matched += 1
        pct, reason = measure(metric, pair, a, b)
        if reason:
            exclusions[i] = [reason]
            continue
        values[i] = pct
        groups[check["actual"]].append(pct)
        ids += a["tokens_sha256"] == b["tokens_sha256"]
        lengths += a["delivered"] == b["delivered"]
        greedy.add(a["greedy"])
    ab, ba = groups["AB"], groups["BA"]
    overall = median(values.values()) if values else None
    a_med, b_med = median(ab) if ab else None, median(ba) if ba else None
    gap = ratio = overlap = same = None
    if ab and ba:
        gap = abs(a_med - b_med)
        ratio = gap/abs(overall) if overall else None
        overlap = max(min(ab), min(ba)) <= min(max(ab), max(ba))
        same = a_med * b_med > 0
    crosses = min(values.values()) <= 0 <= max(values.values()) if values else None
    flags = []
    if preview:
        flags.append("preview")
    if len(blocks) != 6 or len(values) != 6:
        flags.append("incomplete")
    if order_ok != len(blocks):
        flags.append("order not verified")
    if len(values) < 3 or not ab or not ba:
        flags.append("insufficient")
    if crosses:
        flags.append("crosses or touches zero")
    if len(greedy) > 1:
        flags.append("mixed sampling")
    return dict(variant=variant, task=task, metric=metric, attempted=len(blocks), valid_pairs=matched,
                valid=len(values), order_ok=order_ok, AB_n=len(ab), BA_n=len(ba),
                pct_median=overall, pct_min=min(values.values(),default=None), pct_max=max(values.values(),default=None),
                AB_pct=a_med, BA_pct=b_med, AB_min=min(ab,default=None), AB_max=max(ab,default=None),
                BA_min=min(ba,default=None), BA_max=max(ba,default=None), same_direction=same,
                abs_gap_pp=gap, gap_over_abs_median=ratio, range_overlap=overlap,
                same_ids=ids, same_length=lengths, greedy=next(iter(greedy)) if len(greedy)==1 else None,
                grading="ungraded" if task=="rust" else "exact required" if task=="holdout" else "speed only",
                status=", ".join(flags) if flags else "recorded", order_by_pair=encoded(actual),
                start_unix_A_B=encoded(starts), pct_by_pair=encoded(values), exclusions=encoded(exclusions))


def audit(source, out, preview=False):
    run_fields, rows = read(source/"layers-runs.csv")
    pair_fields, paired = read(source/"layers-pairs.csv")
    metrics = [key[:-4] for key in pair_fields if key.endswith("_pct") and key[:-4] not in COLD
               and key[:-4] in run_fields]
    if not set(PRIMARY).issubset(metrics):
        raise ValueError("missing timing columns")
    raw, pairs = index(rows), index(paired)
    sessions = list(launches(rows))
    planned = set(product(VARIANTS, TASKS, BLOCKS))
    planned_runs = set(product(("fp", *VARIANTS), TASKS, BLOCKS))
    errors = []
    if pairs.keys() != planned or raw.keys() != planned_runs:
        errors.append("expected 168 comparisons and 210 unique measurements in six blocks")
    if len(sessions) != 30 or any(x["status"] != "recorded" for x in sessions):
        errors.append("expected 30 complete launches")
    results = []
    for variant, task in product(VARIANTS, TASKS):
        blocks = []
        for i in BLOCKS:
            key = variant, task, i
            a, b, p = raw.get(("fp", task, i)), raw.get(key), pairs.get(key)
            if not b and not p:
                continue
            blocks.append((i, p, a, b, inspect_pair(i, p, a, b)))
        for metric in metrics:
            result = describe(variant, task, metric, blocks, preview)
            results.append(result)
            if metric in PRIMARY and result["valid"] != 6:
                errors.append(f"{variant}/{task}/{metric} has {result['valid']}/6 verified pairs")
    out.mkdir(parents=True, exist_ok=True)
    write(out/"launches.csv", sessions)
    write(out/"order.csv", results)
    if errors and not preview:
        raise ValueError(" | ".join(errors[:6]) + " (see order.csv and launches.csv)")
    return len(sessions), len(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    try:
        ns, nr = audit(args.source, args.out, args.preview)
    except (OSError, ValueError, KeyError, csv.Error) as err:
        print("Audit incomplete", err, file=sys.stderr)
        raise SystemExit(1)
    print("Preview" if args.preview else "Checked", ns, "launches,", nr, "metric rows")
